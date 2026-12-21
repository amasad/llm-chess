"""
wide_bench -- verify a registered checkpoint on a bigger benchmark
==================================================================

Campaign gates are 20+20-game benches and those are +/-10% noisy. Before a
checkpoint's numbers inform a decision (promotion, warm start, a recipe), this
module replays the full both-policies completion benchmark at a larger game
count against an *explicit* sampler path -- typically a registry entry's
``sampler_path``, which may differ from the flat pointers (a campaign's flat
pointer usually holds the *last* chunk frontier, not the *best* registered
chunk).

Reports through the standard run-status contract (`chess_trainer.status` shows
progress), appends the wide-bench point to the run's bench history, and -- when
``WIDE_BENCH_CHECKPOINT_ID`` is set -- annotates that registry entry with the
wide-bench numbers under ``metrics.wide_bench``.

Run it under a workflow (disarmed launcher), never as a backgrounded shell::

    WIDE_BENCH_SAMPLER=tinker://.../sampler_weights/... \
    WIDE_BENCH_CHECKPOINT_ID=vote6_rl-44a568d0 \
    WIDE_BENCH_GAMES=50 \
    PYTHONPATH=chess-trainer python -m chess_trainer.wide_bench

``WIDE_BENCH_ARM`` (task #386) pins a named serving-guard configuration --
``baseline`` / ``guards`` / ``hang``, see ``evaluate.GUARD_ARMS`` -- and gives
that arm its own run id, resume cache and registry annotation key, so A/B arms
of the shipped picker never overwrite each other's numbers.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, replace as _dc_replace

from chess_trainer.config import CONFIG
from chess_trainer import campaign_resume, checkpoints, engine_policy
from chess_trainer.pointer_file import write_json_atomic
from chess_trainer import stockfish_engine as sf
from chess_trainer.completion_benchmark import (
    BlunderScorer,
    CompletionReport,
    blunder_scoring_enabled,
    play_completion_game,
    print_report,
)
from chess_trainer.evaluate import (
    ArgmaxLegalStats,
    apply_guard_arm,
    argmax_legal_policy,
    finishing_guard_report,
    greedy_policy,
    greedy_rescue_policy,
    guard_fire_counts,
    restore_guard_fire_counts,
    sampled_policy,
    sampled_rescue_policy,
    stockfish_opponent,
)
from chess_trainer.run_status import RunStatus


def _record_outcome(report, outcome) -> None:
    """Fold one finished game into the report (live or replayed from cache)."""
    report.games += 1
    report.game_plies.append(outcome.plies)
    report.add_outcome_blunders(outcome)
    report.add_outcome_conversion(outcome)
    report.model_moves += outcome.model_moves
    report.fallback_moves += outcome.fallback_moves
    report.game_fallback_shares.append(outcome.fallback_share)
    if outcome.result == "win":
        report.wins += 1
    elif outcome.result == "draw":
        report.draws += 1
    elif outcome.result == "illegal":
        report.forfeits += 1
        report.losses += 1
        if outcome.forfeit_ply is not None:
            report.forfeit_plies.append(outcome.forfeit_ply)
    else:
        report.losses += 1


def _outcome_from_record(rec: dict):
    """Rehydrate a GameOutcome from a per-game cache record (ignores extras
    like the argmax-stats snapshot)."""
    from dataclasses import fields

    from chess_trainer.completion_benchmark import GameOutcome

    names = {f.name for f in fields(GameOutcome)}
    return GameOutcome(**{k: v for k, v in rec.items() if k in names})


def _bench_policy(policy, engine, games, skill_level, max_plies, rs, step_offset, label,
                  game_cache=None, ckpt=None, argmax_stats=None):
    """Bench one policy half. ``game_cache`` (a JSONL path) makes the half
    reboot-proof at *game* granularity: every finished game is appended to
    disk keyed by checkpoint name, and a restart replays the cached games into
    the report and resumes at the first unplayed game (colours stay aligned
    because game ``i`` always plays white iff ``i`` is even). When
    ``argmax_stats`` is given, its cumulative counters are snapshotted into
    each record and restored from the newest cached game on resume."""
    opponent = stockfish_opponent(engine, skill_level)
    scorer = BlunderScorer(engine) if blunder_scoring_enabled() else None
    report = CompletionReport()
    start = 0
    if game_cache:
        cached = campaign_resume.load_bench_games(game_cache, ckpt)[:games]
        for rec in cached:
            _record_outcome(report, _outcome_from_record(rec))
        start = len(cached)
        if start:
            print(f"  {label}: resumed at game {start + 1}/{games} "
                  f"({start} cached games restored from {game_cache})")
            if argmax_stats is not None:
                for k, v in (cached[-1].get("argmax_stats") or {}).items():
                    setattr(argmax_stats, k, v)
            # Task #400: guard fires only lived in the (reap-wiped) console;
            # each record snapshots the run-cumulative tally so a resumed
            # bench keeps counting instead of restarting from zero.
            if cached[-1].get("guard_fires") is not None:
                restore_guard_fire_counts(cached[-1]["guard_fires"])
    for i in range(start, games):
        outcome = play_completion_game(
            policy, opponent, model_is_white=(i % 2 == 0), max_plies=max_plies,
            scorer=scorer,
        )
        _record_outcome(report, outcome)
        if game_cache:
            from dataclasses import asdict
            rec = asdict(outcome)
            rec["game_index"] = i  # archive merges dedupe by this (task #400)
            rec["guard_fires"] = guard_fire_counts()
            if argmax_stats is not None:
                rec["argmax_stats"] = asdict(argmax_stats)
            campaign_resume.append_bench_game(
                game_cache, ckpt, rec,
                owner_run=getattr(rs, "run", None))
        rs.update(
            step=step_offset + i + 1,
            phase=label,
            metrics={
                f"{label}_completion_so_far": round(report.completion_rate, 4),
                f"{label}_games_done": report.games,
            },
        )
    return report


def bench_pair(sampler_path, games, skill_level, rs, step_offset=0, label_prefix="",
               greedy_cache=None, rescue=False, skip_sampled=False,
               vote_rescue=False, argmax_stats=None, opening_variance=False,
               router=None, consume_cache=True):
    """Run the both-policies wide bench against an explicit sampler path.

    Reused by campaign drivers (e.g. ``vote_campaign``) so a final verdict can
    come from 50+50 games inline instead of a manual re-bench. Returns the
    (greedy, sampled) CompletionReport pair.

    ``greedy_cache`` (a JSON path) makes the bench reboot-proof: the finished
    greedy half is cached to disk keyed by the checkpoint name, so a workflow
    restart mid-bench only redoes the missing half (see campaign_resume).
    Both halves also persist per-game records to ``<greedy_cache>.games.jsonl``
    / ``<greedy_cache>.sampled.games.jsonl``, so a restart *mid-half* resumes
    at the first unplayed game instead of redoing the half. All caches are
    consumed when the pair lands.

    ``vote_rescue`` upgrades the sampled half's all-illegal fallback from a
    forfeit to the constrained argmax-legal rescue -- the shipped-policy
    head-to-head arm (vote-of-N + rescue fallback vs greedy+rescue).

    ``argmax_stats`` (an :class:`evaluate.ArgmaxLegalStats`) switches the
    "greedy" half to the **always-score** policy: echo-score every legal move
    on EVERY ply and play the argmax (the rescue mechanic applied
    unconditionally). Forfeit-free by construction; the stats object collects
    the greedy-vs-scored divergence + calls/move cost accounting. Implies
    terse format; usually combined with ``skip_sampled``.

    ``opening_variance`` (task #326, argmax mode only) turns on the serving
    knob: softmax-sample among near-best moves for the first
    ENGINE_OPENING_PLIES plies, pure argmax after. Since task #500 this is
    part of the DEFAULT bench mode (the shipped serving policy); the
    deterministic no-variance argmax bench stays available under
    ``WIDE_BENCH_ARGMAX=1`` with the variance flag unset.

    ``router`` (task #441, a :class:`phase_router.RoutedClients`) benches the
    **phase router as a policy**: the checkpoint is re-chosen per position
    instead of once per bench. ``sampler_path`` is then only a cache key -- it
    is never resolved to a client -- so pass the router's spec label. Every
    other mechanic (resume caches, guards, scoring, report shape) is unchanged,
    which is the point: the router has to be graded on the same bench as the
    generalist it is being compared against, not a bespoke one.
    """
    from chess_trainer.elo_ladder import _make_client

    if router is not None:
        router.warm()  # fail fast on a bad id, before any Stockfish time
        sampling_client = tokenizer = None
    else:
        sampling_client = _make_client(sampler_path)
        tokenizer = sampling_client.get_tokenizer()
    greedy_games_cache = f"{greedy_cache}.games.jsonl" if greedy_cache else None
    sampled_games_cache = f"{greedy_cache}.sampled.games.jsonl" if greedy_cache else None
    with sf.open_engine() as engine:
        greedy = None
        if greedy_cache:
            cached = campaign_resume.load_bench_half(greedy_cache, sampler_path)
            if cached:
                greedy = campaign_resume.report_from_cache(cached)
                print(f"  greedy half restored from cache ({greedy_cache})")
                if argmax_stats is not None:
                    for k, v in (cached.get("argmax_stats") or {}).items():
                        setattr(argmax_stats, k, v)
                if cached.get("guard_fires") is not None:
                    restore_guard_fire_counts(cached["guard_fires"])
        if greedy is None:
            if router is not None:
                from chess_trainer import phase_router as _pr

                # Routing changes *which weights* answer a position, nothing
                # else: the mode flags pick the same policy shape they would
                # for a single checkpoint, so the router's numbers land on the
                # same axes as every other wide bench in the project.
                if argmax_stats is not None:
                    policy = _pr.routed_argmax_policy(
                        router, CONFIG, opening_variance=opening_variance)
                    glabel = "router_argmax"
                else:
                    policy = _pr.routed_greedy_policy(router, CONFIG, rescue=rescue)
                    glabel = "router_greedy_rescue" if rescue else "router_greedy"
            elif argmax_stats is not None:
                policy = argmax_legal_policy(
                    sampling_client, tokenizer, CONFIG, stats=argmax_stats,
                    opening_variance=opening_variance)
                glabel = "argmax_legal_ovar" if opening_variance else "argmax_legal"
            else:
                factory = greedy_rescue_policy if rescue else greedy_policy
                policy = factory(sampling_client, tokenizer, CONFIG)
                glabel = "greedy_rescue" if rescue else "greedy"
            greedy = _bench_policy(
                policy, engine, games, skill_level,
                CONFIG.completion_max_plies
                if (rescue or argmax_stats is not None or router is not None) else None,
                rs, step_offset, f"{label_prefix}{glabel}",
                game_cache=greedy_games_cache, ckpt=sampler_path,
                argmax_stats=argmax_stats,
            )
            if greedy_cache:
                payload = campaign_resume.report_to_cache(greedy)
                payload["guard_fires"] = guard_fire_counts()
                if argmax_stats is not None:
                    from dataclasses import asdict
                    payload["argmax_stats"] = asdict(argmax_stats)
                campaign_resume.save_bench_half(greedy_cache, sampler_path, payload)
                # Half landed in the whole-half cache; the per-game log is
                # superseded for resume and must not leak into a future
                # bench -- but keep it as an archive for post-hoc forensics
                # (task #380: "why did these games draw?").
                campaign_resume.archive_bench_games(greedy_games_cache)
        if router is not None:
            # Name the actual policy, not "the router": the router only picks
            # the weights, and reading a greedy number as an always-score one
            # is exactly the mistake that makes benches incomparable.
            print_report(greedy, skill_level, policy_label=(
                "argmax-legal on every move, per specialist (always-score)"
                if argmax_stats is not None else
                "greedy+rescue, per specialist" if rescue else
                "greedy, per specialist"))
            m = router.routing_metrics()
            print(f"  routing        : {m['plies_by_phase']} "
                  f"(shares {m['share_by_phase']})")
            for phase, target in sorted(router.spec.targets().items()):
                print(f"    {phase:<11}-> {target}")
        elif argmax_stats is not None:
            print_report(greedy, skill_level,
                         policy_label="argmax-legal on every move (always-score)")
            print(
                f"  divergence     : {argmax_stats.divergence_rate:.1%} of "
                f"{argmax_stats.greedy_legal} legal-greedy plies picked a different "
                f"move ({argmax_stats.diverged}); greedy illegal on "
                f"{argmax_stats.greedy_illegal}/{argmax_stats.plies} plies"
            )
            print(
                f"  cost           : {argmax_stats.calls_per_move:.1f} echo-score "
                f"calls/move ({argmax_stats.score_calls} total) vs ~1 + rescue fires "
                f"for the shipped policy"
            )
        else:
            print_report(greedy, skill_level,
                         policy_label="greedy+rescue (constrained argmax-legal)" if rescue
                         else "greedy")
        sampled = None
        if not skip_sampled:
            slabel = "sampled_rescue" if vote_rescue else "sampled"
            if router is not None:
                from chess_trainer.phase_router import routed_sampled_policy

                spolicy = routed_sampled_policy(router, CONFIG)
                slabel = "router_sampled"
            else:
                sfactory = sampled_rescue_policy if vote_rescue else sampled_policy
                spolicy = sfactory(sampling_client, tokenizer, CONFIG)
            sampled = _bench_policy(
                spolicy,
                engine, games, skill_level, CONFIG.completion_max_plies,
                rs, step_offset + games, f"{label_prefix}{slabel}",
                game_cache=sampled_games_cache, ckpt=sampler_path,
            )
            n, t = CONFIG.eval_sampled_samples, CONFIG.eval_sampled_temperature
            print_report(sampled, skill_level,
                         policy_label=f"sampled: best-of-{n} legal @ T={t}"
                         + (" + rescue fallback" if vote_rescue else ""))
    if greedy_cache and consume_cache:
        campaign_resume.clear_bench_half(greedy_cache)  # pair landed; consumed
        # Archive (not delete) the per-game records so finished benches stay
        # explainable -- replay them with `python -m chess_trainer.bench_forensics`.
        campaign_resume.archive_bench_games(greedy_games_cache)
        campaign_resume.archive_bench_games(sampled_games_cache)
    return greedy, sampled


def _persist_result_then_consume_cache(
    result_path: str,
    payload: dict,
    greedy_cache: str | None,
) -> None:
    """Commit campaign evidence before making its bench caches unrecoverable."""
    write_json_atomic(result_path, payload)
    if not greedy_cache:
        return
    campaign_resume.clear_bench_half(greedy_cache)
    campaign_resume.archive_bench_games(f"{greedy_cache}.games.jsonl")
    campaign_resume.archive_bench_games(
        f"{greedy_cache}.sampled.games.jsonl"
    )


def annotate_wide_bench(checkpoint_id, greedy, sampled, games, skill_level, label=None,
                        key="wide_bench", extra=None, *, sampler_path=None,
                        source=None):
    """Merge ``metrics.<key>`` into a registry entry (and optionally set
    its label). The merge happens inside the registry file lock via
    ``checkpoints.merge_metrics``: two bench lanes can be in flight at once
    (a campaign's own serial bench tail, plus an out-of-band pre-warm running
    in a second workflow slot), and a hand-merge outside the lock silently
    drops whichever annotation landed first.
    A rescue-policy bench writes under ``wide_bench_rescue`` so it never
    clobbers the plain-greedy baseline numbers.

    Smoke-bench guard (task #385): a smaller bench must not silently replace a
    checkpoint's bigger (more trustworthy) annotation under the same key. When
    the entry already has ``metrics.<key>`` with MORE games than this bench
    played, the new point is diverted to ``metrics.<key>_smoke`` instead, with
    a loud notice. Set ``WIDE_BENCH_ALLOW_SHRINK=1`` to intentionally replace
    the bigger annotation anyway.
    """
    entry = checkpoints.get_checkpoint(checkpoint_id) or {}
    existing = (entry.get("metrics") or {}).get(key)
    existing_games = (existing or {}).get("games") if isinstance(existing, dict) else None
    allow_shrink = os.environ.get("WIDE_BENCH_ALLOW_SHRINK", "0") == "1"
    if (isinstance(existing_games, (int, float)) and games < existing_games
            and not allow_shrink):
        diverted = f"{key}_smoke"
        print(
            f"NOTICE: {checkpoint_id} already has metrics.{key} from a "
            f"{existing_games}-game bench; this {games}-game bench is smaller, "
            f"so it is written under metrics.{diverted} instead. Set "
            f"WIDE_BENCH_ALLOW_SHRINK=1 to intentionally replace the bigger "
            f"annotation."
        )
        key = diverted
    point = {
        "games": games,
        "vs_stockfish_skill": skill_level,
        "greedy": greedy.as_metrics(),
    }
    if (sampler_path is None) != (source is None):
        raise ValueError(
            "sampler_path and source must be provided together when sealing "
            "wide-bench registry evidence.")
    if sampler_path is not None:
        point.update({
            "checkpoint_id": checkpoint_id,
            "sampler_path": sampler_path,
            "source": source,
        })
    if sampled is not None:
        point["sampled"] = sampled.as_metrics()
    if extra:
        point.update(extra)
    checkpoints.merge_metrics(checkpoint_id, {key: point})
    if label is not None:
        checkpoints.annotate_checkpoint(checkpoint_id, label=label)


def lane_run_id(checkpoint_id: str, key: str = "wide_bench") -> str:
    """Run-status doc name the STANDALONE launcher uses for this bench.

    A campaign's own bench subprocess overrides ``RUN_ID`` (``wide_bench_<id>``,
    underscore-joined), so this name -- ``widebench<suffix>_<id>`` -- only ever
    matches an out-of-band lane. That makes it a reliable "somebody else is
    already running this exact bench" signal.
    """
    return f"widebench{key[len('wide_bench'):]}_{checkpoint_id}"


def wait_for_inflight_lane(checkpoint_id: str, key: str = "wide_bench", *,
                           poll: int = 60, stale_after: int = 1200,
                           max_wait: int = 6 * 3600) -> bool:
    """Block while an out-of-band bench lane is already running THIS bench.

    Bench results are cached on the registry entry, so a campaign's serial
    bench tail can be pre-warmed from a second workflow slot while the campaign
    is still training later arms. The two must never run the same bench at the
    same time: the reboot-proof resume cache
    (``artifacts/runs/widebench<suffix>_<ckpt>.greedy.json`` and its
    ``.games.jsonl`` records) is keyed by checkpoint + suffix, NOT by run id,
    so a duplicate would interleave per-game records into one file.

    Returns True if it waited on a live lane (the caller should then re-read the
    registry annotation the lane wrote), False if no live lane was found.

    A lane whose status doc has gone stale -- a reaped workflow -- is ignored so
    a dead slot can never wedge a campaign. Corollary for the operator: once the
    campaign has moved past a bench, do not re-arm a lane for it.
    """
    from chess_trainer import run_status

    run = lane_run_id(checkpoint_id, key)
    waited = 0
    found = False
    while waited < max_wait:
        doc = run_status.load_run(run) or {}
        if doc.get("state") != "running":
            break
        age = doc.get("age_secs")  # derived by run_status.enrich
        if isinstance(age, (int, float)) and age > stale_after:
            print(f"  bench lane {run} looks stale ({age / 60:.0f} min since "
                  f"its last update); running this bench ourselves.")
            break
        found = True
        print(f"  waiting for out-of-band bench lane {run} "
              f"(step {doc.get('step')}/{doc.get('total_steps') or '?'}); "
              f"re-checking in {poll}s")
        time.sleep(poll)
        waited += poll
    return found


@dataclass(frozen=True)
class BenchMode:
    """The resolved policy shape of one wide-bench run."""

    argmax: bool
    opening_variance: bool
    rescue: bool
    vote_rescue: bool
    skip_sampled: bool
    defaulted: bool   # no policy env set -> the shipped serving default applied


# Setting ANY of these keeps the exact legacy semantics (campaign arms and
# launchers pin their policy deliberately and their registry keys must keep
# meaning what they say). Only a fully bare env gets the shipped default.
_MODE_ENVS = (
    "WIDE_BENCH_ARGMAX",
    "WIDE_BENCH_OPENING_VARIANCE",
    "WIDE_BENCH_RESCUE",
    "WIDE_BENCH_VOTE_RESCUE",
    "WIDE_BENCH_SKIP_SAMPLED",
)


def resolve_bench_mode(environ=None) -> BenchMode:
    """Resolve the bench's policy flags, defaulting to the SHIPPED policy.

    Task #500: for months the default bench measured plain greedy while the
    webapp shipped always-score + opening variance -- a verdict about a policy
    nobody plays unless the operator remembered several non-default env vars.
    Now parity is the default and measuring a *different* policy is the
    explicit opt-in:

    * no ``WIDE_BENCH_*`` policy env set at all -> the serving defaults
      (``engine_policy.shipped_config()``: always-score, opening variance).
    * any policy env set (even to its old default value) -> the legacy
      semantics, byte for byte: ``WIDE_BENCH_ARGMAX=0`` is the explicit
      plain-greedy opt-out, ``WIDE_BENCH_ARGMAX=1`` alone is the
      deterministic no-variance argmax bench (key ``wide_bench_argmax``),
      exactly as every existing campaign pins them.

    Empty-string values count as unset."""
    env = os.environ if environ is None else environ
    explicit = any((env.get(k) or "").strip() != "" for k in _MODE_ENVS)
    rescue = env.get("WIDE_BENCH_RESCUE", "0") == "1"
    vote_rescue = env.get("WIDE_BENCH_VOTE_RESCUE", "0") == "1"
    skip_sampled = env.get("WIDE_BENCH_SKIP_SAMPLED", "0") == "1"
    if explicit:
        argmax = env.get("WIDE_BENCH_ARGMAX", "0") == "1"
        opening_variance = env.get("WIDE_BENCH_OPENING_VARIANCE", "0") == "1"
    else:
        shipped = engine_policy.shipped_config()
        argmax = shipped.always_score
        opening_variance = argmax and shipped.opening_variance
    if opening_variance:
        # Opening variance is a feature of the always-score policy.
        argmax = True
    if argmax:
        # Always-score is a single-arm bench; the comparison baseline is the
        # existing greedy+rescue wide-bench numbers, not a fresh sampled half.
        rescue = vote_rescue = False
        skip_sampled = True
    return BenchMode(
        argmax=argmax, opening_variance=opening_variance, rescue=rescue,
        vote_rescue=vote_rescue, skip_sampled=skip_sampled,
        defaulted=not explicit,
    )


def main() -> None:
    sampler_path = os.environ.get("WIDE_BENCH_SAMPLER", "").strip()
    checkpoint_id = os.environ.get("WIDE_BENCH_CHECKPOINT_ID", "").strip()
    # Task #441: bench the phase router as a policy. The spec names one
    # checkpoint per phase plus the generalist fallback; there is no single
    # sampler, so the "sampler path" becomes a stable synthetic label that
    # keys the resume caches and nothing else.
    router_spec = os.environ.get("WIDE_BENCH_PHASE_ROUTER", "").strip()
    router = None
    if router_spec:
        from chess_trainer import phase_router

        spec = phase_router.parse_spec(router_spec)
        router = phase_router.RoutedClients(spec)
        sampler_path = f"phase-router:{spec.encode()}"
        if checkpoint_id:
            raise SystemExit(
                "WIDE_BENCH_CHECKPOINT_ID is meaningless for a router bench "
                "(the router is not one checkpoint) -- drop it and read the "
                "result from WIDE_BENCH_RESULT_PATH / the run-status doc."
            )
    if not sampler_path and checkpoint_id:
        entry = checkpoints.get_checkpoint(checkpoint_id)
        if not entry:
            raise SystemExit(f"checkpoint id not found in registry: {checkpoint_id}")
        if entry.get("archived"):
            # Exact-id targeting deliberately still works on archived entries;
            # just make it loud so a re-run of a retired lane is never silent.
            print(
                f"NOTICE: {checkpoint_id} is ARCHIVED"
                + (f" ({entry.get('archived_reason')})" if entry.get("archived_reason") else "")
                + " -- benching it anyway because it was explicitly targeted."
            )
        sampler_path = entry["sampler_path"]
        # Bench the checkpoint on the prompt format it was trained on
        # (task #437) -- a format mismatch would read as a strength change.
        from chess_trainer import chess_core

        if chess_core.set_perception_from_entry(entry):
            print(f"  prompt format: perception block ON for {checkpoint_id}")
    if not sampler_path:
        raise SystemExit("set WIDE_BENCH_SAMPLER or WIDE_BENCH_CHECKPOINT_ID")

    games = int(os.environ.get("WIDE_BENCH_GAMES", "50"))
    skill_level = int(os.environ.get("WIDE_BENCH_SKILL", "0"))
    # Task #500: the shipped reference config is snapshotted BEFORE a guard
    # arm pins env flags, so an arm's own pin can never mask its divergence
    # from what the serving engine plays.
    shipped_ref = engine_policy.shipped_config()
    mode_flags = resolve_bench_mode()
    rescue = mode_flags.rescue
    vote_rescue = mode_flags.vote_rescue
    skip_sampled = mode_flags.skip_sampled
    argmax = mode_flags.argmax
    opening_variance = mode_flags.opening_variance
    if mode_flags.defaulted:
        print(
            "No WIDE_BENCH_* policy flags set -- benching the SHIPPED serving "
            "policy (task #500). WIDE_BENCH_ARGMAX=0 is the explicit legacy "
            "plain-greedy opt-out."
        )
    suffix = ("_argmax_ovar" if opening_variance
              else "_argmax" if argmax
              else "_h2h" if (rescue and vote_rescue)
              else "_rescue" if rescue else "")
    if router is not None:
        # Its own suffix: the router's resume cache, run id and result file
        # must never collide with a single-checkpoint bench's.
        suffix += "_router"
    # Task #386: bench a named finishing-guard configuration. The arm pins
    # *every* guard flag (so it can never inherit a stray env var from the
    # launching shell) and extends the suffix, which keeps each arm's run id,
    # resume cache and registry annotation separate from the others'.
    arm = os.environ.get("WIDE_BENCH_ARM", "").strip().lower()
    arm_env: dict[str, str] = {}
    if arm and arm != "-":
        arm_env = apply_guard_arm(arm)
        suffix += f"_{arm}"
        print(f"Guard arm '{arm}': "
              + " ".join(f"{k}={v}" for k, v in sorted(arm_env.items())))
    # Task #500: stamp the exact policy this bench measures. The stamp rides
    # in the status doc, the registry annotation and the result payload, so a
    # verdict built on this bench says on its face when it measured something
    # other than the shipped serving policy.
    measured_cfg = _dc_replace(
        engine_policy.shipped_config(),   # post-arm: includes pinned guards
        always_score=argmax, opening_variance=opening_variance)
    policy_notes: list[str] = []
    if not skip_sampled:
        policy_notes.append(
            "sampled half: best-of-N vote (retired serving policy, kept for "
            "the sampled axis)")
    if vote_rescue:
        policy_notes.append("h2h: sampled half plays vote+rescue")
    if not argmax and not rescue:
        policy_notes.append(
            "greedy half plays plain greedy -- no constrained rescue, unlike "
            "the serving fallback path")
    if router is not None:
        policy_notes.append(
            "weights chosen per position by the phase router (not the "
            "shipped single-checkpoint engine)")
    if argmax:
        policy_label = ("argmax-legal on every move (always-score)"
                        + (" + opening variance" if opening_variance else ""))
    elif rescue and vote_rescue:
        policy_label = "greedy+rescue vs vote+rescue (head-to-head)"
    elif rescue:
        policy_label = "greedy+rescue (constrained argmax-legal)"
    else:
        policy_label = "greedy" + ("" if skip_sampled else " + sampled vote half")
    policy_stamp = engine_policy.bench_policy_stamp(
        measured_cfg, policy_label, shipped=shipped_ref, notes=policy_notes)
    run_id = os.environ.get("RUN_ID") or (
        f"widebench{suffix}_{checkpoint_id or 'adhoc'}"
    )
    # Task #441: a campaign driver needs the numbers back without scraping the
    # console or guessing the status doc's shape, and needs the per-game
    # archive paths so it can compute per-phase splits off the same games.
    result_path = os.environ.get("WIDE_BENCH_RESULT_PATH", "").strip()

    total = games if skip_sampled else 2 * games
    mode = (" (argmax + opening variance)" if opening_variance
            else " (argmax-legal on every move)" if argmax
            else " (head-to-head: greedy+rescue vs vote+rescue)" if suffix == "_h2h"
            else " (greedy+rescue)" if rescue else "")
    print(f"Wide bench{mode}: "
          f"{games}{'' if skip_sampled else f'+{games}'} games "
          f"vs Stockfish skill {skill_level}")
    print(f"  sampler: {sampler_path}")
    print(f"  policy : {policy_stamp['label']}"
          + (" [shipped serving policy]" if policy_stamp["shipped"] else ""))
    for d in policy_stamp["divergence"]:
        print(f"  NOTE: diverges from the shipped serving policy -- {d}")

    rs = RunStatus(run_id, kind="bench", total_steps=total)
    # Reboot-proof: a workflow restart mid-bench only redoes the missing half.
    # A router bench has no checkpoint id to key the cache on, so it keys on a
    # digest of the spec -- two different routers must never resume each
    # other's games.
    if checkpoint_id:
        cache_id = checkpoint_id
    elif router is not None:
        import hashlib

        cache_id = "r" + hashlib.sha1(sampler_path.encode()).hexdigest()[:8]
    else:
        cache_id = "adhoc"
    cache = os.path.join(
        os.path.dirname(__file__), "..", "artifacts", "runs",
        f"widebench{suffix}_{cache_id}.greedy.json",
    )
    try:
        stats = ArgmaxLegalStats() if argmax else None
        greedy, sampled = bench_pair(
            sampler_path, games, skill_level, rs,
            greedy_cache=os.path.normpath(cache),
            rescue=rescue, skip_sampled=skip_sampled,
            vote_rescue=vote_rescue, argmax_stats=stats,
            opening_variance=opening_variance, router=router,
            consume_cache=not bool(result_path))

        bench_kwargs = dict(
            greedy=greedy.as_metrics(),
            sampler_path=sampler_path,
            source=f"wide_bench{suffix}",
            # Task #500: the exact policy config this bench ran under.
            policy=policy_stamp,
        )
        # Task #400: persist how often each guard fired -- the console lines
        # are wiped when the workflow is reaped, the status doc is not.
        fires = guard_fire_counts()
        if fires:
            bench_kwargs["guard_fires"] = fires
        if arm_env:
            bench_kwargs["guard_arm"] = arm
            bench_kwargs["guards"] = finishing_guard_report()
        if sampled is not None:
            bench_kwargs["sampled"] = sampled.as_metrics()
        if stats is not None:
            bench_kwargs["argmax_stats"] = stats.as_metrics()
        rs.record_bench(total, **bench_kwargs)
        if checkpoint_id:
            extra: dict = {"policy": policy_stamp}
            if stats:
                extra["argmax_stats"] = stats.as_metrics()
            if arm_env:
                extra["guard_arm"] = arm
                extra["guards"] = finishing_guard_report()
            if fires:
                extra["guard_fires"] = fires
            annotate_wide_bench(
                checkpoint_id, greedy, sampled, games, skill_level,
                key=f"wide_bench{suffix}" if suffix else "wide_bench",
                extra=extra,
                sampler_path=sampler_path,
                source=f"wide_bench{suffix}")
            print(f"Annotated registry entry {checkpoint_id} with wide-bench metrics.")
        if result_path:
            cache_base = os.path.normpath(cache)
            payload = {
                "games": games,
                "vs_stockfish_skill": skill_level,
                "sampler_path": sampler_path,
                "checkpoint_id": checkpoint_id or None,
                "source": f"wide_bench{suffix}",
                "policy": policy_stamp,
                "greedy": greedy.as_metrics(),
                "sampled": sampled.as_metrics() if sampled is not None else None,
                # The per-game archives the phase splits are computed from.
                "greedy_games_archive": campaign_resume.bench_games_archive_path(
                    f"{cache_base}.games.jsonl"),
                "sampled_games_archive": campaign_resume.bench_games_archive_path(
                    f"{cache_base}.sampled.games.jsonl"),
            }
            if router is not None:
                payload["routing"] = router.routing_metrics()
            _persist_result_then_consume_cache(
                result_path,
                payload,
                cache_base,
            )
            print(f"Wrote wide-bench result to {result_path}")
        rs.finish(note=f"wide bench {games}+{games} done")
    except BaseException as e:  # report the failure, then re-raise
        rs.fail(str(e))
        raise


if __name__ == "__main__":
    main()
