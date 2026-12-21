"""
rawlit_run.py -- raw chess-literature pretraining stage before terse SFT
========================================================================

Task #522, pre-registered in ``docs/research/RAWLIT_PREREG.md`` (read that
first; the decision rule below is fixed there BEFORE any training).

The question: does an **additive** unanchored raw-text stage (books, game
comments, articles -- plain next-token rows, no FEN grounding) on a fresh
``Qwen/Qwen3-8B`` make the subsequent terse 1M-row SFT land higher at matched
terse budget? ChessGPT-style staging, NOT a fixed-budget placement re-run.

Three arms, all rank-128 / batch 128 / constant LR / trainer shuffle OFF:

    control   fresh base -> the shared 1M-row production-recipe corpus
    rawstage  fresh base -> raw-literature stage corpus (v4+v5 minus held-out)
    treat     rawstage final training state -> the SAME corpus file

``control`` and ``treat`` train the byte-identical corpus file (sha256
asserted between arms); the raw stage is the only difference. The stage
checkpoint is characterized descriptively (held-out perplexity + terse
probe) and never wide-benched -- it has never seen a FEN.

Launch (never by hand -- workflow only):

    touch chess-trainer/artifacts/.arm-rawlit
    # then restart the workflow running scripts/rawlit_launcher.sh

Durable resume: campaign doc phases + per-arm trainer status docs; a reboot
re-enters whatever phase was in flight. One training lane at a time.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import sys
import time

# --------------------------------------------------------------------------- #
# Campaign env -- BEFORE any chess_trainer import that reads env at import.
# --------------------------------------------------------------------------- #
os.environ["PRODMIX_NAME"] = "rawlit"
_DEFAULTS = {
    "PRODMIX_TOTAL_ROWS": "1000000",
    # Object-storage frontier scan (max offset+consumed over every mirrored
    # corpus meta = fresh2m's 58.6M + 2.0M). Derivation in RAWLIT_PREREG.md.
    "GENERAL_OFFSET_ROWS": "60600000",
    "PRODMIX_EG_FRACTION": "0.30",
    "LORA_RANK": "128",
    "SFT_BATCH_SIZE": "128",
    "WIDE_BENCH_GAMES": "50",
    "RAWLIT_ARGMAX_GAMES": "50",
    "RAWLIT_ESCALATE_GAMES": "150",
    "TRAIN_LANES": "1",            # serial: control -> rawstage -> treat
    "MODEL_NAME": "Qwen/Qwen3-8B",
}
for _k, _v in _DEFAULTS.items():
    os.environ.setdefault(_k, _v)
# The orchestrator itself must never run namespaced or resume-y; arms get
# their own CKPT_PREFIX / SFT_INIT_FROM through train_lanes job env.
for _k in ("CKPT_PREFIX", "SFT_RESUME", "SFT_INIT_FROM"):
    os.environ.pop(_k, None)

from chess_trainer import ab_stats                      # noqa: E402
from chess_trainer import bench_lanes                   # noqa: E402
from chess_trainer import checkpoints                   # noqa: E402
from chess_trainer import cot_guard                     # noqa: E402
from chess_trainer import dataset_registry              # noqa: E402
from chess_trainer import pointer_file                  # noqa: E402
from chess_trainer import prodmix_run as pm             # noqa: E402
from chess_trainer import train_lanes                   # noqa: E402
from chess_trainer import verdict_fallback              # noqa: E402
from chess_trainer import verdict_tables                # noqa: E402
from chess_trainer.run_status import RunStatus          # noqa: E402

# Paths are deliberate literals (NOT derived from pm) so a stale pm module
# import can never silently retarget this campaign; main() asserts they agree.
ART = "chess-trainer/artifacts"
CAMPAIGN_PATH = f"{ART}/rawlit_campaign.json"
CORPUS_OUT = f"{ART}/rawlit_dataset.jsonl"
STAGE_OUT = f"{ART}/rawlit_stage.jsonl"
HELDOUT_OUT = f"{ART}/rawlit_stage_heldout.jsonl"
RESULTS_PATH = "chess-trainer/docs/research/rawlit_results.json"
VERDICT_PATH = "chess-trainer/docs/research/RAWLIT_VERDICT.md"
PREREG_PATH = "chess-trainer/docs/research/RAWLIT_PREREG.md"

RUN = "rawlit"                      # campaign doc id + lane grouping
BASE_MODEL = os.environ["MODEL_NAME"]
GAMES = int(os.environ["WIDE_BENCH_GAMES"])
ARGMAX_GAMES = int(os.environ["RAWLIT_ARGMAX_GAMES"])
ESCALATE_GAMES = int(os.environ["RAWLIT_ESCALATE_GAMES"])
FALLBACK_BAND = 0.03                # pre-registered fixed band, argmax rescue rate
HELDOUT_ROWS = 2000
PPL_SAMPLE = 512                    # fixed held-out subsample scored for ppl
PROBE_POSITIONS = 200               # terse-interface probe size
STAGE_SEED = 522
RAW_POOL = ("rawtext_chunks_v4", "rawtext_chunks_v5")
GO_MIN_TOKENS = 50_000_000          # declared in RAWLIT_PREREG.md before v5 ran

CONTROL, RAWSTAGE, TREAT = "control", "rawstage", "treat"
BENCH_TARGETS = (CONTROL, TREAT)

RULE = (
    "treat OPENS the raw-pretraining lever iff, vs control at matched terse "
    "budget: sampled completion gain > cross_arm_threshold(games) AND argmax "
    "fallback_move_rate not worse by > 3pp AND argmax greedy match does not "
    "lose beyond the band AND corroboration does not reverse it; |gain| "
    "inside the band at 50 games escalates control+treat to 150 games; "
    "anything else CLOSES the lever at this budget. Stage checkpoint is "
    "characterized descriptively only (held-out ppl + terse probe)."
)


def _read_json(path: str) -> dict | None:
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def _sanitize(o):
    """NaN/Inf -> None recursively; bare NaN in JSON poisons JS readers."""
    if isinstance(o, dict):
        return {k: _sanitize(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_sanitize(v) for v in o]
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return o


def _file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _line_digest(lines: list[str]) -> str:
    """Order-independent digest of a multiset of corpus rows (cotorder's)."""
    h = sorted(hashlib.sha256(ln.encode()).hexdigest() for ln in lines)
    return hashlib.sha256("".join(h).encode()).hexdigest()


def _read_lines(path: str) -> list[str]:
    with open(path) as f:
        return [ln for ln in f.read().splitlines() if ln.strip()]


# --------------------------------------------------------------------------- #
# Phase 1: supply gate (GO/NO-GO declared in the prereg)
# --------------------------------------------------------------------------- #
def _meta_tokens(meta: dict | None, rows: list[dict] | None = None) -> int | None:
    """Measured token count for a raw slice: meta first, then per-row field."""
    for src in (meta or {}), ((meta or {}).get("params") or {}):
        for field in ("total_tokens", "tokens"):
            v = src.get(field)
            if isinstance(v, (int, float)) and v > 0:
                return int(v)
    if rows and all(isinstance(r.get("tokens"), (int, float)) for r in rows[:50]):
        return int(sum(r.get("tokens", 0) for r in rows))
    return None


def pool_go(total_tokens: int, threshold: int = GO_MIN_TOKENS) -> bool:
    return total_tokens >= threshold


def _load_raw_pool() -> tuple[list[dict], dict]:
    """Pull v4+v5, return (rows, supply_report). Hard-fails on unmeasured tokens."""
    rows: list[dict] = []
    per_key: dict[str, dict] = {}
    for key in RAW_POOL:
        path, meta_path = f"{ART}/{key}.jsonl", f"{ART}/{key}.meta.json"
        dataset_registry.pull(key, path, meta_path)
        if not os.path.exists(path):
            raise SystemExit(f"raw pool slice {key} not available locally or "
                             f"in object storage; cannot run the supply gate")
        meta = _read_json(meta_path)
        krows = [json.loads(ln) for ln in _read_lines(path)]
        toks = _meta_tokens(meta, krows)
        if toks is None:
            raise SystemExit(f"slice {key}: no measured token count in meta or "
                             f"rows -- the GO gate needs measured tokens")
        per_key[key] = {"rows": len(krows), "tokens": toks}
        rows.extend(krows)
    total_tokens = sum(v["tokens"] for v in per_key.values())
    report = {
        "keys": per_key,
        "total_rows": len(rows),
        "total_tokens": total_tokens,
        "go_min_tokens": GO_MIN_TOKENS,
        "go": pool_go(total_tokens),
    }
    return rows, report


# --------------------------------------------------------------------------- #
# Phase 2: stage corpus (shuffled once, held-out slice split off)
# --------------------------------------------------------------------------- #
def split_stage_rows(rows: list[dict], heldout: int = HELDOUT_ROWS,
                     seed: int = STAGE_SEED) -> tuple[list[dict], list[dict], int]:
    """Dedup (exact completion), shuffle once, split held-out/stage.

    Returns (stage_rows, heldout_rows, dup_drops). Deterministic in ``seed``.
    """
    seen: set[str] = set()
    uniq: list[dict] = []
    for r in rows:
        k = hashlib.sha256(r["completion"].encode()).hexdigest()
        if k in seen:
            continue
        seen.add(k)
        uniq.append(r)
    drops = len(rows) - len(uniq)
    rng = random.Random(seed)
    rng.shuffle(uniq)
    if len(uniq) <= heldout:
        raise SystemExit(f"raw pool too small to split: {len(uniq)} rows "
                         f"<= {heldout} held-out")
    return uniq[heldout:], uniq[:heldout], drops


def _write_jsonl(path: str, rows: list[dict]) -> None:
    tmp = f"{path}.tmp"
    with open(tmp, "w") as f:
        for r in rows:
            f.write(json.dumps(_sanitize(r), allow_nan=False) + "\n")
    os.replace(tmp, path)


def _build_stage(rs: RunStatus) -> dict:
    campaign = _read_json(CAMPAIGN_PATH) or {}
    got = campaign.get("stage_report")
    if got and os.path.exists(STAGE_OUT) and os.path.exists(HELDOUT_OUT):
        print(f"[stage] already built: {got['rows']} rows; skipping.")
        return got
    rs.update(phase="stage_corpus", force=True)
    rows, supply = _load_raw_pool()
    if not supply["go"]:
        # NO-GO: record and stop cheaply (prereg gate). main() handles exit.
        pm._update_campaign(supply=supply, state="supply_no_go")
        return {"no_go": True, "supply": supply}
    stage_rows, held_rows, drops = split_stage_rows(rows)
    _write_jsonl(STAGE_OUT, stage_rows)
    _write_jsonl(HELDOUT_OUT, held_rows)
    batch = int(os.environ["SFT_BATCH_SIZE"])
    report = {
        "rows": len(stage_rows),
        "heldout_rows": len(held_rows),
        "dup_drops": drops,
        "steps": (len(stage_rows) + batch - 1) // batch,
        "seed": STAGE_SEED,
        "digest": _line_digest(_read_lines(STAGE_OUT)),
        "supply": supply,
    }
    for key, path, n in (
            (f"rawlit_stage_s{len(stage_rows)}", STAGE_OUT, len(stage_rows)),
            (f"rawlit_stage_heldout_s{len(held_rows)}", HELDOUT_OUT,
             len(held_rows))):
        params = {"campaign": RUN, "seed": STAGE_SEED, "pool": list(RAW_POOL),
                  "heldout_rows": len(held_rows), "dup_drops": drops,
                  "digest": _line_digest(_read_lines(path))}
        meta_path = f"{ART}/{key}.meta.json"
        pointer_file.write_json_atomic(meta_path, {"rows": n, "params": params})
        try:
            dataset_registry.push(key, path, meta_path, rows=n,
                                  exhausted=True, params=params)
            report.setdefault("pushed", []).append(key)
        except Exception as e:                        # noqa: BLE001
            print(f"  WARNING: object-storage push failed for {key}: {e} "
                  "(campaign continues; push before declaring done)")
    pm._update_campaign(stage_report=report, supply=supply)
    print(f"[stage] {report['rows']} rows ({report['steps']} steps), "
          f"{report['heldout_rows']} held out, {drops} dups dropped.")
    return report


# --------------------------------------------------------------------------- #
# Phase 3: the shared terse corpus + identity digests
# --------------------------------------------------------------------------- #
def _corpus_digests(rs: RunStatus) -> dict:
    campaign = _read_json(CAMPAIGN_PATH) or {}
    got = campaign.get("corpus_digest")
    if got and got.get("file_sha256"):
        return got
    rs.update(phase="corpus_digest", force=True)
    t0 = time.time()
    digest = {
        "file_sha256": _file_sha256(CORPUS_OUT),
        "multiset": _line_digest(_read_lines(CORPUS_OUT)),
        "rows": sum(1 for _ in open(CORPUS_OUT)),
    }
    pm._update_campaign(corpus_digest=digest)
    print(f"[corpus] digests recorded in {time.time()-t0:.0f}s: "
          f"sha256 {digest['file_sha256'][:12]}..., rows {digest['rows']}.")
    return digest


def _assert_corpus_identity() -> None:
    rec = ((_read_json(CAMPAIGN_PATH) or {}).get("corpus_digest") or {})
    want = rec.get("file_sha256")
    if not want:
        raise SystemExit("corpus digest missing from campaign doc; refusing "
                         "to train treat on an unverified corpus")
    got = _file_sha256(CORPUS_OUT)
    if got != want:
        raise SystemExit(
            f"corpus file changed between arms: sha256 {got[:16]} != recorded "
            f"{want[:16]} -- control and treat MUST train the identical file")


# --------------------------------------------------------------------------- #
# Phase 4: training (serial lanes; treat inits from the stage state)
# --------------------------------------------------------------------------- #
def _arm_env(modes: str, *extra: tuple[str, str]) -> tuple[tuple[str, str], ...]:
    env = (
        ("MODEL_NAME", BASE_MODEL),
        ("SFT_SHUFFLE", "0"),          # the stage boundary must be real
        ("SFT_MODES", modes),
        ("LORA_RANK", os.environ["LORA_RANK"]),
    )
    return env + extra


def _jobs_phase1(steps_sft: int, steps_stage: int) -> list[train_lanes.TrainJob]:
    return [
        train_lanes.TrainJob(
            arm=CONTROL, prefix="rawlit_control_", steps=steps_sft,
            dataset_path=CORPUS_OUT,
            status_path=f"{ART}/rawlit_control_status.json",
            run_id="rawlit_control_sft", campaign=RUN,
            env=_arm_env("terse,cot"), label="control:1M-corpus-only"),
        train_lanes.TrainJob(
            arm=RAWSTAGE, prefix="rawlit_rawstage_", steps=steps_stage,
            dataset_path=STAGE_OUT,
            status_path=f"{ART}/rawlit_rawstage_status.json",
            run_id="rawlit_rawstage_sft", campaign=RUN,
            # prose model: no mid-run game benches, keep it out of explain routing
            env=_arm_env("terse", ("SFT_BENCH_EVERY", "0")),
            label="rawstage:raw-literature"),
    ]


def _job_treat(steps_sft: int) -> train_lanes.TrainJob:
    return train_lanes.TrainJob(
        arm=TREAT, prefix="rawlit_treat_", steps=steps_sft,
        dataset_path=CORPUS_OUT,
        status_path=f"{ART}/rawlit_treat_status.json",
        run_id="rawlit_treat_sft", campaign=RUN,
        env=_arm_env("terse,cot", ("SFT_INIT_FROM", "rawlit_rawstage_sft")),
        label="treat:rawstage-then-corpus")


def _require_stage_state() -> str:
    ptr = checkpoints.load_pointer("rawlit_rawstage_sft")
    # State-vs-sampler rule lives in exactly one place (checkpoints module);
    # CheckpointKindError names the offending input and fails the campaign.
    return checkpoints.require_state_checkpoint(ptr, "rawlit_rawstage_sft pointer")


def _train(rs: RunStatus, stage_report: dict) -> dict:
    batch = int(os.environ["SFT_BATCH_SIZE"])
    steps_sft = (pm.TOTAL + batch - 1) // batch
    rs.update(phase="train_phase1", force=True)
    out = dict(train_lanes.run_trainings(
        _jobs_phase1(steps_sft, stage_report["steps"]), rs=rs))
    _require_stage_state()
    _assert_corpus_identity()
    rs.update(phase="train_treat", force=True)
    out.update(train_lanes.run_trainings([_job_treat(steps_sft)], rs=rs))
    arms_out = {arm: {"checkpoint_id": d.get("checkpoint_id"),
                      "sampler_path": d.get("sampler_path")}
                for arm, d in out.items()}
    pm._update_campaign(arms_out=arms_out)
    return arms_out


# --------------------------------------------------------------------------- #
# Phase 5: benches (wide + argmax) for control/treat only
# --------------------------------------------------------------------------- #
def _restore_prior_bench(ckpt_id: str, arm: str, key: str, games: int) -> None:
    """Re-annotate the registry from a prior results doc, if it has this bench."""
    entry = checkpoints.get_checkpoint(ckpt_id) or {}
    existing = (entry.get("metrics") or {}).get(key)
    if existing and existing.get("games", 0) >= games:
        return
    prior = ((_read_json(RESULTS_PATH) or {}).get("arms") or {}).get(arm) or {}
    if (prior.get("checkpoint_id") == ckpt_id
            and (prior.get(key) or {}).get("games", 0) >= games):
        print(f"  {key} restored from prior results doc for {ckpt_id}.")
        checkpoints.merge_metrics(ckpt_id, {key: prior[key]})


def _bench_jobs(arms_out: dict, games: int,
                targets: list[str] | None = None) -> list[bench_lanes.BenchJob]:
    jobs: list[bench_lanes.BenchJob] = []
    for arm in (targets or BENCH_TARGETS):
        out = arms_out[arm]
        _restore_prior_bench(out["checkpoint_id"], arm, "wide_bench", games)
        jobs.append(bench_lanes.BenchJob(
            checkpoint_id=out["checkpoint_id"], sampler_path=out["sampler_path"],
            key="wide_bench", games=games, label=f"{arm}:wide_bench",
            campaign=RUN))
        _restore_prior_bench(out["checkpoint_id"], arm, "wide_bench_argmax",
                             ARGMAX_GAMES)
        jobs.append(bench_lanes.BenchJob(
            checkpoint_id=out["checkpoint_id"], sampler_path=out["sampler_path"],
            key="wide_bench_argmax", games=ARGMAX_GAMES,
            env=(("WIDE_BENCH_ARGMAX", "1"),),
            label=f"{arm}:wide_bench_argmax", campaign=RUN))
    return jobs


def _collect_benches(arms_out: dict, games: int, rs: RunStatus,
                     targets: list[str] | None = None) -> None:
    results = bench_lanes.run_benches(_bench_jobs(arms_out, games, targets),
                                      rs=rs)
    for arm in (targets or BENCH_TARGETS):
        ckpt = arms_out[arm]["checkpoint_id"]
        for key in ("wide_bench", "wide_bench_argmax"):
            got = results.get((ckpt, key))
            if got is None:  # adopted from registry annotation instead
                got = ((checkpoints.get_checkpoint(ckpt) or {})
                       .get("metrics") or {}).get(key)
            if not got:
                raise SystemExit(f"bench {key} missing for arm {arm} ({ckpt})")
            arms_out[arm][key] = got


def _cot_interface_bench(ckpt_id: str, sampler_path: str) -> dict:
    """CoT-prompt interface metrics on the frozen pack, cached on the entry."""
    entry = checkpoints.get_checkpoint(ckpt_id) or {}
    existing = (entry.get("metrics") or {}).get("cot_interface")
    if existing:
        print(f"  cot interface bench already annotated on {ckpt_id}; skipping.")
        return existing

    from chess_trainer import frozen_eval
    from chess_trainer.tinker_io import (ResilientSamplingClient,
                                         batch_sample_moves,
                                         make_sampling_params)

    pack = frozen_eval.load_pack(frozen_eval.build_pack())
    sampling_client = ResilientSamplingClient(model_path=sampler_path)
    tokenizer = sampling_client.get_tokenizer()

    def sample_fn(prompts, n, temperature):
        params = make_sampling_params(temperature=temperature, cot=True)
        groups = batch_sample_moves(sampling_client, tokenizer, prompts, n, params)
        return [[s.text for s in g] for g in groups]

    metrics = frozen_eval.evaluate_pack(sample_fn, pack, sampled_n=1)
    metrics = {k: (None if isinstance(v, float) and not math.isfinite(v) else v)
               for k, v in metrics.items()}
    prior = (checkpoints.get_checkpoint(ckpt_id) or {}).get("metrics") or {}
    checkpoints.annotate_checkpoint(
        ckpt_id, metrics={**prior, "cot_interface": metrics})
    return metrics


# --------------------------------------------------------------------------- #
# Phase 6: stage-boundary characterization (descriptive ONLY)
# --------------------------------------------------------------------------- #
def _mean_nll(sampling_client, tokenizer, rows: list[dict],
              batch: int = 64) -> dict:
    """Teacher-forced mean NLL per completion token over ``rows``.

    Runs on a *sampling* client -- ``compute_logprobs`` is a sampler-API
    method; training clients don't have it (the first campaign run died
    right here). Each slice goes through ``run_resilient`` so a hung
    session costs one bounded retry, not the whole pass.
    """
    import tinker.types as tt
    from chess_trainer.tinker_io import encode, run_resilient

    encoded = []
    for r in rows:
        encoded.append((encode(tokenizer, r["prompt"]),
                        encode(tokenizer, r["completion"])))

    total_nll, total_toks = 0.0, 0
    for lo in range(0, len(encoded), batch):
        chunk = encoded[lo:lo + batch]

        def _score_chunk(client, chunk=chunk):
            futs = [client.compute_logprobs(
                        tt.ModelInput.from_ints(ids + toks))
                    for ids, toks in chunk]
            out = []
            for (ids, toks), fut in zip(chunk, futs):
                lp = fut.result()
                span = lp[len(ids):len(ids) + len(toks)]
                if any(v is None for v in span):
                    raise SystemExit(
                        "compute_logprobs returned None inside a "
                        "completion span -- refusing to zero-fill")
                out.append((-sum(span), len(span)))
            return out

        for nll, ntok in run_resilient(sampling_client, _score_chunk,
                                       label="heldout_ppl"):
            total_nll += nll
            total_toks += ntok
    mean = total_nll / max(1, total_toks)
    return {"rows": len(rows), "tokens": total_toks,
            "mean_nll": round(mean, 4), "ppl": round(math.exp(mean), 2)}


def _terse_probe(sampler) -> dict:
    """Greedy terse-interface probe on frozen-pack FENs (legal/format rate)."""
    import chess

    from chess_trainer import chess_core, frozen_eval
    from chess_trainer.tinker_io import batch_sample_moves, make_sampling_params

    pack = frozen_eval.load_pack(frozen_eval.build_pack())[:PROBE_POSITIONS]
    boards = [chess.Board(r["fen"]) for r in pack]
    prompts = [chess_core.render_prompt(b, cot=False) for b in boards]
    tokenizer = sampler.get_tokenizer()
    params = make_sampling_params(temperature=0.0, cot=False)
    groups = batch_sample_moves(sampler, tokenizer, prompts, 1, params)
    legal = fmt = 0
    for board, g in zip(boards, groups):
        parsed = chess_core.parse_move(g[0].text, board, cot=False)
        fmt += bool(parsed.format_ok)
        legal += bool(parsed.legal and parsed.move is not None)
    n = len(pack)
    return {"positions": n, "legal_rate": round(legal / n, 4),
            "format_rate": round(fmt / n, 4)}


def _characterize_stage(rs: RunStatus, arms_out: dict) -> dict:
    campaign = _read_json(CAMPAIGN_PATH) or {}
    got = campaign.get("stage_characterization")
    if got:
        print("[characterize] already recorded; skipping.")
        return got
    rs.update(phase="characterize_stage", force=True)
    from chess_trainer.tinker_io import ResilientSamplingClient

    held = [json.loads(ln) for ln in _read_lines(HELDOUT_OUT)][:PPL_SAMPLE]
    # Both the held-out ppl and the terse probe run on SAMPLING clients:
    # compute_logprobs does not exist on training clients, and the stage
    # checkpoint is scored via its exported sampler path.
    base_sc = ResilientSamplingClient(base_model=BASE_MODEL)
    stage_sc = ResilientSamplingClient(
        model_path=arms_out[RAWSTAGE]["sampler_path"])
    out = {
        "heldout_ppl": {
            "base": _mean_nll(base_sc, base_sc.get_tokenizer(), held),
            "rawstage": _mean_nll(stage_sc, stage_sc.get_tokenizer(), held),
        },
        "terse_probe": {
            "base": _terse_probe(base_sc),
            "rawstage": _terse_probe(stage_sc),
        },
        "note": "descriptive only -- never part of the decision rule",
    }
    pm._update_campaign(stage_characterization=_sanitize(out))
    print(f"[characterize] base ppl {out['heldout_ppl']['base']['ppl']} -> "
          f"rawstage {out['heldout_ppl']['rawstage']['ppl']}; terse probe "
          f"legal {out['terse_probe']['base']['legal_rate']} -> "
          f"{out['terse_probe']['rawstage']['legal_rate']}.")
    return out


# --------------------------------------------------------------------------- #
# Phase 7: pre-registered decision
# --------------------------------------------------------------------------- #
def _noise_threshold(games: int) -> float:
    return ab_stats.cross_arm_threshold(games)


def _sampled_completion(arm_out: dict) -> float | None:
    v = ((arm_out.get("wide_bench") or {}).get("sampled") or {}).get(
        "completion_rate")
    return float(v) if isinstance(v, (int, float)) else None


def _argmax_greedy(arm_out: dict, field: str) -> float | None:
    v = ((arm_out.get("wide_bench_argmax") or {}).get("greedy") or {}).get(field)
    return float(v) if isinstance(v, (int, float)) else None


def _gain(arms_out: dict) -> float | None:
    """PRIMARY 1: sampled completion delta, treat - control."""
    t = _sampled_completion(arms_out.get(TREAT) or {})
    c = _sampled_completion(arms_out.get(CONTROL) or {})
    return None if t is None or c is None else t - c


def fallback_delta(arms_out: dict) -> float | None:
    """PRIMARY 2: argmax rescue-fire delta, treat - control (lower = better)."""
    t = _argmax_greedy(arms_out.get(TREAT) or {}, "fallback_move_rate")
    c = _argmax_greedy(arms_out.get(CONTROL) or {}, "fallback_move_rate")
    return None if t is None or c is None else t - c


def guard_ok(arms_out: dict, thr: float) -> tuple[bool, list[str]]:
    """Shipped-policy guards: argmax match not lost beyond band + fallback band."""
    notes: list[str] = []
    ok = True
    fd = fallback_delta(arms_out)
    if fd is None:
        return False, ["argmax fallback_move_rate unmeasured on an arm"]
    if fd > FALLBACK_BAND:
        ok = False
        notes.append(f"argmax fallback_move_rate worsened {fd:+.3f} "
                     f"(> +{FALLBACK_BAND:.2f} band): move-level legality lost")
    tm = _argmax_greedy(arms_out.get(TREAT) or {}, "match_score")
    cm = _argmax_greedy(arms_out.get(CONTROL) or {}, "match_score")
    if tm is None or cm is None:
        return False, notes + ["argmax match_score unmeasured on an arm"]
    if tm < cm - thr:
        ok = False
        notes.append(f"argmax greedy match lost beyond the band "
                     f"({tm:.3f} vs {cm:.3f}, band {thr:.3f})")
    return ok, notes


def needs_escalation(arms_out: dict, thr: float) -> bool:
    g = _gain(arms_out)
    return g is not None and abs(g) < thr


def decide(arms_out: dict, thr: float, ratings: dict | None = None) -> dict:
    """Apply the pre-registered rule; returns the full decision record."""
    g = _gain(arms_out)
    fd = fallback_delta(arms_out)
    g_ok, g_notes = guard_ok(arms_out, thr)
    winner, notes = verdict_fallback.pick_guarded_winner(
        [TREAT], lambda _a: g, lambda _a: g_ok, thr)
    notes = g_notes + notes
    winner, corro, cnotes = verdict_fallback.corroborate(
        winner, thr, control=CONTROL, ratings=ratings or {}, label="arm")
    notes += cnotes
    if g is not None and g <= -thr:
        notes.append(f"HARM: treat is {g:+.3f} sampled completion vs control, "
                     "beyond the band -- the raw stage actively hurt")
    verdict = "OPEN" if winner == TREAT else "CLOSED"
    return {
        "verdict": verdict, "winner": winner,
        "gain_sampled_completion": g, "fallback_delta": fd,
        "threshold": thr, "fallback_band": FALLBACK_BAND,
        "guard_ok": g_ok, "corroboration": corro, "notes": notes,
    }


def _escalate(arms_out: dict, thr: float, rs: RunStatus) -> dict:
    """Re-bench control+treat at ESCALATE_GAMES when the call is inside the band.

    Recorded in the campaign doc BEFORE the re-bench: the 150-game annotation
    overwrites the 50-game one, so a restart must escalate the same pair.
    """
    prior = (_read_json(CAMPAIGN_PATH) or {}).get("escalation") or {}
    if not prior.get("games"):
        if not needs_escalation(arms_out, thr):
            g = _gain(arms_out)
            reason = (f"gain {g:+.3f} is outside the ±{thr:.3f} band; more "
                      "games cannot change the call" if g is not None
                      else "gain unmeasured")
            print(f"  no escalation: {reason}")
            return {"skipped_reason": reason}
        prior = {"games": ESCALATE_GAMES,
                 "from_games": GAMES, "from_threshold": round(thr, 4),
                 "margin": round(_gain(arms_out), 4)}
        pm._update_campaign(escalation=prior)
        print(f"  escalating {CONTROL}+{TREAT} to {ESCALATE_GAMES} games: "
              f"margin {prior['margin']:+.3f} inside ±{thr:.3f}.")
    else:
        print(f"  escalation already decided at {prior['games']} games.")
    rs.update(phase="bench_escalated", force=True)
    _collect_benches(arms_out, ESCALATE_GAMES, rs,
                     targets=[CONTROL, TREAT])
    return prior


# --------------------------------------------------------------------------- #
# Phase 8: verdict + results docs
# --------------------------------------------------------------------------- #
def _fmt(v, pct=False, digits=3):
    if v is None:
        return "--"
    if pct:
        return f"{100.0 * v:.1f}%"
    return f"{v:.{digits}f}"


def _bench_row(arms_out: dict, label: str, getter) -> str:
    c, t = getter(arms_out.get(CONTROL) or {}), getter(arms_out.get(TREAT) or {})
    d = None if c is None or t is None else t - c
    return (f"| {label} | {_fmt(c)} | {_fmt(t)} | "
            f"{'--' if d is None else f'{d:+.3f}'} |")


def _verdict_text(arms_out: dict, decision: dict, char: dict,
                  stage_report: dict, digest: dict, escalation: dict) -> str:
    def wb(field, split="sampled"):
        return lambda a: ((a.get("wide_bench") or {}).get(split) or {}).get(field)

    games = ((arms_out.get(CONTROL) or {}).get("wide_bench") or {}).get("games")
    lines = [
        "# RAWLIT verdict -- raw chess-literature pretraining stage (task #522)",
        "",
        f"**Verdict: lever {decision['verdict']}"
        + (" -- the raw stage did not move the terse endpoint at matched "
           "budget.**" if decision["verdict"] == "CLOSED" else
           " -- the raw stage shifted the terse endpoint; escalate budget in "
           "a follow-up.**"),
        "",
        f"Pre-registered rule ({os.path.basename(PREREG_PATH)}): {RULE}",
        "",
        "Self-contained drift note: the fresh-base placement campaign's "
        "control checkpoint and corpus were never persisted, so both arms "
        "trained HERE from fresh Qwen3-8B on today's production recipe "
        "(prereg drift section). Cross-refs: COTORDER_VERDICT.md (fresh-base "
        "ordering parked), RAWTEXT_SUPPLY.md (v4/v5 pool).",
        "",
        "## Arms",
        "",
        "| arm | init | trains on | steps |",
        "|---|---|---|---|",
        f"| control | fresh {BASE_MODEL} | 1M-row corpus "
        f"(sha256 {digest.get('file_sha256', '')[:12]}...) | "
        f"{(pm.TOTAL + int(os.environ['SFT_BATCH_SIZE']) - 1) // int(os.environ['SFT_BATCH_SIZE'])} |",
        f"| rawstage | fresh {BASE_MODEL} | raw pool {stage_report.get('rows')} "
        f"rows / ~{stage_report.get('supply', {}).get('total_tokens', 0) // 1_000_000}M tokens | "
        f"{stage_report.get('steps')} |",
        "| treat | rawstage final state (Adam carried) | the SAME corpus file | "
        f"{(pm.TOTAL + int(os.environ['SFT_BATCH_SIZE']) - 1) // int(os.environ['SFT_BATCH_SIZE'])} |",
        "",
        f"## Bench ({games} games; argmax {ARGMAX_GAMES} games)",
        "",
        "| metric | control | treat | delta |",
        "|---|---|---|---|",
        _bench_row(arms_out, "sampled completion (PRIMARY 1)",
                   wb("completion_rate")),
        _bench_row(arms_out, "argmax fallback rate (PRIMARY 2, lower better)",
                   lambda a: _argmax_greedy(a, "fallback_move_rate")),
        _bench_row(arms_out, "sampled match", wb("match_score")),
        _bench_row(arms_out, "greedy completion", wb("completion_rate", "greedy")),
        _bench_row(arms_out, "greedy match", wb("match_score", "greedy")),
        _bench_row(arms_out, "argmax match (guard)",
                   lambda a: _argmax_greedy(a, "match_score")),
        _bench_row(arms_out, "sampled blunder rate", wb("blunder_rate")),
        _bench_row(arms_out, "sampled severe blunders",
                   wb("severe_blunder_rate")),
        "",
        f"Decision: gain {_fmt(decision['gain_sampled_completion'])} vs band "
        f"±{decision['threshold']:.3f}; fallback delta "
        f"{_fmt(decision['fallback_delta'])} vs +{FALLBACK_BAND:.2f}; guards "
        f"{'passed' if decision['guard_ok'] else 'FAILED'}.",
        "",
    ]
    if escalation.get("games"):
        lines += [f"Escalated to {escalation['games']} games (first-round "
                  f"margin {escalation.get('margin'):+.3f} inside "
                  f"±{escalation.get('from_threshold'):.3f}).", ""]
    for n in decision["notes"]:
        lines.append(f"- {n}")
    ppl, probe = char.get("heldout_ppl", {}), char.get("terse_probe", {})
    lines += [
        "",
        "## Stage boundary (descriptive only -- never in the rule)",
        "",
        "| model | held-out ppl | mean NLL | terse legal | terse format |",
        "|---|---|---|---|---|",
        f"| fresh base | {_fmt((ppl.get('base') or {}).get('ppl'), digits=2)} | "
        f"{_fmt((ppl.get('base') or {}).get('mean_nll'))} | "
        f"{_fmt((probe.get('base') or {}).get('legal_rate'))} | "
        f"{_fmt((probe.get('base') or {}).get('format_rate'))} |",
        f"| rawstage | {_fmt((ppl.get('rawstage') or {}).get('ppl'), digits=2)} | "
        f"{_fmt((ppl.get('rawstage') or {}).get('mean_nll'))} | "
        f"{_fmt((probe.get('rawstage') or {}).get('legal_rate'))} | "
        f"{_fmt((probe.get('rawstage') or {}).get('format_rate'))} |",
        "",
        "## CoT interface (reported, not disqualifying)",
        "",
        "| arm | greedy legal | format | grounded | mean regret cp |",
        "|---|---|---|---|---|",
    ]
    for arm in BENCH_TARGETS:
        ci = (arms_out.get(arm) or {}).get("cot_interface") or {}
        lines.append(
            f"| {arm} | {_fmt(ci.get('greedy_legal_rate'))} | "
            f"{_fmt(ci.get('greedy_format_rate') or ci.get('greedy_format_ok_rate'))} | "
            f"{_fmt(ci.get('grounded_claim_rate'))} | "
            f"{_fmt(ci.get('mean_regret_cp'), digits=0)} |")
    guard = (arms_out.get(TREAT) or {}).get("cot_guard") or {}
    lines += [
        "",
        f"cot_guard (treat vs control): "
        f"{'ok' if (arms_out.get(TREAT) or {}).get('cot_guard_ok') else 'FLAGGED'}"
        f" -- reported only; both arms carry the same 8% blend.",
        "",
        "## Supply (GO gate)",
        "",
        "| slice | rows | tokens |",
        "|---|---|---|",
    ]
    supply = stage_report.get("supply", {})
    for key, v in (supply.get("keys") or {}).items():
        lines.append(f"| {key} | {v['rows']:,} | {v['tokens']:,} |")
    lines += [
        f"| **total (gate >= {GO_MIN_TOKENS:,})** | {supply.get('total_rows', 0):,} "
        f"| {supply.get('total_tokens', 0):,} |",
        "",
        "Full numbers: `rawlit_results.json`. Stage corpus digest "
        f"`{stage_report.get('digest', '')[:12]}...`; corpus multiset "
        f"`{digest.get('multiset', '')[:12]}...`.",
        "",
    ]
    _ = guard  # (full guard detail lives in the results JSON)
    return "\n".join(lines)


def _write_results(payload: dict) -> None:
    os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)
    # write_json_atomic sanitizes non-finite floats to null and gates the
    # rename on the bytes parsing back (task #503 safe-writer contract).
    pointer_file.write_json_atomic(RESULTS_PATH, _sanitize(payload))


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main() -> int:
    print("=" * 66)
    print("RAWLIT -- raw chess-literature pretraining stage (task #522)")
    print(f"rule: {RULE}")
    print("=" * 66)
    if pm.NAME != "rawlit" or pm.CAMPAIGN_PATH != CAMPAIGN_PATH \
            or pm.CORPUS_OUT != CORPUS_OUT:
        raise SystemExit(
            f"prodmix_run imported under NAME={pm.NAME!r} (paths "
            f"{pm.CAMPAIGN_PATH}); rawlit_run must own the process -- "
            "launch via scripts/rawlit_launcher.sh")
    if not pm._check_launch_allowed():
        return 0
    rs = RunStatus(RUN, kind="campaign")
    try:
        pm._update_campaign(state="in_progress", name=RUN, rule=RULE,
                            prereg=PREREG_PATH, base_model=BASE_MODEL,
                            arms=[CONTROL, RAWSTAGE, TREAT])
        stage_report = _build_stage(rs)
        if stage_report.get("no_go"):
            print("SUPPLY NO-GO recorded; stopping cheaply per the prereg.")
            rs.finish(note="supply no-go")
            return 0
        rs.update(phase="corpus", force=True)
        pm._build_corpus(rs)
        digest = _corpus_digests(rs)
        train_lanes.warm_tokenizer()
        arms_out = _train(rs, stage_report)

        rs.update(phase="bench", force=True)
        _collect_benches(arms_out, GAMES, rs)
        campaign = _read_json(CAMPAIGN_PATH) or {}
        if not campaign.get("bench_first_round"):
            pm._update_campaign(bench_first_round=_sanitize(
                {a: {k: arms_out[a].get(k) for k in
                     ("wide_bench", "wide_bench_argmax")}
                 for a in BENCH_TARGETS}))

        rs.update(phase="cot_interface", force=True)
        for arm in BENCH_TARGETS:
            arms_out[arm]["cot_interface"] = _cot_interface_bench(
                arms_out[arm]["checkpoint_id"], arms_out[arm]["sampler_path"])
        guard, g_ok = cot_guard.cot_guard(
            arms_out[CONTROL]["cot_interface"],
            arms_out[TREAT]["cot_interface"])
        arms_out[TREAT]["cot_guard"], arms_out[TREAT]["cot_guard_ok"] = guard, g_ok

        char = _characterize_stage(rs, arms_out)

        thr = _noise_threshold(GAMES)
        escalation = _escalate(arms_out, thr, rs)
        games_final = ((arms_out[CONTROL].get("wide_bench") or {})
                       .get("games")) or GAMES
        thr_final = _noise_threshold(int(games_final))
        ratings = {a: r for a in BENCH_TARGETS
                   if (r := verdict_fallback.registry_elo(
                       arms_out[a]["checkpoint_id"])) is not None}
        decision = decide(arms_out, thr_final, ratings)

        rs.update(phase="verdict", force=True)
        for arm in (CONTROL, RAWSTAGE, TREAT):
            checkpoints.merge_metrics(
                arms_out[arm]["checkpoint_id"],
                {"rawlit": {"arm": arm, "campaign": RUN,
                            "verdict": decision["verdict"]}})
        _write_results({
            "campaign": RUN, "rule": RULE, "prereg": PREREG_PATH,
            "base_model": BASE_MODEL, "stage_report": stage_report,
            "corpus_digest": digest, "arms": arms_out,
            "stage_characterization": char, "escalation": escalation,
            "decision": decision,
            "written": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        })
        verdict_tables.write(VERDICT_PATH, _verdict_text(
            arms_out, decision, char, stage_report, digest, escalation))
        pm._update_campaign(state="done", decision=_sanitize(decision))
        rs.finish(note=f"verdict: lever {decision['verdict']}")
        print(f"RAWLIT done: lever {decision['verdict']} "
              f"(gain {decision['gain_sampled_completion']}, "
              f"thr {decision['threshold']}).")
        return 0
    except BaseException as e:
        rs.fail(f"{type(e).__name__}: {e}")
        raise


if __name__ == "__main__":
    sys.exit(main())
