"""
gpt_elo -- Elo-rate a GPT arena participant cheaply, and A/B the harness
========================================================================

GPT plays suspiciously poorly in the arena, and the harness is a plausible
culprit (task #321): the legacy harness made a fresh stateless call per ply,
never set reasoning effort, and let hidden reasoning starve the visible reply
-- which was then scored as an illegal attempt and, after 3, replaced by a
RANDOM move. Some of "GPT's" bad play may literally have been random moves.

This runner measures a GPT model's Elo on the **same calibrated ladder** the
engine is rated on (elo_calibration.json rungs + UCI_Elo levels), but cheaply:

* **Adaptive rung walk.** Start mid-ladder, ~12-16 games per rung, and only
  expand to a neighboring rung while the score is lopsided (>= 0.7 walk up,
  <= 0.3 walk down), until the rating is bracketed or the ladder ends. The fit
  is the same profile-likelihood ``fit_elo`` the engine ladder uses.
* **Ply cap** bounds tokens per game (a capped game scores a draw, exactly
  like the engine ladder's runaway cap).
* **Cost accounting.** Every OpenAI call's tokens are summed and priced
  (``GPT_ELO_PRICE_IN``/``GPT_ELO_PRICE_OUT`` USD per 1M tokens) so the report
  says what the number cost.
* **Harness A/B.** ``legacy`` replays the exact pre-#321 harness; ``improved``
  is the fixed one (chain carry-over + effort + starvation retry). Running
  ``both`` writes a verdict doc quantifying how much of GPT's weakness was
  the harness.

Results go through the standard run-status contract (one status doc + bench
line per variant) and into ``artifacts/gpt_elo.json``, which the arena UI
reads for its GPT Elo labels.

Run via the disarmed "GPT Elo" workflow launcher::

    echo '- both 12' > chess-trainer/artifacts/.arm-gpt-elo   # model harness games
    # then restart the "GPT Elo" workflow

Env:
  GPT_ELO_MODEL        OpenAI model (default: the arena's default model)
  GPT_ELO_HARNESS      legacy | improved | both      (default both)
  GPT_ELO_GAMES        games per rung                (default 12)
  GPT_ELO_MAX_PLIES    ply cap per game, draw at cap (default 120)
  GPT_ELO_START        starting rung                 (default 1320)
  GPT_ELO_LADDER       comma rungs (default sfmix-20,sfmix-10,1320,1500,1700,1900)
  GPT_ELO_WORKERS      concurrent games              (default 4)
  GPT_ELO_ATTEMPTS     attempts per move             (default arena's 3)
  GPT_ELO_REASONING_EFFORT  effort for the improved harness (default arena's)
  GPT_ELO_PRICE_IN/OUT USD per 1M input/output tokens (default 1.25 / 10.00)
  RUN_ID               status doc prefix (default gpt_elo_<model>)
"""

from __future__ import annotations

import os
import random
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import chess

from chess_trainer import stockfish_engine as sf
from chess_trainer import verdict_tables
from chess_trainer.elo_ladder import (
    UCI_ELO_MIN,
    WEAK_RUNGS,
    EloFit,
    LadderOutcome,
    aggregate_level,
    elo_move,
    fit_elo,
    load_calibration,
    weak_move,
)
from chess_trainer.pointer_file import write_json_atomic
from chess_trainer.run_status import RunStatus
from chess_trainer.webapp.arena import (
    GPT_ELO_PATH,
    GptHarnessConfig,
    GptReply,
    _default_models,
    _gpt_move,
    _openai_complete,
)

DEFAULT_LADDER = "sfmix-20,sfmix-10,1320,1500,1700,1900"
VERDICT_PATH = os.path.join("chess-trainer", "artifacts", "GPT_HARNESS_VERDICT.md")

# Bracketing thresholds for the adaptive walk: inside (LO, HI) the rung
# meaningfully constrains the fit from both sides, so we stop expanding.
_WALK_LO, _WALK_HI = 0.3, 0.7


class _Usage:
    """Thread-safe token/call accounting across all games of a variant."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0

    def add(self, reply: GptReply) -> None:
        with self.lock:
            self.calls += 1
            self.input_tokens += reply.input_tokens
            self.output_tokens += reply.output_tokens

    def cost_usd(self) -> float:
        price_in = float(os.environ.get("GPT_ELO_PRICE_IN", "1.25"))
        price_out = float(os.environ.get("GPT_ELO_PRICE_OUT", "10.0"))
        return (self.input_tokens * price_in + self.output_tokens * price_out) / 1e6

    def as_metrics(self) -> dict:
        return {
            "api_calls": self.calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "est_cost_usd": round(self.cost_usd(), 2),
        }


def _metered_completer(usage: _Usage):
    def complete(model: str, prompt: str, **kwargs) -> GptReply:
        reply = _openai_complete(model, prompt, **kwargs)
        usage.add(reply)
        return reply

    return complete


def harness_config(variant: str) -> GptHarnessConfig:
    """The two A/B arms. ``legacy`` is byte-for-byte the pre-#321 behavior;
    ``improved`` reads the arena's env knobs (with GPT_ELO_* overrides)."""
    attempts = int(os.environ.get("GPT_ELO_ATTEMPTS", "0")) or None
    if variant == "legacy":
        cfg = GptHarnessConfig.legacy()
    elif variant == "improved":
        effort = os.environ.get("GPT_ELO_REASONING_EFFORT")
        cfg = GptHarnessConfig.from_env(reasoning_effort=effort)
        cfg.chain = True  # the improved arm always chains (that IS the fix)
        if cfg.reasoning_effort is None and effort:
            cfg.reasoning_effort = effort
    else:
        raise SystemExit(f"unknown harness variant {variant!r} (legacy|improved)")
    if attempts:
        cfg.attempts = attempts
    return cfg


def _rung_elo(key: str, calib: dict) -> int:
    if key.lstrip("-").isdigit():
        return int(key)
    if key not in WEAK_RUNGS:
        raise SystemExit(f"unknown rung {key!r}")
    if key not in calib:
        raise SystemExit(f"rung {key!r} is not calibrated (elo_calibration.json)")
    return int(round(calib[key]["elo"]))


def _opponent_mover(key: str, engine, think_time: float = 0.05):
    if key.lstrip("-").isdigit():
        return lambda board: elo_move(engine, board, int(key), think_time)
    return lambda board: weak_move(engine, board, key)


def play_gpt_game(
    model: str,
    cfg: GptHarnessConfig,
    completer,
    rung: str,
    gpt_is_white: bool,
    max_plies: int,
) -> LadderOutcome:
    """One full GPT-vs-rung game. Mirrors the engine ladder's semantics: the
    fallback (random legal after exhausted attempts) moves instead of
    forfeiting, and every fire is counted; a game at the ply cap is a draw."""
    board = chess.Board()
    history: list[str] = []
    model_plies = 0
    fires = 0
    with sf.open_engine() as engine:
        opp = _opponent_mover(rung, engine)
        while not board.is_game_over() and board.ply() < max_plies:
            if (board.turn == chess.WHITE) == gpt_is_white:
                res = _gpt_move(board, model, completer, history, cfg)
                if res.source == "fallback":
                    fires += 1
                board.push(res.move)
                model_plies += 1
            else:
                board.push(opp(board))
            history.append(board.peek().uci())
    outcome = board.outcome()
    gpt_color = chess.WHITE if gpt_is_white else chess.BLACK
    if outcome is None or outcome.winner is None:
        result = "draw"
    else:
        result = "win" if outcome.winner == gpt_color else "loss"
    return LadderOutcome(
        result=result, plies=board.ply(), model_plies=model_plies, fallback_fires=fires
    )


def adaptive_walk(
    ladder: list[str],
    start: str,
    play_rung,  # (rung_key) -> LevelReport
) -> list:
    """Walk the ladder from ``start``: >= 0.7 moves up a rung, <= 0.3 moves
    down, otherwise stop (bracketed). Ensures at least two rungs when the
    ladder allows, so the fit is constrained from both sides."""
    idx = ladder.index(start)
    reports = {}
    direction = 0
    while 0 <= idx < len(ladder) and ladder[idx] not in reports:
        rep = play_rung(ladder[idx])
        reports[ladder[idx]] = rep
        if rep.score >= _WALK_HI:
            step = 1
        elif rep.score <= _WALK_LO:
            step = -1
        else:
            break
        if direction and step != direction:
            break  # oscillation = bracketed between two rungs
        direction = step
        idx += step
    if len(reports) == 1:
        # One mid-score rung technically fits, but a neighbor pins the CI:
        # play the rung below (above if the score leaned high).
        only = next(iter(reports.values()))
        idx = ladder.index(start) + (1 if only.score > 0.5 else -1)
        if 0 <= idx < len(ladder):
            reports[ladder[idx]] = play_rung(ladder[idx])
    return list(reports.values())


def run_variant(model: str, variant: str, games: int) -> dict:
    """Rate ``model`` under one harness variant. Returns the result entry
    written to gpt_elo.json."""
    calib = load_calibration()
    ladder = [
        t.strip()
        for t in os.environ.get("GPT_ELO_LADDER", DEFAULT_LADDER).split(",")
        if t.strip()
    ]
    start = os.environ.get("GPT_ELO_START", "1320")
    if start not in ladder:
        raise SystemExit(f"GPT_ELO_START {start!r} not in ladder {ladder}")
    max_plies = int(os.environ.get("GPT_ELO_MAX_PLIES", "120"))
    workers = int(os.environ.get("GPT_ELO_WORKERS", "4"))
    cfg = harness_config(variant)
    usage = _Usage()
    completer = _metered_completer(usage)

    run_id = (
        os.environ.get("RUN_ID") or f"gpt_elo_{model.replace('/', '_')}"
    ) + f"_{variant}"
    rs = RunStatus(run_id, kind="bench", total_steps=max(1, games * len(ladder)))
    played = {"n": 0}
    lock = threading.Lock()

    def play_rung(key: str):
        elo = _rung_elo(key, calib)
        print(f"[{variant}] vs {key} (Elo {elo}): {games} games ...", flush=True)
        rs.update(phase=f"{variant} vs {key}", force=True)

        def one(i: int) -> LadderOutcome:
            out = play_gpt_game(model, cfg, completer, key, i % 2 == 0, max_plies)
            with lock:
                played["n"] += 1
                rs.update(
                    step=played["n"],
                    metrics={"variant": variant, "rung": key, **usage.as_metrics()},
                )
            return out

        with ThreadPoolExecutor(max_workers=workers) as pool:
            outcomes = list(pool.map(one, range(games)))
        rep = aggregate_level(elo, outcomes, opponent=None if key.isdigit() else key)
        print(
            f"[{variant}] vs {key}: score={rep.score:.3f} "
            f"(W{rep.wins}/D{rep.draws}/L{rep.losses}) "
            f"fallback fire rate {rep.fallback_fire_rate:.1%}/move",
            flush=True,
        )
        return rep

    try:
        reports = adaptive_walk(ladder, start, play_rung)
        fit: EloFit = fit_elo(
            [(r.opponent_elo, r.games, r.wins + 0.5 * r.draws) for r in reports]
        )
        levels = sorted((r.as_metrics() for r in reports), key=lambda l: l["opponent_elo"])
        entry = {
            "model": model,
            "harness": variant,
            "elo": fit.as_metrics(),
            "levels": levels,
            "games_per_rung": games,
            "max_plies": max_plies,
            "attempts_per_move": cfg.attempts,
            "reasoning_effort": cfg.reasoning_effort,
            "chained": cfg.chain,
            "usage": usage.as_metrics(),
            "created": datetime.now(timezone.utc).isoformat(),
        }
        rs.record_bench(played["n"], gpt_elo=entry, source="gpt_elo")
        print(
            f"[{variant}] Elo: {fit.display}   "
            f"cost: ~${usage.cost_usd():.2f} ({usage.calls} calls, "
            f"{usage.input_tokens} in / {usage.output_tokens} out tokens)",
            flush=True,
        )
        rs.finish(note=f"gpt elo ({variant}): {fit.display}")
        return entry
    except BaseException as e:
        rs.fail(str(e))
        raise


def _save_entry(model: str, entry: dict) -> None:
    import json

    doc = {"models": {}}
    try:
        with open(GPT_ELO_PATH) as fh:
            doc = json.load(fh)
    except Exception:
        pass
    doc.setdefault("models", {}).setdefault(model, {})[entry["harness"]] = entry
    write_json_atomic(GPT_ELO_PATH, doc)
    print(f"wrote {GPT_ELO_PATH}")


def write_verdict(model: str) -> None:
    """When both harness variants have been measured, write the short verdict
    doc quantifying the harness effect."""
    import json

    try:
        with open(GPT_ELO_PATH) as fh:
            harnesses = json.load(fh)["models"][model]
    except Exception:
        return
    old, new = harnesses.get("legacy"), harnesses.get("improved")
    if not old or not new:
        return

    def line(e: dict) -> str:
        total_games = sum(l.get("games", 0) for l in e["levels"])
        avg_fire = (
            sum(l.get("fallback_fire_rate", 0) * l.get("games", 0) for l in e["levels"])
            / total_games
            if total_games
            else 0
        )
        rungs = ", ".join(
            f"{l.get('opponent') or l['opponent_elo']}: {l['score']:.2f}" for l in e["levels"]
        )
        return (
            f"| {e['harness']} | **{e['elo'].get('display')}** | {rungs} | "
            f"{avg_fire:.1%} | ~${e['usage']['est_cost_usd']} |"
        )

    d_old, d_new = old["elo"].get("elo"), new["elo"].get("elo")
    delta = (
        f"{d_new - d_old:+.0f} Elo" if d_old is not None and d_new is not None else "n/a"
    )
    body = f"""# GPT arena harness verdict (task #321)

**Model:** `{model}` -- rated on the calibrated Stockfish ladder
(adaptive rung walk, {new['games_per_rung']} games/rung, ply cap {new['max_plies']}).

| harness | Elo (95% CI) | per-rung scores | avg fallback fire rate | est. cost |
|---|---|---|---|---|
{line(old)}
{line(new)}

**Harness effect: {delta}.**

The `legacy` harness is the arena's pre-#321 behavior: a fresh stateless call
per ply (reasoning discarded each move), no reasoning effort, and a fixed
{old['attempts_per_move']}-attempt budget where reasoning-token starvation
(empty visible reply) burned attempts until a RANDOM move was played on GPT's
behalf. The `improved` harness chains the model's reasoning across moves
(`previous_response_id`), sets reasoning effort `{new['reasoning_effort']}`
where supported, and retries starvation with a doubled token budget instead of
scoring it as an illegal move. The fallback fire rate column shows how often a
random move -- not GPT -- was actually playing.

Measured {new['created']}; results live in `artifacts/gpt_elo.json` and feed
the arena UI's GPT Elo labels.
"""
    verdict_tables.write(VERDICT_PATH, body)
    print(f"wrote {VERDICT_PATH}")


def main() -> None:
    model = os.environ.get("GPT_ELO_MODEL", "").strip() or _default_models()[0]
    spec = os.environ.get("GPT_ELO_HARNESS", "both").strip().lower()
    games = int(os.environ.get("GPT_ELO_GAMES", "12"))
    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY is not configured")
    variants = ["legacy", "improved"] if spec == "both" else [spec]
    print(f"GPT Elo: model={model} harness={variants} games/rung={games}")
    for variant in variants:
        entry = run_variant(model, variant, games)
        _save_entry(model, entry)
    write_verdict(model)


if __name__ == "__main__":
    main()
