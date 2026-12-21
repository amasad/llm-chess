"""
server -- a browser front door to the trained chess engine
----------------------------------------------------------

Everything about *playing* the engine lives in Python (the Tinker sampling
client, python-chess as referee, our trained checkpoint). A React page in the
`chess` artifact renders the board and talks to this service over ``/api/*``
(its Vite dev server proxies those calls here).

Design choices worth knowing:

* **The server is the rules authority.** The browser never decides whether a
  move is legal -- it sends "I want to move from e2 to e4" and we validate with
  python-chess. This mirrors ``play.py`` and keeps a single source of truth.
* **The server is stateless.** Each request carries the full move history (a
  list of UCI strings). We rebuild the board from scratch every time. That means
  no session storage, no cleanup, and refreshing the page can't desync a game.
* **The engine plays by majority vote.** We draw several samples and play the
  most common *legal* move. The trained model is only ~legal most of the time,
  so voting both raises legality and smooths out one-off blunders. If every
  sample is illegal we fall back to a random legal move so a game never stalls.
* **Many checkpoints, pinned default.** The engine reads the checkpoint registry
  (see ``checkpoints.py``) rather than a single pointer. It plays the pinned
  *default* unless a request names a specific checkpoint id, and it loads +
  caches one sampling client per checkpoint id on demand. Training runs append
  new checkpoints without disturbing what the live app plays.
* **Optionally, one checkpoint per game phase.** With ``ENGINE_PHASE_ROUTER=1``
  the unpinned path picks a phase specialist per position (``phase_router.py``,
  labelled by the same ``game_phase`` rule the training pools were built with)
  and falls back to the generalist. It is **off by default** -- it changes only
  *which weights* answer a position, never the policy or the guards -- and an
  explicitly requested checkpoint id always wins over it.
"""

from __future__ import annotations

import asyncio
import json as _json
import os
import queue as _stdlib_queue
import random
import sys
import threading
import time
from collections import Counter
from contextlib import asynccontextmanager
from typing import AsyncGenerator

import chess
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from chess_trainer import checkpoints, chess_core
from chess_trainer.config import CONFIG
from chess_trainer.provider_io import make_sampling_params, make_service_client, sample_moves, PROVIDER

# How many candidate moves to draw per engine turn, and at what temperature.
# The shipped terse policy is **always-score** (ARGMAX_EVERY_MOVE_VERDICT.md):
# echo-score every legal move's completion on EVERY ply and play the
# sequence-logprob argmax — the rescue mechanic applied unconditionally. The
# 50-game bench on the shipped default showed a real zero-training gain over
# greedy+rescue (match 0.41 vs 0.31, blunders 16.8%/5.8% vs 21.0%/7.0%), at
# ~21 concurrent echo calls per move. ENGINE_ALWAYS_SCORE=0 falls back to the
# previous policy: greedy (1 sample @ T=0, task #246) + constrained
# argmax-legal rescue when illegal. Scoring failures also degrade to that
# path per-move, so play never stalls. CoT engines keep the small vote (both
# scored policies only support the terse prompt format).
from chess_trainer.engine_policy import opening_variance_enabled
from chess_trainer.evaluate import ALWAYS_SCORE_POLICY_LABEL, always_score_enabled

ENGINE_ALWAYS_SCORE = always_score_enabled()
# Opening variance (task #326): the always-score policy is deterministic, so
# engine-vs-engine arena games replay themselves. For the first
# ENGINE_OPENING_PLIES plies the play/arena paths softmax-sample among legal
# moves scored within ENGINE_OPENING_MARGIN nats of the best, then revert to
# pure argmax — variance confined to the opening, mid/endgame strength
# untouched. Default ON. The knob is read via engine_policy (the shared
# shipped-policy factory, task #500), and the default wide bench / Elo ladder
# now measure this same policy -- a bench opts OUT explicitly instead of the
# served policy being the unmeasured one.
ENGINE_OPENING_VARIANCE = opening_variance_enabled()
ENGINE_SAMPLES = int(os.environ.get("ENGINE_SAMPLES", "1"))
# CoT completions are long (reasoning + move), so we draw fewer of them per turn
# to keep play responsive; a little randomness gives the vote options.
ENGINE_COT_SAMPLES = int(os.environ.get("ENGINE_COT_SAMPLES", "3"))
ENGINE_TEMPERATURE = float(os.environ.get("ENGINE_TEMPERATURE", "0.0"))
ENGINE_COT_TEMPERATURE = float(os.environ.get("ENGINE_COT_TEMPERATURE", "0.5"))
# Hard ceiling on one engine turn. The served Fireworks deployment scales to
# zero when idle, so the first move after a quiet period can take minutes to
# wake — but a request must NEVER hang indefinitely (a wake-up capacity
# failure can otherwise block it forever). Past this deadline the request
# fails with a distinct "engine waking" error the UI turns into a friendly
# "try again shortly" message.
ENGINE_MOVE_TIMEOUT = float(os.environ.get("ENGINE_MOVE_TIMEOUT", "180"))
# The opt-in "explain this move" panel queries the mixed-format checkpoint's
# CoT interface *separately* from move selection (which stays terse). How many
# explanation samples to draw, and which checkpoint answers. When the id env
# is empty we pick the newest registry entry whose stage is a mixed-format SFT
# ("mix_*") — only those checkpoints speak both interfaces.
EXPLAIN_SAMPLES = int(os.environ.get("EXPLAIN_SAMPLES", "3"))
# When none of the first-round traces commit to the played move, resample once
# at a higher temperature (more diverse reasoning paths) before giving up —
# a mismatched explanation argues for a move that wasn't played, which is
# worse than no explanation at all.
EXPLAIN_RETRY_SAMPLES = int(os.environ.get("EXPLAIN_RETRY_SAMPLES", str(EXPLAIN_SAMPLES)))
EXPLAIN_RETRY_TEMPERATURE = float(os.environ.get("EXPLAIN_RETRY_TEMPERATURE", "0.9"))
# Last resort after the hotter retry: prefill the completion with the trained
# trace opening already committed to the played move ("The best move looks
# like <san> (...)") so the model finishes by defending it. This is steering —
# the result is flagged ``steered`` so the UI captions it as "asked to defend
# this move" rather than the model's own choice. EXPLAIN_STEER_SAMPLES=0
# disables it.
EXPLAIN_STEER_SAMPLES = int(os.environ.get("EXPLAIN_STEER_SAMPLES", "2"))
EXPLAIN_CHECKPOINT_ID = os.environ.get("EXPLAIN_CHECKPOINT_ID", "")

# The benchmarked shipped policy (task #246): greedy (1 sample @ T=0) with the
# constrained argmax-legal rescue as the all-illegal fallback. This is what
# the wide_bench_h2h numbers on the registry default describe.
_BENCH_N_SAMPLES = 1
_BENCH_TEMPERATURE = 0.0


def shipped_policy_report() -> dict:
    """Describe the move policy this server actually plays, next to the knobs
    the benchmarks measured (the greedy+rescue head-to-head of task #246).
    ``drift`` is True when the live policy no longer matches the benchmarked
    one -- i.e. published numbers describe a different engine. Both policies
    here are benchmarked (the always-score 50-game bench of
    ARGMAX_EVERY_MOVE_VERDICT.md and the greedy+rescue h2h of task #246); the
    sampling knobs still gate drift because they drive the greedy sample the
    always-score policy degrades to on scoring failure. Opening variance
    (task #326) is reported but never gates drift: it only perturbs the first
    few plies among near-best moves and the 20-game argmax bench showed it
    within noise of the deterministic baseline. The finishing guards (tasks
    #373/#386) and the multi-checkpoint ensemble (task #440) are reported the
    same way -- they only re-rank moves the model already scored, and the
    shipped configuration is benched as a whole."""
    from chess_trainer.engine_policy import config_stamp, shipped_config
    from chess_trainer.ensemble import ensemble_report
    from chess_trainer.evaluate import finishing_guard_label

    # Task #500: the knob values come from the shared shipped-policy factory
    # -- the same dict the wide bench and the Elo ladder stamp into their
    # reports, so serving and measurement cannot silently diverge. The play
    # path uses the module constants captured at import, so overlay them:
    # the report must describe what THIS process actually plays even if the
    # environment changed after startup.
    from dataclasses import replace as _dc_replace

    cfg = _dc_replace(shipped_config(),
                      always_score=ENGINE_ALWAYS_SCORE,
                      opening_variance=ENGINE_OPENING_VARIANCE)
    return {
        "policy": (
            ALWAYS_SCORE_POLICY_LABEL
            if ENGINE_ALWAYS_SCORE
            else "greedy + constrained argmax-legal rescue"
        ),
        # always_score, opening_variance(+knobs), the finishing guards
        # (tasks #373/#386: one-ply safety net over the model's own scored
        # legal moves -- reported, never gates drift: it re-ranks, never
        # invents, moves), search and ensemble switches:
        **config_stamp(cfg),
        "finishing_guards": finishing_guard_label().strip(" +"),
        # Task #440: several different-lineage checkpoints score the same
        # legal set and their normalised scores are combined before the
        # guards run. Default off; reported so /health never hides which
        # weights actually chose the move.
        **ensemble_report(),
        "n_samples": ENGINE_SAMPLES,
        "cot_n_samples": ENGINE_COT_SAMPLES,
        "temperature": ENGINE_TEMPERATURE,
        "benchmark_n_samples": _BENCH_N_SAMPLES,
        "benchmark_temperature": _BENCH_TEMPERATURE,
        "drift": ENGINE_SAMPLES != _BENCH_N_SAMPLES
        or ENGINE_TEMPERATURE != _BENCH_TEMPERATURE,
    }

# Fireworks serving was retired (task #307): every dedicated deployment was
# deleted when the app moved to Tinker, so a fireworks:// sampler path has no
# live backend to answer it. Such checkpoints stay in the registry (their
# metrics + provenance matter) but must not be offered as opponents — a
# request against one would retry a deleted deployment until the "engine
# waking" timeout. FIREWORKS_SERVING=1 re-enables them if deployments ever
# come back.
FIREWORKS_SERVING = os.environ.get("FIREWORKS_SERVING", "0") == "1"

_WAKING_MESSAGE = (
    "The engine is waking up from idle — its GPU spins down when nobody is "
    "playing. This can take a minute or two. Please try again shortly."
)

_NOT_SERVED_MESSAGE = (
    "This checkpoint is not currently served — its Fireworks deployment was "
    "retired when serving moved to Tinker. Pick another opponent."
)


class CheckpointNotServedError(Exception):
    """Raised when a request names a checkpoint whose sampler path scheme has
    no live serving backend (fireworks:// with all deployments deleted)."""

    def __init__(self, checkpoint_id: str):
        self.checkpoint_id = checkpoint_id
        super().__init__(f"Checkpoint {checkpoint_id} is not currently served.")


def _entry_served(entry: dict) -> bool:
    """True when this registry entry's sampler path scheme has a live serving
    backend. Only fireworks:// paths are dead (deployments deleted, task
    #307); tinker:// and river:// remain servable."""
    if FIREWORKS_SERVING:
        return True
    from chess_trainer.provider_io import is_fireworks_path

    return not is_fireworks_path(entry.get("sampler_path"))


def _is_waking_error(exc: BaseException) -> bool:
    """True when ``exc`` means the Fireworks deployment is still waking."""
    try:
        from chess_trainer.fireworks_io import EngineWakingError

        return isinstance(exc, EngineWakingError)
    except Exception:  # pragma: no cover - import safety
        return False

# Loaded once at startup and reused for every request (see lifespan below).
# ENGINE holds shared, checkpoint-independent state:
#   "service"    -- the Tinker service client (created lazily on first use)
#   "params"     -- sampling params (temperature etc.)
#   "model"      -- the base model name (for /health)
#   (no "default_id" key: the pinned default is deliberately NOT cached --
#    a promotion must reach a running server, so every use re-resolves
#    through _current_default_id())
#   "clients"    -- cache: checkpoint id -> {"id","client","tokenizer"}
#   "error"      -- last load error, if any (surfaced via /health)
ENGINE: dict = {}

# The one ENGINE["error"] value _current_default_id() may clear: set at
# startup when the registry is empty, cleared once a first checkpoint lands.
_NO_CHECKPOINTS_ERROR = (
    "No checkpoints registered. Train the engine (chess-trainer) or "
    "restore a checkpoint in chess-trainer/artifacts/checkpoints.json."
)


def _load_engine() -> None:
    """Prepare shared engine state. Sampling clients themselves are loaded
    lazily, per checkpoint id, on the first request that needs each one."""
    ENGINE["clients"] = {}
    # dense=False explicitly: params are selected per checkpoint *stage*, so a
    # campaign-wide DENSE_COT=1 must not leak the dense budget into the terse
    # or CoT presets.
    ENGINE["params"] = make_sampling_params(
        CONFIG, temperature=ENGINE_TEMPERATURE, cot=False, dense=False
    )
    # CoT checkpoints need the reasoning-sized token budget + <move> stop
    # sequence -- and they still vote, so they keep a non-zero temperature.
    ENGINE["cot_params"] = make_sampling_params(
        CONFIG, temperature=ENGINE_COT_TEMPERATURE, cot=True, dense=False
    )
    # Dense enumerate-and-score checkpoints emit the whole scored move list, so
    # they get the dense token budget (same </move> stop as CoT).
    ENGINE["dense_params"] = make_sampling_params(
        CONFIG, temperature=ENGINE_COT_TEMPERATURE, cot=False, dense=True
    )
    ENGINE["model"] = CONFIG.model_name
    default_id = _current_default_id()
    # Per-process move accounting: how often the vote produced a model move vs.
    # the random-legal fallback. Surfaced via /engine/health so a silently
    # degraded engine (all-fallback play) is visible, not just felt.
    ENGINE["policy_stats"] = {"model_moves": 0, "fallback_moves": 0}
    # --- shipped-policy assertion -----------------------------------------
    # The benchmarks publish numbers for greedy + constrained argmax-legal
    # rescue (1 sample @ T=0, task #246 head-to-head). If the live server's
    # knobs drift from those, players face a policy no published number
    # describes. Assert loudly at startup and record the check.
    report = shipped_policy_report()
    ENGINE["policy"] = report
    if report["drift"]:
        msg = (
            "SHIPPED-POLICY DRIFT: server plays "
            f"{report['n_samples']} sample(s) @ t={report['temperature']} but "
            f"benchmarks measured greedy+rescue "
            f"({report['benchmark_n_samples']} sample @ "
            f"t={report['benchmark_temperature']}). Published strength numbers "
            "do not describe this engine."
        )
        ENGINE["policy_drift"] = msg
        print(f"[webapp] {msg}", file=sys.stderr, flush=True)
    try:  # record the startup policy check for later drift auditing
        from chess_trainer import run_status as _run_status

        _run_status.append_bench(
            "webapp_policy",
            {
                "event": "startup_policy_check",
                "default_checkpoint": default_id,
                **report,
            },
        )
    except Exception as exc:  # pragma: no cover - recording must never block play
        print(f"[webapp] policy check recording failed: {exc}", file=sys.stderr)
    if not default_id:
        # No checkpoint registered. The server still starts so the UI loads, but
        # moves will use a random legal fallback until weights exist. Explain it
        # (cleared by _current_default_id() once a checkpoint lands).
        ENGINE["error"] = _NO_CHECKPOINTS_ERROR


def _current_default_id() -> str | None:
    """The registry's pinned default id, re-resolved on every use.

    Promotion (``checkpoints.set_default``) only rewrites checkpoints.json; a
    default id cached at startup made the engine serve the OLD checkpoint
    until a manual restart while the explain route -- which resolves per call
    -- flipped live, so half the server disagreed with the other half. Engine
    move resolution, game-record attribution, /engine/health and
    /engine/checkpoints all resolve through this one helper so they agree on
    which checkpoint is live at all times. ``get_default_id()`` re-reads the
    small lock-protected pointer file -- the same per-request cost
    /engine/checkpoints has always paid; move latency is seconds, this is
    microseconds.

    Also clears the startup "no checkpoints registered" error once a default
    exists, so /engine/health stops reporting a stale startup condition the
    moment there is something to play.
    """
    default_id = checkpoints.get_default_id()
    if default_id and ENGINE.get("error") == _NO_CHECKPOINTS_ERROR:
        ENGINE["error"] = None
    return default_id


def _get_engine_client(checkpoint_id: str | None) -> dict | None:
    """Return a cached ``{"id","client","tokenizer"}`` for the requested
    checkpoint id, loading it on demand. Falls back to the pinned default when
    the id is missing or unknown. Returns ``None`` when nothing is playable
    (the caller then uses a random legal move)."""
    from chess_trainer.webapp import action_value

    if checkpoint_id == action_value.MODEL_ID:
        return action_value.loaded_client()
    default_id = _current_default_id()
    cid = checkpoint_id or default_id
    if not cid:
        return None

    entry = checkpoints.get_checkpoint(cid)
    if entry is None:
        # Caller asked for a checkpoint we don't know -- fall back to the default.
        if default_id and default_id != cid:
            cid = default_id
            entry = checkpoints.get_checkpoint(cid)
        if entry is None:
            return None

    if not _entry_served(entry):
        # A fireworks:// checkpoint has no live deployment to answer it.
        # Fail fast for an explicit request (the caller gets a clear
        # "not currently served" error instead of the waking timeout); for
        # the pinned default, record the problem and degrade to fallback play.
        if checkpoint_id and cid == checkpoint_id:
            raise CheckpointNotServedError(cid)
        ENGINE["error"] = (
            f"Default checkpoint {cid} is not currently served "
            "(fireworks:// path with no live deployment)."
        )
        return None

    cache = ENGINE.setdefault("clients", {})
    if cid in cache:
        return cache[cid]

    path = entry.get("sampler_path")
    if not path:
        return None
    try:
        from chess_trainer.provider_io import is_fireworks_path

        # Route by the checkpoint's own path scheme, NOT the global provider:
        # a tinker:// checkpoint must be served by Tinker even when the engine
        # runs with CHESS_PROVIDER=fireworks. (Routing tinker:// paths through
        # Fireworks silently falls back to the base model, which 404s when no
        # dedicated deployment is up -- the UI then hangs on "thinking".)
        if path.startswith("river://"):
            # River checkpoints are served by River regardless of the global
            # provider: Fireworks would silently fall back to its base model,
            # and Tinker cannot load river:// weights at all.
            import os as _os

            from chess_trainer.river_io import RiverSamplingClient

            # Taught <think> blocks cut by the </move> stop must keep their
            # content (same convention as the River eval harnesses).
            _os.environ.setdefault("RIVER_KEEP_UNCLOSED_THINK", "1")
            # Some checkpoints live on a base model that differs from the
            # River cluster default (e.g. r1z_rl was trained on GLM-5.2, not
            # Qwen3-35B).  The registry stores the base_model explicitly so we
            # can load the right tokenizer and send text vs token-id prompts.
            rv_base = entry.get("base_model") or None
            rv_client = RiverSamplingClient(base_model=rv_base, checkpoint=path)
            cache[cid] = {
                "id": cid,
                "client": rv_client,
                "tokenizer": rv_client.get_tokenizer(),
                "stage": entry.get("stage") or "",
                "provider": "river",
            }
        elif is_fireworks_path(path) or (
            PROVIDER == "fireworks" and not path.startswith("tinker://")
        ):
            # Pin the model to this checkpoint at load time (never via a global
            # env var -- loading checkpoint B must not redirect checkpoint A).
            from chess_trainer.fireworks_io import (
                FireworksSamplingClient,
                resolve_model_for_path,
            )
            fw_client = FireworksSamplingClient(model=resolve_model_for_path(path))
            cache[cid] = {
                "id": cid,
                "client": fw_client,
                "tokenizer": fw_client.get_tokenizer(),
                "stage": entry.get("stage") or "",
            }
        else:
            # Under CHESS_PROVIDER=fireworks, provider_io.make_service_client()
            # returns None; tinker:// checkpoints still need a real Tinker
            # service client, so build one directly.
            service = ENGINE.get("service")
            if service is None:
                if path.startswith("tinker://"):
                    from chess_trainer.tinker_io import (
                        make_service_client as make_tinker_service_client,
                    )
                    service = make_tinker_service_client()
                else:
                    service = make_service_client()
            ENGINE["service"] = service
            sampling_client = service.create_sampling_client(model_path=path)
            cache[cid] = {
                "id": cid,
                "client": sampling_client,
                "tokenizer": sampling_client.get_tokenizer(),
                # Remember the stage so play knows whether to run in reasoning mode.
                "stage": entry.get("stage") or "",
                # Tag the serving provider so _engine_move can pick the matching
                # sample_moves + sampling-params implementation even when the
                # global CHESS_PROVIDER differs (mixed registry).
                "provider": "tinker" if path.startswith("tinker://") else PROVIDER,
            }
    except Exception as exc:  # keep the game playable; report via /health
        ENGINE["error"] = f"Failed to load checkpoint {cid}: {exc}"
        return None
    # Which prompt format this checkpoint was trained on (task #437). Decided
    # per checkpoint from the registry -- never a process-wide flag, because
    # one server can serve a perception checkpoint and a plain one at once.
    cache[cid]["perception"] = checkpoints.is_perception(entry)
    return cache[cid]


def _warm_up_default_engine() -> None:
    """Eagerly build the pinned default checkpoint's sampling client (and issue
    one tiny warm-up sample) so the first /engine/move after a restart is as
    fast as every later one. Runs in a background thread from lifespan: it
    must never block startup or /health readiness, and any failure is logged
    (the lazy per-request path remains the safety net)."""
    try:
        start = time.time()
        loaded = _get_engine_client(None)
        if loaded is None:
            reason = ENGINE.get("error") or "no default checkpoint"
            print(
                f"[webapp] warm-up skipped: {reason}",
                file=sys.stderr,
                flush=True,
            )
            return
        client_s = time.time() - start
        # One tiny sample against the starting position exercises the full
        # sampling path (connection, tokenizer, provider session) without
        # touching policy_stats or the game endpoints.
        sample_note = ""
        if ENGINE_WARMUP_SAMPLE:
            board = chess.Board()
            dense = _is_dense_stage(loaded.get("stage"))
            cot = dense or _is_cot_stage(loaded.get("stage"))
            # Exercise the same code path a real move takes: for the shipped
            # always-score terse policy that's the concurrent echo-scoring of
            # every legal move, not a single greedy sample.
            perc = bool(loaded.get("perception"))
            if not cot and ENGINE_ALWAYS_SCORE and loaded.get("provider") != "river":
                from chess_trainer.evaluate import constrained_terse_argmax

                constrained_terse_argmax(
                    loaded["client"], board, tokenizer=loaded.get("tokenizer"),
                    perception=perc,
                )
            else:
                prompt = (
                    chess_core.render_dense_prompt(board)
                    if dense
                    else chess_core.render_prompt(board, cot=cot, perception=perc)
                )
                _draw_samples(loaded, prompt, 1, cot=cot, dense=dense)
            sample_note = f", warm-up sample in {time.time() - start - client_s:.1f}s"
        print(
            f"[webapp] warm-up done for default checkpoint {loaded['id']} "
            f"(client in {client_s:.1f}s{sample_note})",
            file=sys.stderr,
            flush=True,
        )
    except Exception as exc:  # never let warm-up break the server
        print(f"[webapp] warm-up failed (non-fatal): {exc}", file=sys.stderr, flush=True)


# The warm-up sample is on by default; ENGINE_WARMUP=0 disables the whole
# warm-up thread and ENGINE_WARMUP_SAMPLE=0 keeps client creation but skips
# the sample (useful when sampling is metered).
ENGINE_WARMUP = os.environ.get("ENGINE_WARMUP", "1") == "1"
ENGINE_WARMUP_SAMPLE = os.environ.get("ENGINE_WARMUP_SAMPLE", "1") == "1"


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        _load_engine()
    except Exception as exc:  # pragma: no cover - startup diagnostics
        ENGINE["error"] = f"Failed to load engine: {exc}"
    if ENGINE_WARMUP:
        threading.Thread(
            target=_warm_up_default_engine, name="engine-warmup", daemon=True
        ).start()
    yield


# No CORS middleware: the browser never talks to this service directly. All
# requests arrive server-side through the chess artifact's Vite proxy
# (/engine/* -> here), so they are same-origin and CORS never applies. Leaving
# the port un-CORSed avoids inviting cross-origin abuse of an inference endpoint.
app = FastAPI(title="Chess Engine", lifespan=lifespan)

# Arena mode: our engine vs. a general chat LLM, stepped one ply at a time by
# the browser. Wired here (not in arena.py) so the arena reuses this module's
# majority-vote _engine_move without a circular import.
from chess_trainer.webapp import arena as _arena  # noqa: E402  (import after app setup by design)

app.include_router(_arena.create_router(lambda board, cid: _engine_move(board, cid)))


# --------------------------------------------------------------------------- #
# Request/response models
# --------------------------------------------------------------------------- #
class NewGame(BaseModel):
    humanColor: str = "white"
    # Optional: which registered checkpoint to face. Defaults to the pinned one.
    checkpointId: str | None = None


class MoveRequest(BaseModel):
    history: list[str] = []
    humanColor: str = "white"
    # "from" is a Python keyword, so accept it under the alias.
    from_square: str = Field(alias="from")
    to: str
    promotion: str | None = None
    # Optional: which registered checkpoint to face. Defaults to the pinned one.
    checkpointId: str | None = None
    # Optional anonymous session id (browser-generated random token). Only
    # used to tag the finished-game record so games from one visitor can be
    # grouped; never any account/identity information.
    sessionId: str | None = None

    model_config = {"populate_by_name": True}


class ExplainRequest(BaseModel):
    # Full UCI history *including* the move to explain (its last element).
    history: list[str]
    # Optional: which registered checkpoint should explain. Only dual-format
    # (modes terse+cot) checkpoints are accepted; omitted means the server's
    # auto-pick (EXPLAIN_CHECKPOINT_ID override, else newest mixf/mix entry).
    checkpointId: str | None = None


# --------------------------------------------------------------------------- #
# Finished-game recording (task #391)
# --------------------------------------------------------------------------- #
# Every finished webapp game is appended to the run-status bench log
# ``artifacts/runs/webapp_games.bench.jsonl`` (one ``game_finished`` row per
# game — the same append-only pattern the Lichess bot uses for its real
# games). The on-policy harvester can ingest these exactly like the Lichess
# rows: replay ``moves`` and keep positions where the engine (``our_color``)
# was to move. Each row carries fallback provenance (task #501): which engine
# plies were served by the random-legal fallback instead of a model decision,
# so a harvest can drop contaminated plies (or games) from the record alone.
# No PII: the only identifier is an optional anonymous,
# browser-generated ``session_id``. ENGINE_RECORD_GAMES=0 disables recording.
#
# Each row is also mirrored to object storage by :mod:`chess_trainer.game_records`
# so games played on the *deployed* app survive (that VM's disk is invisible to
# the workspace and wiped on redeploy); see docs/ops/webapp_game_records.md.
WEBAPP_GAMES_RUN_ID = "webapp_games"
ENGINE_RECORD_GAMES = os.environ.get("ENGINE_RECORD_GAMES", "1") == "1"

# The server is stateless, so a finished game is detected at render time; a
# small in-process dedup set guards against the same final position being
# rendered (and thus recorded) twice.
_RECORDED_GAMES: set[tuple[str, ...]] = set()


def _clean_session_id(session_id: str | None) -> str | None:
    """Keep only a short, token-shaped session id (defense against anything
    identifying being smuggled into the record)."""
    if not session_id:
        return None
    sid = "".join(c for c in session_id if c.isalnum() or c in "-_")[:64]
    return sid or None


# Fallback provenance for in-flight games (task #501). The response's
# ``engineFallback`` flag tells the *player* a move was a random-legal
# fallback, but the server is stateless across requests, so per-game history
# has to be accumulated somewhere before the finished-game recorder can
# persist it. The chain is keyed by the exact UCI move prefix after each
# engine move: the next engine move finds its predecessor at ``moves[:-2]``
# (exactly one human move in between -- webapp games strictly alternate), and
# the recorder finds the final entry at the full move list (game ended on the
# engine's move) or ``moves[:-1]`` (ended on the human's).
#
# Values are ``(fallback_plies, complete)``. ``complete`` goes False when a
# predecessor entry is missing (server restart mid-game, pruned entry, or a
# client-composed history this process never served): earlier plies are then
# unknowable, and the finished row must say "unknown" -- by omitting the
# fallback fields entirely -- rather than masquerade as fallback-free.
_FALLBACK_CHAINS: dict[tuple[str, ...], tuple[tuple[int, ...], bool]] = {}
_FALLBACK_CHAINS_LOCK = threading.Lock()
_FALLBACK_CHAINS_CAP = 4096  # ~one entry per engine move; FIFO-pruned


def _note_engine_move(board: chess.Board, fallback: bool) -> None:
    """Extend the game's fallback chain with the engine move just pushed.

    ``board`` already contains the engine's reply as its last move; ``fallback``
    is the same signal the response serializes as ``engineFallback`` (True when
    the move was not a model decision). Never raises: provenance bookkeeping
    must not break a live game."""
    try:
        moves = tuple(m.uci() for m in board.move_stack)
        if not moves:
            return
        ply = len(moves) - 1  # 0-based index of the engine's move
        with _FALLBACK_CHAINS_LOCK:
            if ply < 2:
                # First engine move of the game: nothing came before it.
                prior: tuple[tuple[int, ...], bool] | None = ((), True)
            else:
                prior = _FALLBACK_CHAINS.get(moves[:-2])
            if prior is None:
                prior = ((), False)  # earlier engine plies unknowable
            plies, complete = prior
            if fallback:
                plies = plies + (ply,)
            _FALLBACK_CHAINS[moves] = (plies, complete)
            while len(_FALLBACK_CHAINS) > _FALLBACK_CHAINS_CAP:
                _FALLBACK_CHAINS.pop(next(iter(_FALLBACK_CHAINS)))
    except Exception as exc:  # pragma: no cover - defensive
        print(f"[webapp] fallback chain update failed: {exc}", file=sys.stderr, flush=True)


def _fallback_provenance(
    moves: tuple[str, ...],
) -> tuple[tuple[int, ...], bool] | None:
    """Chain entry for a finished game, or ``None`` when nothing was tracked.

    The last chain entry sits at ``moves`` when the game ended on the engine's
    move, or at ``moves[:-1]`` when the human's move ended it."""
    with _FALLBACK_CHAINS_LOCK:
        entry = _FALLBACK_CHAINS.get(moves)
        if entry is None and moves:
            entry = _FALLBACK_CHAINS.get(moves[:-1])
    return entry


def _maybe_record_finished_game(
    board: chess.Board,
    human_color: str,
    checkpoint_id: str | None,
    session_id: str | None,
) -> None:
    """Append one ``game_finished`` row when ``board`` is a finished game.

    Never raises and never affects gameplay: any failure is logged and
    swallowed. ``checkpoint_id`` falls back to the pinned default (the
    checkpoint a request without an explicit id actually played)."""
    if not ENGINE_RECORD_GAMES:
        return
    try:
        outcome = chess_core.settled_outcome(board)
        if outcome is None or not board.move_stack:
            return
        moves = tuple(m.uci() for m in board.move_stack)
        if moves in _RECORDED_GAMES:
            return
        if len(_RECORDED_GAMES) > 4096:  # unbounded-growth guard
            _RECORDED_GAMES.clear()
        _RECORDED_GAMES.add(moves)

        engine_color = "black" if human_color == "white" else "white"
        if outcome.winner is None:
            result, engine_outcome = "draw", "draw"
        else:
            result = "white" if outcome.winner == chess.WHITE else "black"
            engine_outcome = "win" if result == engine_color else "loss"
        from chess_trainer import game_records

        row = {
            "event": "game_finished",
            "source": "webapp",
            "moves": list(moves),
            "plies": len(moves),
            "result": result,
            "termination": outcome.termination.name.lower(),
            # Mirror the Lichess bot's row shape: the engine is "us".
            "our_color": engine_color,
            "outcome": engine_outcome,
            "checkpoint": checkpoint_id or _current_default_id(),
            "session_id": _clean_session_id(session_id),
        }
        # Fallback provenance (task #501): which engine plies were random-legal
        # fallbacks rather than model decisions -- written even when zero fired,
        # so downstream (the on-policy harvest, strength attribution) can trust
        # the row alone. Only written when the chain is complete: a row missing
        # these keys means "provenance unknown" (old rows, or a game whose
        # tracking was interrupted by a server restart), never "fallback-free".
        prov = _fallback_provenance(moves)
        if prov is not None and prov[1]:
            fb_plies = sorted(prov[0])
            row["fallback_fired"] = bool(fb_plies)
            row["fallback_count"] = len(fb_plies)
            # 0-based indices into ``moves``.
            row["fallback_plies"] = list(fb_plies)

        # record() = local append + best-effort object-storage mirror. The
        # mirror is what makes games played on the *deployed* app usable: that
        # VM's filesystem is invisible to the workspace and wiped on redeploy.
        game_records.record(WEBAPP_GAMES_RUN_ID, row)
    except Exception as exc:  # recording must never break play
        print(f"[webapp] game recording failed: {exc}", file=sys.stderr, flush=True)


# --------------------------------------------------------------------------- #
# Chess helpers
# --------------------------------------------------------------------------- #
def _legal_targets(board: chess.Board) -> dict[str, list[str]]:
    """Map each origin square to the squares the side-to-move may move it to."""
    targets: dict[str, set[str]] = {}
    for m in board.legal_moves:
        targets.setdefault(chess.square_name(m.from_square), set()).add(
            chess.square_name(m.to_square)
        )
    return {k: sorted(v) for k, v in targets.items()}


def _render(
    board: chess.Board,
    human_color: str,
    *,
    human_move: str | None = None,
    engine_move: str | None = None,
    thinking_ms: int | None = None,
    engine_checkpoint: str | None = None,
    engine_reasoning: str | None = None,
    engine_reasoning_truncated: bool = False,
    engine_fallback: bool = False,
    # Recording-only context (task #391): never serialized into the response.
    # ``record_checkpoint`` covers final states with no engine move (the
    # human's move ended the game, so ``engine_checkpoint`` is None);
    # ``record_session`` is the request's anonymous session id.
    record_checkpoint: str | None = None,
    record_session: str | None = None,
) -> dict:
    """Serialize everything the browser needs to draw the board and react."""
    if engine_move is not None:
        # The engine's reply was just pushed onto ``board``. Extend the game's
        # fallback-provenance chain *before* the finished-game recorder below
        # may need to read it (the reply itself can end the game).
        _note_engine_move(board, engine_fallback)

    turn = "white" if board.turn == chess.WHITE else "black"

    status = "playing"
    result: str | None = None
    outcome = chess_core.settled_outcome(board)
    if outcome is not None:
        if outcome.winner is None:
            status = "draw"
            result = "Draw"
        else:
            winner = "white" if outcome.winner == chess.WHITE else "black"
            status = "checkmate" if board.is_checkmate() else "over"
            result = "You win" if winner == human_color else "Engine wins"
    if outcome is not None:
        # Every finished game passes through here exactly once (the endpoints
        # reject moves on already-over games), so this is the single choke
        # point for the append-only game record.
        _maybe_record_finished_game(
            board, human_color, engine_checkpoint or record_checkpoint, record_session
        )

    last = None
    if board.move_stack:
        lm = board.peek()
        last = {
            "from": chess.square_name(lm.from_square),
            "to": chess.square_name(lm.to_square),
        }

    check_square = None
    if board.is_check():
        king = board.king(board.turn)
        if king is not None:
            check_square = chess.square_name(king)

    return {
        "fen": board.fen(),
        "history": [m.uci() for m in board.move_stack],
        "turn": turn,
        "humanColor": human_color,
        "legalTargets": _legal_targets(board) if status == "playing" and turn == human_color else {},
        "lastMove": last,
        "check": board.is_check(),
        "checkSquare": check_square,
        "status": status,
        "result": result,
        "humanMove": human_move,
        "engineMove": engine_move,
        "thinkingMs": thinking_ms,
        "engineCheckpoint": engine_checkpoint,
        "engineReasoning": engine_reasoning,
        "engineReasoningTruncated": engine_reasoning_truncated,
        # True when the engine's move was a random-legal fallback (no legal
        # sample in the vote), not a model decision. Surfaced so a degraded
        # engine is visible to the player instead of silently weaker.
        "engineFallback": engine_fallback,
    }


def _extract_reasoning(text: str) -> str | None:
    """Pull the natural-language reasoning that precedes the ``<move>`` tag from a
    CoT completion, for display in the UI. Returns None if there is nothing worth
    showing (e.g. a bare move)."""
    head = text.split("<move>", 1)[0].strip()
    # Drop a stray leading move token some completions emit before reasoning.
    if not head or len(head) < 8:
        return None
    return head


def _sample_truncated(text: str) -> bool:
    """Did this CoT sample hit the token budget before committing a move?

    Sampling stops at the ``</move>`` stop sequence, so a *finished* sample
    always contains ``<move>`` followed by the chosen move (the closing tag
    itself is consumed by the stop). If the tag never appears — or appears
    with nothing after it — generation ran out at ``max_tokens`` mid-reasoning
    and the trace ends mid-word."""
    if not text:
        return False
    parts = text.split("<move>", 1)
    return len(parts) == 1 or not parts[1].strip()


# A CoT checkpoint reasons before it moves, so it needs the CoT prompt, the
# bigger token budget + <move> stop sequence, and the CoT parser. We detect it
# from the checkpoint's registry stage (cot_sft / cotf_sft / cot_rl / cotf_rl /
# r1z_rl). R1-Zero checkpoints use the same <think>…<move>…</move> format.
def _is_cot_stage(stage: str | None) -> bool:
    if not stage:
        return False
    s = stage.lower()
    return "cot" in s or "r1z" in s


# A value-distillation checkpoint is not a move generator: it only scores
# "if I play this, what are my winning chances?" prompts. It must be played
# through the harness (enumerate legal moves, score each, play the argmax) --
# raw move sampling from it is a silent format mismatch.
def _is_value_stage(stage: str | None) -> bool:
    return bool(stage) and "value" in stage.lower()


# A dense enumerate-and-score checkpoint reasons out loud too (it lists every
# legal move with a score bucket before committing inside <move></move>), but
# it needs the *dense* prompt and token budget rather than the CoT ones. The
# shared </move> stop sequence and tag parser still apply.
def _is_dense_stage(stage: str | None) -> bool:
    return bool(stage) and "dense" in stage.lower()


def _value_harness_move(
    board: chess.Board, loaded: dict
) -> tuple[chess.Move, bool, str | None, str | None, bool]:
    """Harness-assisted value-argmax move (same policy class as the value
    benchmark): the rules engine enumerates candidates, the model scores each
    via first-token logprobs over the bucket letters, the harness plays the
    argmax. Never forfeits by construction; ``from_model`` is False when no
    candidate scored (the harness picked the fallback)."""
    from chess_trainer.provider_io import batch_score_value_prompts

    moves = list(board.legal_moves)
    prompts = [chess_core.render_value_prompt(board, m) for m in moves]
    try:
        scores = batch_score_value_prompts(
            loaded["client"], prompts, system_prompt=chess_core.VALUE_SYSTEM_PROMPT
        )
    except Exception as exc:  # degrade, never 500 the move request
        print(f"[webapp] value scoring failed, playing fallback: {exc}", file=sys.stderr)
        _count_policy_move(from_model=False, reason=f"value scoring failed: {exc}")
        return random.choice(moves), False, loaded["id"], None, False
    best_i, best_score, any_scored = 0, float("-inf"), False
    for i, s in enumerate(scores):
        if s is None:
            continue
        any_scored = True
        if s > best_score:
            best_i, best_score = i, s
    _count_policy_move(
        from_model=any_scored,
        reason=None if any_scored else "value harness: no candidate scored",
    )
    return moves[best_i], any_scored, loaded["id"], None, False

# Process-level phase-router state: resolved lazily on the first unpinned move
# so a bad spec can never keep the server from booting. ``resolved`` guards the
# one-time env/registry scan; ``spec`` stays ``None`` whenever routing is off.
_PHASE_ROUTER: dict = {"resolved": False, "spec": None}

def _phase_router_spec():
    """The phase-router spec this process serves with, or ``None``.

    Off unless ``ENGINE_PHASE_ROUTER=1``; the phase-specialist experiment
    measures routing, it does not ship it. Resolved once per process (the spec comes from env ids or a
    registry scan, and re-reading it per move would put a file read on the
    move path) and announced loudly, because "which weights answered this
    position" must never be a silent property of the server."""
    if not _PHASE_ROUTER["resolved"]:
        _PHASE_ROUTER["resolved"] = True
        try:
            from chess_trainer import phase_router

            spec = phase_router.serving_spec()
        except Exception as exc:  # a bad spec must not take the server down
            print(f"[webapp] phase router disabled: {exc}", file=sys.stderr, flush=True)
            spec = None
        _PHASE_ROUTER["spec"] = spec
        if spec is not None:
            print("[webapp] phase router ON: "
                  + ", ".join(f"{p}->{t}" for p, t in sorted(spec.targets().items()))
                  + f" (fallback {spec.fallback})", flush=True)
    return _PHASE_ROUTER["spec"]
def _route_checkpoint(
    board: chess.Board, requested: str | None
) -> tuple[str | None, str | None]:
    """``(checkpoint_id, phase)`` to play this position with.

    An explicit request always wins -- the arena, the compare view and the
    "play this checkpoint" UI all pin an id on purpose, and routing under them
    would silently answer a different question than the caller asked. Only the
    unpinned default path (normal play, the Lichess bridge) routes."""
    if requested:
        return requested, None
    spec = _phase_router_spec()
    if spec is None:
        return None, None
    from chess_trainer import phase_router

    phase, target = phase_router.route(board, spec)
    return target, phase

def _engine_move(
    board: chess.Board, checkpoint_id: str | None = None
) -> tuple[chess.Move, bool, str | None, str | None, bool]:
    """Pick the engine's move for the current position.

    Returns ``(move, from_model, checkpoint_id, reasoning, reasoning_truncated)``
    where ``from_model`` is False when we had to fall back to a random legal move
    (no checkpoint, or every sample was illegal), ``checkpoint_id`` is the id
    actually played (``None`` for the random fallback), ``reasoning`` is the
    chain-of-thought text for a CoT checkpoint (``None`` for terse engines), and
    ``reasoning_truncated`` is True when that reasoning hit the token budget
    before committing a move (no ``</move>`` — the trace ends mid-word).
    """
    from chess_trainer.webapp import action_value

    if checkpoint_id == action_value.MODEL_ID:
        move = action_value.CLIENT.move(board)
        _count_policy_move(from_model=True)
        return move, True, action_value.MODEL_ID, None, False

    # Task #441 (flag-gated, off by default): pick the phase specialist for
    # this position. Only the checkpoint changes -- the policy, the finishing
    # guards, the draw guard and every degrade path below are untouched.
    checkpoint_id, _routed_phase = _route_checkpoint(board, checkpoint_id)
    loaded = _get_engine_client(checkpoint_id)
    if loaded is None:
        # No model available: keep the game playable with a random legal move.
        _count_policy_move(from_model=False, reason="no checkpoint loaded")
        return random.choice(list(board.legal_moves)), False, None, None, False

    if _is_value_stage(loaded.get("stage")):
        return _value_harness_move(board, loaded)

    dense = _is_dense_stage(loaded.get("stage"))
    # Dense checkpoints share the CoT display/parse path (reason first, commit
    # inside <move></move>) but use the dense prompt and token budget.
    cot = dense or _is_cot_stage(loaded.get("stage"))
    # Task #437: a perception checkpoint was trained on prompts carrying the
    # board diagram / attack-map block, so serving must render the same thing.
    perc = bool(loaded.get("perception"))
    prompt = (
        chess_core.render_dense_prompt(board)
        if dense
        else chess_core.render_prompt(board, cot=cot, perception=perc)
    )
    # The shipped terse policy (ARGMAX_EVERY_MOVE_VERDICT.md): echo-score every
    # legal move concurrently and play the sequence-logprob argmax on EVERY
    # ply — never forfeits, deterministic, and strictly stronger than
    # greedy+rescue on the shipped default. River lacks teacher-forced
    # scoring, so its checkpoints keep the greedy+rescue path; any scoring
    # failure degrades to the same path per-move rather than stalling play.
    if not cot and ENGINE_ALWAYS_SCORE and loaded.get("provider") != "river":
        try:
            from chess_trainer.evaluate import constrained_terse_argmax

            move = constrained_terse_argmax(
                loaded["client"], board, tokenizer=loaded.get("tokenizer"),
                # Task #326: sample among near-best moves in the opening so
                # games (especially engine-vs-engine arena games) diverge;
                # pure argmax after the cutoff ply.
                opening_variance=ENGINE_OPENING_VARIANCE,
                perception=perc,
            )
            _count_policy_move(from_model=True)
            return move, True, loaded["id"], None, False
        except Exception as exc:
            print(
                f"[webapp] always-score policy failed ({exc}); "
                "degrading to greedy+rescue for this move",
                file=sys.stderr,
                flush=True,
            )

    # CoT samples are long; drawing fewer keeps the turn responsive while still
    # letting a majority vote clean up the occasional illegal move.
    n_samples = ENGINE_COT_SAMPLES if cot else ENGINE_SAMPLES
    samples = _draw_samples(loaded, prompt, n_samples, cot=cot, dense=dense)

    votes: Counter[str] = Counter()
    reasoning_by_uci: dict[str, str] = {}
    for s in samples:
        parsed = chess_core.parse_move(s.text, board, cot=cot)
        if parsed.legal and parsed.move is not None:
            uci = parsed.move.uci()
            votes[uci] += 1
            if cot and uci not in reasoning_by_uci:
                # River samples strip <think> before setting .text; the raw
                # trace is preserved in .reasoning so the UI can display it.
                r = getattr(s, "reasoning", None) or _extract_reasoning(s.text)
                if r:
                    reasoning_by_uci[uci] = r

    if votes:
        best_uci = votes.most_common(1)[0][0]
        _count_policy_move(from_model=True)
        # The winning sample parsed a legal move, so its trace finished cleanly.
        return chess.Move.from_uci(best_uci), True, loaded["id"], reasoning_by_uci.get(best_uci), False

    # No legal sample: rescue fallback. For a terse engine we score every legal
    # move by the model's own logprobs and play the argmax (the constrained
    # greedy rescue of GREEDY_GAP_VERDICT.md) — deterministic, model-derived,
    # strictly stronger than the old random-legal move. The fire is still
    # counted and surfaced exactly like before. CoT/dense engines (and scoring
    # failures) keep the random-legal fallback.
    if not cot:
        try:
            from chess_trainer.evaluate import constrained_terse_argmax

            move = constrained_terse_argmax(loaded["client"], board, perception=perc)
            _count_policy_move(
                from_model=False,
                rescued=True,
                reason=(
                    f"all {len(samples)} samples illegal (checkpoint "
                    f"{loaded['id']}) -- played constrained argmax-legal rescue"
                ),
            )
            return move, False, loaded["id"], None, False
        except Exception as exc:  # degrade to random, never 500 the move request
            print(
                f"[webapp] constrained rescue failed, falling back to random: {exc}",
                file=sys.stderr,
                flush=True,
            )

    # Random-legal last resort. For CoT engines, still surface the first
    # truncated trace (marked as cut short) rather than showing nothing —
    # the player sees *why* the engine had to fall back.
    fallback_reasoning: str | None = None
    fallback_truncated = False
    if cot:
        for s in samples:
            if _sample_truncated(s.text):
                r = getattr(s, "reasoning", None) or _extract_reasoning(s.text)
                if r:
                    fallback_reasoning, fallback_truncated = r, True
                    break
    _count_policy_move(
        from_model=False,
        reason=f"all {len(samples)} samples illegal (checkpoint {loaded['id']})",
    )
    return (
        random.choice(list(board.legal_moves)),
        False,
        loaded["id"],
        fallback_reasoning,
        fallback_truncated,
    )


def _count_policy_move(
    *, from_model: bool, reason: str | None = None, rescued: bool = False
) -> None:
    """Track model-vote vs. fallback moves; a fallback is loud, never
    silent -- it means the vote produced no legal move. ``rescued`` fallbacks
    played the constrained argmax-legal rescue (model-derived, deterministic);
    unrescued ones played a random legal move."""
    stats = ENGINE.setdefault("policy_stats", {"model_moves": 0, "fallback_moves": 0})
    if from_model:
        stats["model_moves"] += 1
    else:
        stats["fallback_moves"] += 1
        if rescued:
            stats["rescued_moves"] = stats.get("rescued_moves", 0) + 1
        kind = "constrained argmax-legal rescue" if rescued else "random legal move"
        print(
            f"[webapp] FALLBACK MOVE: {kind} played ({reason}). "
            f"totals: {stats['model_moves']} model / {stats['fallback_moves']} fallback "
            f"({stats.get('rescued_moves', 0)} rescued)",
            file=sys.stderr,
            flush=True,
        )


def _draw_samples(
    loaded: dict,
    prompt: str,
    n_samples: int,
    *,
    cot: bool,
    dense: bool,
    temperature: float | None = None,
) -> list:
    """Draw ``n_samples`` completions for ``prompt`` from a loaded checkpoint,
    dispatching per serving provider (a fireworks:// checkpoint can be served
    even while the rest of the engine runs on Tinker — mixed registry) and
    selecting the matching prompt-format sampling params (terse/CoT/dense).

    ``temperature`` overrides the configured serving temperature (used by the
    explain resample round); overridden params are cached per temperature."""
    params = (
        ENGINE["dense_params"] if dense else ENGINE["cot_params"] if cot else ENGINE["params"]
    )
    if temperature is not None:
        ov_key = f"{'dense' if dense else 'cot' if cot else 'terse'}_params@{temperature}"
        ov_params = ENGINE.get(ov_key)
        if ov_params is None:
            ov_params = make_sampling_params(
                CONFIG, temperature=temperature, cot=cot and not dense, dense=dense
            )
            ENGINE[ov_key] = ov_params
        params = ov_params
    from chess_trainer.fireworks_io import FireworksSamplingClient

    if isinstance(loaded["client"], FireworksSamplingClient):
        from chess_trainer.fireworks_io import (
            _FireworksSamplingParams,
            sample_moves as fw_sample_moves,
        )

        fw_params = _FireworksSamplingParams(
            max_tokens=params.max_tokens,
            temperature=params.temperature,
            stop=list(params.stop or []),
        )
        samples = fw_sample_moves(
            loaded["client"], loaded["tokenizer"], prompt, n_samples, fw_params
        )
    elif loaded.get("provider") == "river":
        # river:// checkpoints go through River's own sampling path (session-
        # scoped, checkpoint pinned on the client) with River token budgets.
        from chess_trainer import river_io

        rv_key = "river_dense_params" if dense else "river_cot_params" if cot else "river_params"
        if temperature is not None:
            rv_key = f"{rv_key}@{temperature}"
        rv_params = ENGINE.get(rv_key)
        if rv_params is None:
            rv_params = river_io.make_sampling_params(
                CONFIG,
                temperature=(
                    temperature
                    if temperature is not None
                    else ENGINE_COT_TEMPERATURE if (cot or dense) else ENGINE_TEMPERATURE
                ),
                cot=cot and not dense,
                dense=dense,
            )
            ENGINE[rv_key] = rv_params
        samples = river_io.sample_moves(
            loaded["client"], loaded["tokenizer"], prompt, n_samples, rv_params
        )
    elif loaded.get("provider") == "tinker" and PROVIDER != "tinker":
        # Mixed registry: a tinker:// checkpoint served while the global
        # provider is something else. Use the Tinker implementations directly
        # (the provider_io re-exports point at the wrong provider here).
        from chess_trainer import tinker_io

        tk_key = "tinker_dense_params" if dense else "tinker_cot_params" if cot else "tinker_params"
        if temperature is not None:
            tk_key = f"{tk_key}@{temperature}"
        tk_params = ENGINE.get(tk_key)
        if tk_params is None:
            tk_params = tinker_io.make_sampling_params(
                CONFIG,
                temperature=(
                    temperature
                    if temperature is not None
                    else ENGINE_COT_TEMPERATURE if (cot or dense) else ENGINE_TEMPERATURE
                ),
                cot=cot and not dense, dense=dense,
            )
            ENGINE[tk_key] = tk_params
        samples = tinker_io.sample_moves(
            loaded["client"], loaded["tokenizer"], prompt, n_samples, tk_params
        )
    else:
        samples = sample_moves(loaded["client"], loaded["tokenizer"], prompt, n_samples, params)
    return samples


def _explain_capable(entry: dict) -> bool:
    """True for registry entries trained on the mixed (terse + CoT) format.

    Those are the only checkpoints that can answer the CoT "explain" prompt —
    a terse-only model produces garbage, so the explain endpoint refuses
    anything else when the caller picks a checkpoint explicitly.

    Delegates to the registry's ``modes`` descriptor (explicit
    ``modes: ["terse", "cot"]`` field, with stage/corpus inference for older
    entries) so blend checkpoints like commscale qualify without name tricks."""
    return checkpoints.is_explain_capable(entry)


def _explain_checkpoint_id() -> str | None:
    """Which checkpoint answers "explain this move" queries.

    ``EXPLAIN_CHECKPOINT_ID`` overrides; otherwise the *best-grounded* scored
    dual-format entry (explain-bench ``explain_quality`` metrics), falling
    back to the legacy newest-mixf rule only when nothing has been scored.
    Returns ``None`` when no such checkpoint exists (the endpoint 404s and the
    UI hides the panel gracefully). Archived and unserved entries are never
    auto-picked.

    Delegates to :func:`checkpoints.explain_default_id` (EXPLAIN_CHECKPOINT_ID
    override included) so the archive CLI's "never archive the explain
    default" refusal and this auto-pick can never disagree."""
    return checkpoints.explain_default_id()


def _explain_move(history: list[str], checkpoint_id: str | None = None) -> dict:
    """Explain the last move in ``history`` via the mix checkpoint's CoT prompt.

    Move selection is untouched — this runs *after* the move was played, on
    demand, against the position the engine faced. We draw ``EXPLAIN_SAMPLES``
    CoT completions and prefer a trace whose committed ``<move>`` matches the
    played move. When no first-round trace commits to the played move we
    resample once at ``EXPLAIN_RETRY_TEMPERATURE`` (higher temperature reaches
    more reasoning paths). If that also fails, a last steered round prefills
    the completion with the trained trace opening already committed to the
    played move; a steered match is served flagged ``steered: True``. Only
    when everything fails do we return the best available trace flagged
    ``matchesMove: False`` so the UI can decline to show a wrong-move
    argument."""
    if checkpoint_id:
        # Explicit caller pick: must be a registered dual-format checkpoint.
        entry = checkpoints.get_checkpoint(checkpoint_id)
        if entry is None:
            raise HTTPException(
                status_code=404,
                detail=f"Checkpoint {checkpoint_id} is not registered.",
            )
        if not _explain_capable(entry):
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Checkpoint {checkpoint_id} can't explain moves — only "
                    "dual-format checkpoints (modes include both terse and "
                    "cot) answer the CoT prompt."
                ),
            )
        if not _entry_served(entry):
            raise HTTPException(
                status_code=503,
                detail={
                    "code": "checkpoint_not_served",
                    "message": _NOT_SERVED_MESSAGE,
                },
            )
        cid = checkpoint_id
    else:
        cid = _explain_checkpoint_id()
        if cid is None:
            raise HTTPException(
                status_code=404,
                detail="No dual-format (explanation-capable) checkpoint is registered.",
            )
        entry = checkpoints.get_checkpoint(cid)
        if entry is None:
            raise HTTPException(
                status_code=404, detail=f"Explanation checkpoint {cid} is not registered."
            )
        if not _entry_served(entry):
            raise HTTPException(
                status_code=503,
                detail={
                    "code": "checkpoint_not_served",
                    "message": _NOT_SERVED_MESSAGE,
                },
            )
    board = _board_from_history(history[:-1])
    try:
        played = chess.Move.from_uci(history[-1])
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Malformed move: {history[-1]}") from exc
    if played not in board.legal_moves:
        raise HTTPException(status_code=400, detail="Last history move is illegal.")

    loaded = _get_engine_client(cid)
    # _get_engine_client silently falls back to the pinned default on load
    # failure — a terse-only default cannot answer the CoT prompt, so refuse.
    if loaded is None or loaded["id"] != cid:
        raise HTTPException(
            status_code=503, detail=f"Explanation checkpoint {cid} failed to load."
        )

    t0 = time.perf_counter()
    prompt = chess_core.render_prompt(
        board, cot=True, perception=bool(loaded.get("perception"))
    )

    matched: str | None = None
    fallback: str | None = None
    fallback_truncated = False
    resampled = False

    def _scan(samples: list) -> None:
        nonlocal matched, fallback, fallback_truncated
        for s in samples:
            r = getattr(s, "reasoning", None) or _extract_reasoning(s.text)
            if not r:
                continue
            parsed = chess_core.parse_move(s.text, board, cot=True)
            if parsed.move == played:
                matched = r
                return
            if fallback is None:
                fallback = r
                fallback_truncated = _sample_truncated(s.text)

    _scan(_draw_samples(loaded, prompt, EXPLAIN_SAMPLES, cot=True, dense=False))
    if matched is None and EXPLAIN_RETRY_SAMPLES > 0:
        # No trace argued for the played move — resample hotter for diversity
        # rather than serve an argument for a move that wasn't played.
        resampled = True
        _scan(
            _draw_samples(
                loaded,
                prompt,
                EXPLAIN_RETRY_SAMPLES,
                cot=True,
                dense=False,
                temperature=EXPLAIN_RETRY_TEMPERATURE,
            )
        )

    steered = False
    if matched is None and EXPLAIN_STEER_SAMPLES > 0:
        # Prefill the trained trace opening, already committed to the played
        # move, and let the model finish defending it. In-distribution (the
        # SFT traces open exactly like this) but no longer the model's own
        # choice — flag it so the UI captions honestly.
        from chess_trainer.cot_data_pipeline import _describe_move

        prefill = f" The best move looks like {_describe_move(board, played)}."
        for s in _draw_samples(
            loaded, prompt + prefill, EXPLAIN_STEER_SAMPLES, cot=True, dense=False
        ):
            cont = _extract_reasoning(s.text)
            parsed = chess_core.parse_move(s.text, board, cot=True)
            if cont and parsed.move == played:
                matched = (prefill.strip() + " " + cont.strip()).strip()
                steered = True
                break

    explanation = matched or fallback
    if explanation is None:
        raise HTTPException(
            status_code=502, detail="The engine produced no usable explanation."
        )
    return {
        "move": played.uci(),
        "explanation": explanation,
        "matchesMove": matched is not None,
        "truncated": matched is None and fallback_truncated,
        "resampled": resampled,
        "steered": steered,
        "checkpointId": cid,
        "thinkingMs": int((time.perf_counter() - t0) * 1000),
    }


def _engine_move_bounded(
    board: chess.Board, checkpoint_id: str | None = None
) -> tuple[chess.Move, bool, str | None, str | None, bool]:
    """Run :func:`_engine_move` with a hard deadline.

    The non-streaming endpoints (``/engine/new``, ``/engine/move``) run
    synchronously in FastAPI's threadpool, so a hung provider call would hang
    the request forever. Here the move runs in a worker thread and past
    ``ENGINE_MOVE_TIMEOUT`` we abandon it (the daemon thread finishes or dies
    on its own) and raise a 503 the UI recognises as "engine waking".
    """
    import concurrent.futures

    ex = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    try:
        fut = ex.submit(_engine_move, board, checkpoint_id)
        try:
            return fut.result(timeout=ENGINE_MOVE_TIMEOUT)
        except concurrent.futures.TimeoutError:
            raise HTTPException(
                status_code=503,
                detail={"code": "engine_waking", "message": _WAKING_MESSAGE},
            ) from None
        except CheckpointNotServedError as exc:
            raise HTTPException(
                status_code=503,
                detail={
                    "code": "checkpoint_not_served",
                    "message": _NOT_SERVED_MESSAGE,
                },
            ) from exc
        except Exception as exc:
            if _is_waking_error(exc):
                raise HTTPException(
                    status_code=503,
                    detail={"code": "engine_waking", "message": _WAKING_MESSAGE},
                ) from exc
            raise
    finally:
        # Don't wait for a stuck worker; let it finish in the background.
        ex.shutdown(wait=False)


def _board_from_history(history: list[str]) -> chess.Board:
    try:
        return chess_core.board_from_uci_moves(history)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid move history: {exc}") from exc


# --------------------------------------------------------------------------- #
# Streaming SSE helpers
# --------------------------------------------------------------------------- #

def _sse_event(data: dict) -> str:
    """Format one SSE data event."""
    return f"data: {_json.dumps(data)}\n\n"


_SSE_HEADERS = {
    "X-Accel-Buffering": "no",   # disable nginx buffering
    "Cache-Control": "no-cache",
    "Connection": "keep-alive",
}


async def _reveal_trace(
    trace: str,
    chunk_size: int = 8,
    delay_s: float = 0.012,
) -> AsyncGenerator[str, None]:
    """Emit a completed reasoning trace as progressive-reveal SSE chunks.

    Breaks ``trace`` into ``chunk_size``-character pieces and yields each as a
    ``reasoning_chunk`` event, sleeping ``delay_s`` between them so the client
    renders them progressively rather than as one batch.  Typical 500-char
    trace: ~63 chunks × 12 ms ≈ 750 ms reveal time.
    """
    for i in range(0, len(trace), chunk_size):
        yield _sse_event({"type": "reasoning_chunk", "text": trace[i : i + chunk_size]})
        await asyncio.sleep(delay_s)


async def _stream_fireworks_cot_move(
    board: chess.Board,
    loaded: dict,
    human_color: str,
    human_move_uci: str | None,
    t0: float,
    session_id: str | None = None,
) -> AsyncGenerator[str, None]:
    """True-streaming path for Fireworks CoT/r1z checkpoints.

    Runs the **first** sample as a live token stream so the reasoning panel
    fills in during inference.  The remaining ``ENGINE_COT_SAMPLES - 1``
    samples run as non-streaming background requests for the majority vote.

    If the streamed sample wins: its trace was already emitted — done.
    If a different sample wins: emit ``reasoning_reset`` then reveal the
    winner's trace via :func:`_reveal_trace` before the ``done`` event.
    """
    from chess_trainer.fireworks_io import (
        FireworksSamplingClient,
        _FireworksSamplingParams,
        _completions,
        _completions_stream,
    )

    dense = _is_dense_stage(loaded.get("stage"))
    prompt = (
        chess_core.render_dense_prompt(board)
        if dense
        else chess_core.render_prompt(
            board, cot=True, perception=bool(loaded.get("perception"))
        )
    )
    model = loaded["client"].model
    base_params = ENGINE["dense_params"] if dense else ENGINE["cot_params"]
    fw_params = _FireworksSamplingParams(
        max_tokens=base_params.max_tokens,
        temperature=base_params.temperature,
        stop=list(base_params.stop or []),
    )
    n_extra = max(0, ENGINE_COT_SAMPLES - 1)

    # --- async queue to bridge the blocking streaming thread ----------------
    chunk_q: asyncio.Queue = asyncio.Queue()
    loop = asyncio.get_event_loop()
    streamed_box: dict = {"text": "", "error": None}

    def _stream_worker() -> None:
        # ``forwarding`` tracks whether we're still sending live chunks to the
        # client.  We stop forwarding as soon as ``<move>`` appears in the
        # accumulated text, but we KEEP consuming the stream to completion so
        # the full text is available for the majority vote.  Breaking early
        # would truncate the first sample, making it unparsable and silently
        # dropping it from the vote (Bug 1 fix).
        #
        # Split-boundary handling: ``<move>`` may be split across chunks, e.g.
        # "…<mo" + "ve>…".  We use a ``pending`` buffer to hold back any
        # trailing prefix of ``<move>`` at the end of a chunk; the prefix is
        # prepended to the next chunk before testing.  Only when the next chunk
        # either completes or refutes the tag do we flush.
        MOVE_TAG = "<move>"
        forwarding = True
        pending = ""   # trailing prefix of MOVE_TAG held back from last chunk
        try:
            for chunk in _completions_stream(prompt, fw_params, model):
                streamed_box["text"] += chunk
                if forwarding:
                    to_process = pending + chunk
                    pending = ""
                    if MOVE_TAG in to_process:
                        # Complete <move> found.  Forward only text before it.
                        forwarding = False
                        move_pos = to_process.index(MOVE_TAG)
                        reasoning_part = to_process[:move_pos]
                        if reasoning_part:
                            loop.call_soon_threadsafe(
                                chunk_q.put_nowait, ("chunk", reasoning_part)
                            )
                        # No break: keep consuming to completion for the vote
                    else:
                        # Check whether the end of ``to_process`` is a prefix
                        # of MOVE_TAG (tag may complete in the next chunk).
                        for plen in range(
                            min(len(MOVE_TAG) - 1, len(to_process)), 0, -1
                        ):
                            if to_process.endswith(MOVE_TAG[:plen]):
                                pending = to_process[-plen:]
                                to_process = to_process[:-plen]
                                break
                        if to_process:
                            loop.call_soon_threadsafe(
                                chunk_q.put_nowait, ("chunk", to_process)
                            )
                # forwarding=False: accumulated for vote, nothing forwarded
        except Exception as exc:
            streamed_box["error"] = exc
            print(f"[server] Fireworks stream error: {exc}", file=sys.stderr)
        finally:
            # If the stream ended while still forwarding and we held a
            # pending prefix back, flush it — the tag was never completed,
            # so the buffered text is ordinary reasoning content.
            if forwarding and pending:
                loop.call_soon_threadsafe(chunk_q.put_nowait, ("chunk", pending))
            loop.call_soon_threadsafe(chunk_q.put_nowait, ("done", None))

    # Launch streaming thread + background sample tasks concurrently.
    # create_task schedules them on the event loop immediately so the background
    # samples run in parallel with the chunk-draining loop below.
    threading.Thread(target=_stream_worker, daemon=True, name="fw-stream").start()
    extra_tasks = [
        asyncio.create_task(
            asyncio.to_thread(_completions, prompt, fw_params, 1, model)
        )
        for _ in range(n_extra)
    ]

    # Drain live chunks until the streaming thread signals done. Bounded: a
    # wake-up that never answers must not leave the stream open forever.
    deadline = time.monotonic() + ENGINE_MOVE_TIMEOUT
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise asyncio.TimeoutError("engine move deadline exceeded")
        kind, payload = await asyncio.wait_for(chunk_q.get(), timeout=remaining)
        if kind == "done":
            break
        yield _sse_event({"type": "reasoning_chunk", "text": payload})

    # Collect background samples (should be done or close to done by now)
    extra_samples: list = []
    sample_errors: list = []
    for task in extra_tasks:
        try:
            remaining = max(1.0, deadline - time.monotonic())
            extra_samples.extend(await asyncio.wait_for(task, timeout=remaining))
        except Exception as exc:
            sample_errors.append(exc)
            print(f"[server] Fireworks background sample error: {exc}", file=sys.stderr)

    # Every request failed while the deployment wakes: tell the player the
    # engine is waking instead of silently playing a random fallback move.
    if not streamed_box["text"] and not extra_samples:
        for exc in [streamed_box.get("error"), *sample_errors]:
            if exc is not None and (
                _is_waking_error(exc) or isinstance(exc, asyncio.TimeoutError)
            ):
                raise exc

    # --- vote ---
    from chess_trainer.tinker_io import Sample as _Sample

    all_samples = []
    if streamed_box["text"]:
        all_samples.append(_Sample(text=streamed_box["text"]))
    all_samples.extend(extra_samples)

    votes: Counter[str] = Counter()
    reasoning_by_uci: dict[str, str] = {}
    for s in all_samples:
        parsed = chess_core.parse_move(s.text, board, cot=True)
        if parsed.legal and parsed.move is not None:
            uci = parsed.move.uci()
            votes[uci] += 1
            if uci not in reasoning_by_uci:
                r = getattr(s, "reasoning", None) or _extract_reasoning(s.text)
                if r:
                    reasoning_by_uci[uci] = r

    thinking_ms = int((time.perf_counter() - t0) * 1000)

    if votes:
        best_uci = votes.most_common(1)[0][0]
        move = chess.Move.from_uci(best_uci)
        ckpt_id = loaded["id"]
        from_model = True
        _count_policy_move(from_model=True)
        final_reasoning = reasoning_by_uci.get(best_uci)
        final_truncated = False

        # Did the winning trace differ from what we streamed live?
        streamed_reasoning = _extract_reasoning(streamed_box["text"]) if streamed_box["text"] else None
        if final_reasoning and final_reasoning != streamed_reasoning:
            # Replace: clear the streamed trace, reveal the winner's trace instead
            yield _sse_event({"type": "reasoning_reset"})
            async for ev in _reveal_trace(final_reasoning):
                yield ev
        # else: the streamed sample won — its trace is already on screen
    else:
        move = random.choice(list(board.legal_moves))
        ckpt_id = loaded["id"]
        from_model = False
        _count_policy_move(
            from_model=False,
            reason=f"all {len(all_samples)} streamed samples illegal (checkpoint {ckpt_id})",
        )
        # No legal sample. If the live-streamed trace hit the token budget its
        # text is already on the player's screen ending mid-word — surface it
        # in the final state, flagged as truncated, so the UI can label it.
        final_reasoning = None
        final_truncated = False
        for s in all_samples:
            if _sample_truncated(s.text):
                r = getattr(s, "reasoning", None) or _extract_reasoning(s.text)
                if r:
                    final_reasoning, final_truncated = r, True
                    break

    board.push(move)
    yield _sse_event({
        "type": "done",
        "state": _render(
            board, human_color,
            human_move=human_move_uci,
            engine_move=move.uci(),
            thinking_ms=thinking_ms,
            engine_checkpoint=ckpt_id,
            engine_reasoning=final_reasoning,
            engine_reasoning_truncated=final_truncated,
            engine_fallback=not from_model,
            record_session=session_id,
        ),
    })


async def _stream_engine_move(
    board: chess.Board,
    human_color: str,
    checkpoint_id: str | None,
    human_move_uci: str | None = None,
    session_id: str | None = None,
) -> AsyncGenerator[str, None]:
    """Top-level SSE async generator for one engine turn.

    Dispatches to the appropriate streaming strategy per provider:

    * **Fireworks CoT/r1z**: true token stream from the inference API
      (first sample live; N-1 background; winner trace replaces if needed).
    * **River, Tinker, non-CoT Fireworks**: run the full vote in
      ``asyncio.to_thread``, then reveal the winning trace progressively.

    Yields SSE-formatted strings.  Final event has ``type="done"`` and
    contains the full game-state JSON (same shape as ``/engine/move``).

    Bug 3 fix: any runtime exception after headers are sent is caught and
    forwarded to the client as a structured ``{"type":"error",...}`` event
    instead of leaving the stream open with no final event.
    """
    try:
        t0 = time.perf_counter()

        loaded = _get_engine_client(checkpoint_id)
        if loaded is None:
            _count_policy_move(from_model=False, reason="no checkpoint loaded (stream)")
            move = random.choice(list(board.legal_moves))
            board.push(move)
            thinking_ms = int((time.perf_counter() - t0) * 1000)
            yield _sse_event({
                "type": "done",
                "state": _render(
                    board, human_color,
                    human_move=human_move_uci,
                    engine_move=move.uci(),
                    thinking_ms=thinking_ms,
                    engine_fallback=True,
                    record_session=session_id,
                ),
            })
            return

        dense = _is_dense_stage(loaded.get("stage"))
        cot = dense or _is_cot_stage(loaded.get("stage"))

        # True-streaming path for Fireworks CoT/r1z checkpoints.
        from chess_trainer.fireworks_io import FireworksSamplingClient
        if isinstance(loaded["client"], FireworksSamplingClient) and cot:
            async for ev in _stream_fireworks_cot_move(
                board, loaded, human_color, human_move_uci, t0,
                session_id=session_id,
            ):
                yield ev
            return

        # Blocking path (River, Tinker, non-CoT Fireworks):
        # Run the full majority vote in a thread, then progressively reveal.
        # Bounded: a hung wake-up must surface as "engine waking", not a
        # stream that never emits its done event.
        move, from_model, ckpt_id, reasoning, reasoning_truncated = await asyncio.wait_for(
            asyncio.to_thread(_engine_move, board, checkpoint_id),
            timeout=ENGINE_MOVE_TIMEOUT,
        )
        thinking_ms = int((time.perf_counter() - t0) * 1000)

        if reasoning:
            async for ev in _reveal_trace(reasoning):
                yield ev

        board.push(move)
        yield _sse_event({
            "type": "done",
            "state": _render(
                board, human_color,
                human_move=human_move_uci,
                engine_move=move.uci(),
                thinking_ms=thinking_ms,
                engine_checkpoint=ckpt_id,
                engine_reasoning=reasoning,
                engine_reasoning_truncated=reasoning_truncated,
                engine_fallback=not from_model,
                record_session=session_id,
            ),
        })

    except Exception as exc:
        # The HTTP 200 headers were already sent; report the failure as a
        # structured error event so the client can display it rather than
        # hanging on "ended without a done event".
        print(
            f"[server] _stream_engine_move failed: {exc!r}",
            file=sys.stderr, flush=True,
        )
        if isinstance(exc, CheckpointNotServedError):
            yield _sse_event(
                {
                    "type": "error",
                    "code": "checkpoint_not_served",
                    "message": _NOT_SERVED_MESSAGE,
                }
            )
        elif isinstance(exc, asyncio.TimeoutError) or _is_waking_error(exc):
            yield _sse_event(
                {"type": "error", "code": "engine_waking", "message": _WAKING_MESSAGE}
            )
        else:
            yield _sse_event({"type": "error", "message": str(exc)})


# --------------------------------------------------------------------------- #
# Routes
# --------------------------------------------------------------------------- #
@app.post("/engine/stream/new")
async def stream_new_game(req: NewGame):
    """SSE endpoint mirroring ``/engine/new`` with progressive reasoning reveal.

    For white (engine doesn't open), returns the initial board state in a
    single ``done`` event.  For black (engine opens), streams the reasoning
    trace as ``reasoning_chunk`` events then emits ``done``.
    """
    human_color = "black" if req.humanColor == "black" else "white"
    board = chess.Board()

    if human_color == "white":
        # Engine doesn't move on game start when human plays white.
        state = _render(board, human_color)
        async def _immediate():
            yield _sse_event({"type": "done", "state": state})
        return StreamingResponse(_immediate(), media_type="text/event-stream", headers=_SSE_HEADERS)

    async def _gen():
        # Belt-and-suspenders: _stream_engine_move already catches internally,
        # but wrap here too in case an exception escapes the generator itself
        # (e.g. from a yield statement).
        try:
            async for ev in _stream_engine_move(board, human_color, req.checkpointId):
                yield ev
        except Exception as exc:
            print(f"[server] stream/new _gen failed: {exc!r}", file=sys.stderr, flush=True)
            yield _sse_event({"type": "error", "message": str(exc)})

    return StreamingResponse(_gen(), media_type="text/event-stream", headers=_SSE_HEADERS)


@app.post("/engine/stream/move")
async def stream_make_move(req: MoveRequest):
    """SSE endpoint mirroring ``/engine/move`` with progressive reasoning reveal.

    Validates the human move synchronously (fast) then streams the engine
    reply as ``reasoning_chunk`` events before a final ``done`` event that
    carries the full game state (same JSON shape as ``/engine/move``).
    """
    human_color = "black" if req.humanColor == "black" else "white"
    board = _board_from_history(req.history)

    turn = "white" if board.turn == chess.WHITE else "black"
    if chess_core.settled_outcome(board) is not None:
        raise HTTPException(status_code=400, detail="Game is already over.")
    if turn != human_color:
        raise HTTPException(status_code=400, detail="It is not your turn.")

    promo = (req.promotion or "").strip().lower() or None
    uci = f"{req.from_square}{req.to}{promo or ''}"
    try:
        human_move = chess.Move.from_uci(uci)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Malformed move: {uci}") from exc
    if human_move not in board.legal_moves:
        raise HTTPException(status_code=400, detail="Illegal move.")

    board.push(human_move)

    if chess_core.settled_outcome(board) is not None:
        state = _render(
            board,
            human_color,
            human_move=human_move.uci(),
            record_checkpoint=req.checkpointId,
            record_session=req.sessionId,
        )
        async def _game_over():
            yield _sse_event({"type": "done", "state": state})
        return StreamingResponse(_game_over(), media_type="text/event-stream", headers=_SSE_HEADERS)

    async def _gen():
        try:
            async for ev in _stream_engine_move(
                board, human_color, req.checkpointId, human_move.uci(),
                session_id=req.sessionId,
            ):
                yield ev
        except Exception as exc:
            print(f"[server] stream/move _gen failed: {exc!r}", file=sys.stderr, flush=True)
            yield _sse_event({"type": "error", "message": str(exc)})

    return StreamingResponse(_gen(), media_type="text/event-stream", headers=_SSE_HEADERS)


@app.get("/engine/health")
def health() -> dict:
    # One resolution for the whole response so engineReady/defaultCheckpoint
    # cannot straddle a concurrent promotion.
    default_id = _current_default_id()
    return {
        "status": "ok",
        "engineReady": default_id is not None,
        "model": ENGINE.get("model"),
        "defaultCheckpoint": default_id,
        "error": ENGINE.get("error"),
        # The shipped move policy vs. the benchmarked one (task: prove the
        # play app uses the vote policy the benchmarks measured).
        "policy": ENGINE.get("policy") or shipped_policy_report(),
        "policyDrift": ENGINE.get("policy_drift"),
        "policyStats": ENGINE.get("policy_stats"),
    }

@app.get("/engine/lichess")
def lichess_summary() -> dict:
    """The bot's live human-facing rating (task #358): username, profile URL,
    per-speed Lichess ratings, and the win/loss record the bridge has
    accumulated. ``available: False`` (never 404) when the bot has not run,
    so the UI can simply hide the line.

    Also carries ``audit`` (task #387): the headline finishing numbers from
    the last Stockfish audit of those same games -- conversion at +300,
    mate-in-one delivery, blunder rate, performance rating -- or ``None``
    until ``python -m chess_trainer.lichess_audit`` has been run."""
    from chess_trainer.lichess_bot import load_summary

    try:
        summary = load_summary()
    except Exception as exc:  # a torn status doc must never break the app
        print(f"[webapp] lichess summary failed: {exc}", file=sys.stderr, flush=True)
        summary = None
    if summary is None:
        # Distinguish "bridge configured but hasn't written its first status
        # update yet" (fresh deploy: the status doc is runtime-only and never
        # ships in the image) from "never set up" -- the UI shows an honest
        # "starting" state instead of a setup hint on a booting VM.
        configured = bool(os.environ.get("LICHESS_BOT_TOKEN", "").strip())
        return {"available": False, "configured": configured}
    return {"available": True, "configured": True, **summary}


def _annotate_stale_elo(entry: dict) -> dict:
    """Return the entry's metrics, flagging an ``elo_ladder`` rating that was
    measured under a *previous* shipped policy (task #259: when the play style
    changes — e.g. the vote was retired for greedy+rescue — stored ratings go
    silently stale until the ladder reruns). Adds ``policy_stale`` and
    ``current_policy`` inside ``elo_ladder`` when the recorded policy label no
    longer matches what the ladder would measure today for this stage."""
    from chess_trainer.elo_ladder import shipped_policy_label_for_stage

    metrics = dict(entry.get("metrics", {}) or {})
    ladder = metrics.get("elo_ladder")
    if isinstance(ladder, dict) and ladder.get("policy"):
        current = shipped_policy_label_for_stage(entry.get("stage"))
        if ladder["policy"] != current:
            ladder = dict(ladder)
            ladder["policy_stale"] = True
            ladder["current_policy"] = current
            metrics["elo_ladder"] = ladder
    return metrics
@app.get("/engine/checkpoints")
def list_checkpoints(includeArchived: int = 0) -> dict:
    """List the checkpoints a player can face, marking the pinned default.

    Archived (retired) entries are excluded unless ``includeArchived=1`` --
    the UI's "Show archived models" toggle. ``elo_ladder`` metrics measured
    under a superseded play style carry a ``policy_stale`` flag
    (see :func:`_annotate_stale_elo`)."""
    default_id = _current_default_id()
    entries = checkpoints.list_checkpoints(include_archived=bool(includeArchived))
    from chess_trainer.webapp import action_value

    # A web-selectable opponent, not a registry/default promotion. In particular,
    # the Lichess bot continues to resolve the existing Qwen default.
    entries = [action_value.entry()] + [
        e for e in entries if e["id"] != action_value.MODEL_ID
    ]
    return {
        "default": default_id,
        # What answers "explain this move" when no checkpoint is requested
        # (EXPLAIN_CHECKPOINT_ID override included) — the UI marks it as the
        # default in the explain-model picker.
        "explainDefault": _explain_checkpoint_id(),
        "checkpoints": [
            {
                "id": e["id"],
                "label": e.get("label"),
                "stage": e.get("stage"),
                "created": e.get("created"),
                "metrics": _annotate_stale_elo(e),
                "isDefault": e["id"] == default_id,
                "explainCapable": _explain_capable(e),
                # Compact explanation-quality summary from the explain bench
                # (grounded-claim %, hedging share, reason length, flagged
                # below EXPLAIN_GROUNDED_MIN); None when never scored. The
                # picker shows it so a waffle-prone explainer is visible.
                "explainQuality": checkpoints.explain_quality_summary(e),
                "archived": bool(e.get("archived")),
                "archivedReason": e.get("archived_reason"),
                # False when the sampler path scheme has no live serving
                # backend (fireworks:// after the deployments were retired).
                # The UI hides unserved checkpoints from the opponent picker.
                "served": _entry_served(e),
            }
            for e in entries
        ],
    }


@app.post("/engine/new")
def new_game(req: NewGame) -> dict:
    human_color = "black" if req.humanColor == "black" else "white"
    board = chess.Board()
    engine_move = None
    thinking_ms = None
    engine_checkpoint = None
    engine_reasoning = None
    engine_reasoning_truncated = False
    from_model = True
    # If the human plays black, the engine (white) opens.
    if human_color == "black":
        start = time.perf_counter()
        move, from_model, engine_checkpoint, engine_reasoning, engine_reasoning_truncated = _engine_move_bounded(
            board, req.checkpointId
        )
        thinking_ms = int((time.perf_counter() - start) * 1000)
        engine_move = move.uci()
        board.push(move)
    return _render(
        board,
        human_color,
        engine_move=engine_move,
        thinking_ms=thinking_ms,
        engine_checkpoint=engine_checkpoint,
        engine_reasoning=engine_reasoning,
        engine_reasoning_truncated=engine_reasoning_truncated,
        engine_fallback=not from_model,
    )


@app.post("/engine/move")
def make_move(req: MoveRequest) -> dict:
    human_color = "black" if req.humanColor == "black" else "white"
    board = _board_from_history(req.history)

    turn = "white" if board.turn == chess.WHITE else "black"
    if chess_core.settled_outcome(board) is not None:
        raise HTTPException(status_code=400, detail="Game is already over.")
    if turn != human_color:
        raise HTTPException(status_code=400, detail="It is not your turn.")

    promo = (req.promotion or "").strip().lower() or None
    uci = f"{req.from_square}{req.to}{promo or ''}"
    try:
        human_move = chess.Move.from_uci(uci)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Malformed move: {uci}") from exc
    if human_move not in board.legal_moves:
        raise HTTPException(status_code=400, detail="Illegal move.")

    board.push(human_move)

    # Human's move may have ended the game.
    if chess_core.settled_outcome(board) is not None:
        return _render(
            board,
            human_color,
            human_move=human_move.uci(),
            record_checkpoint=req.checkpointId,
            record_session=req.sessionId,
        )

    # Engine replies.
    start = time.perf_counter()
    move, from_model, engine_checkpoint, engine_reasoning, engine_reasoning_truncated = _engine_move_bounded(
        board, req.checkpointId
    )
    thinking_ms = int((time.perf_counter() - start) * 1000)
    board.push(move)

    return _render(
        board,
        human_color,
        human_move=human_move.uci(),
        engine_move=move.uci(),
        thinking_ms=thinking_ms,
        engine_checkpoint=engine_checkpoint,
        engine_reasoning=engine_reasoning,
        engine_reasoning_truncated=engine_reasoning_truncated,
        engine_fallback=not from_model,
        record_session=req.sessionId,
    )


@app.post("/engine/explain")
def explain_move(req: ExplainRequest) -> dict:
    """Opt-in "explain this move" panel: query the mixed-format checkpoint's
    CoT interface about the last move in ``history``. Runs entirely outside the
    move-selection path (terse selection and latency are unchanged when the
    panel is off — and the move has already been played when this is called).
    Bounded like the move endpoints so a waking provider can't hang it."""
    if not req.history:
        raise HTTPException(status_code=400, detail="history must contain at least one move.")
    import concurrent.futures

    ex = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    try:
        fut = ex.submit(_explain_move, list(req.history), req.checkpointId)
        try:
            return fut.result(timeout=ENGINE_MOVE_TIMEOUT)
        except concurrent.futures.TimeoutError:
            raise HTTPException(
                status_code=503,
                detail={"code": "engine_waking", "message": _WAKING_MESSAGE},
            ) from None
        except Exception as exc:
            if _is_waking_error(exc):
                raise HTTPException(
                    status_code=503,
                    detail={"code": "engine_waking", "message": _WAKING_MESSAGE},
                ) from exc
            raise
    finally:
        ex.shutdown(wait=False)


# -- Production static frontend -------------------------------------------
# In development the Vite dev server serves the React app and proxies /engine
# here. In production (deployment) this process is the only server, so it also
# serves the built frontend from artifacts/chess/dist/public with an SPA
# fallback. STATIC_DIR is opt-in so dev behaviour is unchanged.
_static_dir = os.environ.get("CHESS_STATIC_DIR")
if _static_dir and os.path.isdir(_static_dir):
    from fastapi.responses import FileResponse
    from fastapi.staticfiles import StaticFiles

    _index = os.path.join(_static_dir, "index.html")

    app.mount("/assets", StaticFiles(directory=os.path.join(_static_dir, "assets")), name="assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    def _spa(full_path: str):  # pragma: no cover - deployment-only path
        # Never shadow the API: /engine/* routes are matched first by FastAPI,
        # but be explicit for safety.
        if full_path.startswith("engine"):
            from fastapi import HTTPException

            raise HTTPException(status_code=404)
        candidate = os.path.join(_static_dir, full_path)
        if full_path and os.path.isfile(candidate):
            return FileResponse(candidate)
        return FileResponse(_index)


def main() -> None:
    import uvicorn

    port = int(os.environ.get("PORT") or os.environ.get("CHESS_ENGINE_PORT", "8000"))
    # Bind all interfaces so the workflow port monitor detects the open port.
    uvicorn.run(app, host="0.0.0.0", port=port, log_level="info")


if __name__ == "__main__":
    main()
