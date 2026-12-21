"""
pick_campaign -- harness-enumerated moves + verifiable-reward RL (one campaign)
===============================================================================

Both dense-lane attempts died on the same wall (see
``docs/research/DENSE_RL_NO_GO.md``): when the model must WRITE the legal-move
list itself, the trace tax compounds per-move legality into near-certain
greedy forfeit. This campaign flips the objective: the **harness enumerates
the legal moves into the prompt** (sorted UCI) and the model only picks one
(``<move>uci</move>``). Illegality disappears by construction, so the whole
RL reward budget goes at *strength* -- the verifiable centipawn-loss-vs-best
reward already proven in the RL stack.

This is a DIFFERENT ENGINE DESIGN, not an improvement of the shipped one. Its
numbers (cp-loss/move, match score; completion is ~100% by construction) are a
separate policy class -- never merged with the raw-legality benchmarks, never
promoted, never the app default. Everything lives under the isolated
``pick_`` checkpoint prefix and the ``pick_rl`` run id.

Phases (resumable -- a state file skips completed phases on rerun):

1. **corpus** -- re-render ~40k existing Stockfish-labeled public positions in
   the pick format (:mod:`pick_data_pipeline`). Format-teaching only.
2. **warm-up SFT** -- one epoch from the best terse 10M checkpoint's training
   state (``SFT_INIT_FROM=scale10m_sft``), so the pick policy starts with all
   the 10M strength and merely learns the new prompt shape.
3. **warm-up bench** -- wide pick benchmark (>=40 games) of the warm-up: the
   baseline the RL delta is judged against.
4. **RL** -- ONE bounded verifiable-reward chunk (default 24 steps run as 3x8
   sub-chunks with a pick bench between them; a degrading trend -- cp-loss up
   AND match score down vs the previous sub-chunk -- stops the run early, per
   the stop-the-run rule). On-policy games, cp-loss-vs-best reward, chunked
   resume via the standard RL pointers.
5. **final bench + verdict** -- wide pick benchmark of the post-RL weights;
   the verdict is the delta RL buys over the warm-up.

Launch via the arm-file-guarded workflow (touch ``artifacts/.arm-pick`` and
restart "Pick Campaign"); one training run at a time, per the run rules.
"""

from __future__ import annotations

import json
import os


def _setdefaults() -> None:
    """The campaign recipe, applied BEFORE any chess_trainer import reads env.
    Everything is a default -- the workflow command can override any knob."""
    d = os.environ.setdefault
    d("CKPT_PREFIX", "pick_")            # isolated pointers/registry stages
    d("PICK_FORMAT", "1")                # the whole point
    d("RUN_ID", "pick_rl")               # RL run doc (SFT gets its own below)
    # Warm-up SFT: format teaching from the 10M base's training state.
    d("SFT_INIT_FROM", "scale10m_sft")
    d("SFT_DATASET_PATH", "chess-trainer/artifacts/pick_sft_dataset.jsonl")
    d("SFT_EPOCHS", "1")
    d("SFT_BATCH_SIZE", "128")
    d("SFT_LR", "1e-4")                  # gentler than fresh-SFT 2e-4: the base is the asset
    d("SFT_CHECKPOINT_EVERY", "100")
    d("SFT_BENCH_EVERY", "0")            # raw-legality mid-run benches are meaningless here
    # RL: one bounded chunk, verifiable cp-loss reward, on-policy games.
    d("RL_STEPS", "8")                   # per sub-chunk; total = PICK_RL_MAX_CHUNKS * this
    d("RL_CHECKPOINT_EVERY", "4")
    d("RL_ONPOLICY", "1")
    d("RL_OPPONENT_SKILL", "0")
    d("RL_LR", "4e-5")
    d("RL_COMPLETION_CHECK", "0")        # raw-completion probes don't apply to pick
    # Benches.
    d("PICK_BENCH_GAMES", "40")          # wide bench for verdicts (>= 40 games)
    d("PICK_CHUNK_BENCH_GAMES", "20")    # cheaper trend probe between sub-chunks


_setdefaults()

from chess_trainer import checkpoints  # noqa: E402
from chess_trainer import pick_benchmark  # noqa: E402
from chess_trainer import pick_data_pipeline  # noqa: E402
from chess_trainer import run_status  # noqa: E402
from chess_trainer import stockfish_engine as sf  # noqa: E402
from chess_trainer.config import CONFIG  # noqa: E402

ARM_FILE = "chess-trainer/artifacts/.arm-pick"
STATE_PATH = "chess-trainer/artifacts/runs/pick_campaign.state.json"

MAX_CHUNKS = int(os.environ.get("PICK_RL_MAX_CHUNKS", "3"))
CHUNK_STEPS = CONFIG.rl_steps  # RL_STEPS is the per-sub-chunk length


def _load_state() -> dict:
    # Torn-write tolerant (valid-prefix recovery) + atomic writes, shared
    # with every other campaign sidecar.
    from chess_trainer import campaign_resume

    return campaign_resume.load_state(STATE_PATH)


def _save_state(state: dict) -> None:
    from chess_trainer import campaign_resume

    campaign_resume.save_state(STATE_PATH, state)


def _bench_sampler(path: str, games: int, label: str, seed: int = 0) -> dict:
    """Pick-benchmark a sampler checkpoint and append the row to the run log."""
    from chess_trainer.tinker_io import make_service_client

    sc = make_service_client().create_sampling_client(model_path=path)
    tokenizer = sc.get_tokenizer()
    with sf.open_engine() as engine:
        report = pick_benchmark.run_pick_benchmark(
            sc, tokenizer, engine, CONFIG, games, CONFIG.rl_opponent_skill, seed=seed
        )
    pick_benchmark.print_report(report, CONFIG.rl_opponent_skill, label=label)
    metrics = report.as_metrics()
    metrics["label"] = label
    metrics["sampler_path"] = path
    run_status.append_bench(os.environ["RUN_ID"], metrics)
    return metrics


def _degrading(prev: dict, cur: dict) -> bool:
    """The stop rule between RL sub-chunks: strictly worse on BOTH headline
    axes (cp-loss up, match score down) versus the previous bench."""
    return (
        cur["avg_cp_loss"] > prev["avg_cp_loss"]
        and cur["match_score"] < prev["match_score"]
    )


def main() -> None:
    state = _load_state()
    rs = run_status.RunStatus(
        os.environ["RUN_ID"],
        kind="pick",
        total_steps=MAX_CHUNKS * CHUNK_STEPS,
        note="harness-enumerated pick lane: warm-up SFT + verifiable-reward RL",
    )

    # ---- Phase 1: corpus -------------------------------------------------
    dataset_path = os.environ["SFT_DATASET_PATH"]
    if not state.get("corpus_done"):
        rs.update(phase="corpus", force=True)
        if not os.path.exists(dataset_path):
            pick_data_pipeline.build(dataset_path)
        else:
            print(f"Corpus already on disk: {dataset_path}")
        state["corpus_done"] = True
        _save_state(state)

    # ---- Phase 2: warm-up SFT --------------------------------------------
    if not state.get("sft_done"):
        rs.update(phase="warmup_sft", force=True)
        from chess_trainer import sft_train

        os.environ["RUN_ID_SAVED"] = os.environ["RUN_ID"]
        os.environ["RUN_ID"] = "pick_sft"
        os.environ["SFT_STATUS_PATH"] = "chess-trainer/artifacts/runs/pick_sft_status.json"
        try:
            sft_train.main(CONFIG, dataset_path=dataset_path)
        finally:
            os.environ["RUN_ID"] = os.environ.pop("RUN_ID_SAVED")
        sampler = checkpoints.load_pointer(checkpoints.SFT_SAMPLER)
        state["sft_done"] = True
        state["sft_sampler"] = sampler
        _save_state(state)

    # ---- Phase 3: warm-up wide bench ---------------------------------------
    wide_games = int(os.environ["PICK_BENCH_GAMES"])
    if not state.get("warmup_bench"):
        rs.update(phase="warmup_bench", force=True)
        state["warmup_bench"] = _bench_sampler(
            state["sft_sampler"], wide_games, "pick warm-up (pre-RL)", seed=1
        )
        _save_state(state)

    # ---- Phase 4: RL sub-chunks with trend stopping ------------------------
    from chess_trainer import rl_train

    chunk_games = int(os.environ["PICK_CHUNK_BENCH_GAMES"])
    benches: list[dict] = state.get("chunk_benches", [])
    chunks_done = int(state.get("chunks_done", 0))
    stopped_early = bool(state.get("stopped_early", False))
    while chunks_done < MAX_CHUNKS and not stopped_early:
        rs.update(phase=f"rl_chunk_{chunks_done + 1}", step=chunks_done * CHUNK_STEPS, force=True)
        os.environ["RUN_FINISH"] = "0"
        os.environ["RUN_TOTAL_STEPS"] = str(MAX_CHUNKS * CHUNK_STEPS)
        os.environ["RUN_STEP_OFFSET"] = str(chunks_done * CHUNK_STEPS)
        if chunks_done > 0 or checkpoints.load_pointer(checkpoints.RL):
            os.environ["RL_RESUME"] = "1"
        rl_train.main(CONFIG)
        chunks_done += 1
        sampler = checkpoints.load_pointer(checkpoints.RL_SAMPLER)
        bench = _bench_sampler(
            sampler, chunk_games, f"pick RL chunk {chunks_done}", seed=1 + chunks_done
        )
        prev = benches[-1] if benches else None
        benches.append(bench)
        state.update(
            chunks_done=chunks_done, chunk_benches=benches, rl_sampler=sampler
        )
        if prev is not None and _degrading(prev, bench):
            print(
                f"STOP: degrading trend after chunk {chunks_done} "
                f"(cp-loss {prev['avg_cp_loss']} -> {bench['avg_cp_loss']}, "
                f"score {prev['match_score']} -> {bench['match_score']})"
            )
            stopped_early = True
            state["stopped_early"] = True
        _save_state(state)

    # ---- Phase 5: final wide bench + verdict -------------------------------
    if not state.get("final_bench"):
        rs.update(phase="final_bench", force=True)
        state["final_bench"] = _bench_sampler(
            state["rl_sampler"], wide_games, "pick post-RL (final)", seed=99
        )
        _save_state(state)

    warm = state["warmup_bench"]
    final = state["final_bench"]
    # Register both ends of the experiment in the registry (never default).
    if not state.get("registered"):
        # The pick harness emits a single move completion (no CoT trace);
        # closest declared format is terse.
        checkpoints.register_checkpoint(
            "pick_sft", state["sft_sampler"], label="pick warm-up (harness-assisted)",
            metrics=warm, modes=["terse"],
        )
        checkpoints.register_checkpoint(
            "pick_rl", state["rl_sampler"], label="pick post-RL (harness-assisted)",
            metrics=final, modes=["terse"],
        )
        state["registered"] = True
        _save_state(state)

    delta_cp = final["avg_cp_loss"] - warm["avg_cp_loss"]
    delta_score = final["match_score"] - warm["match_score"]
    verdict = {
        "warmup": warm,
        "final": final,
        "delta_avg_cp_loss": round(delta_cp, 1),
        "delta_match_score": round(delta_score, 4),
        "stopped_early": stopped_early,
        "chunks_done": chunks_done,
    }
    print("\nPICK_CAMPAIGN_VERDICT " + json.dumps(verdict))
    rs.finish(note="pick campaign complete", verdict=verdict)


if __name__ == "__main__":
    main()
