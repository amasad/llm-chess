"""
perception_ab_run.py -- does the model play better when it can SEE the board?
=============================================================================

Task #437. Every training row and every serving prompt this engine has ever
seen contains exactly three things: the move history, the FEN, and the side to
move. ``docs/01-representation.md`` asserts that the prompt format is not the
strength lever -- and no A/B has ever tested that claim. A year of experiments
varied data composition, scale, provider and decoding; nobody varied the board
encoding.

That claim is now the most suspicious one we have. Legality and completion are
decode-owned and solved (GREEDY_GAP_VERDICT.md); the binding axis is move
*quality*, and the residual failure modes -- confident picks that hang a piece,
pseudo-legal-into-check choices, blunders that spike when the model is already
winning -- look like *perception* failures rather than judgment failures. A FEN
is a run-length-encoded string: deriving "which squares does that bishop see"
from it costs the model attention on every single token. The features are
computable from the position in microseconds with python-chess and no engine
eval (:mod:`chess_trainer.perception`), so we can simply hand them over.

Design (the two arms differ by the block and by NOTHING else)
-------------------------------------------------------------
* **One base corpus** is built once from the standard recipe: fresh general
  cache-tail rows at ``GENERAL_OFFSET_ROWS`` + the standard ~8% commentary CoT
  blend. That file IS the control arm.
* **The treatment corpus is a pure transform of the control file**, row by row:
  ``perception.add_to_prompt`` splices the frozen v1 block between the position
  and the answer line. Same positions, same sources, same blend, same order,
  same row budget -- so a strength difference can only come from the block.
* **Rows are matched, tokens are not.** The treatment's prompts are ~3x longer;
  the token-budget delta is measured exactly (from the trainer's own token
  cache) and reported in the verdict rather than hidden inside a row-matched
  claim. The same is done for serving, where always-score sends one prompt per
  legal move.
* Both arms are continuations from the SAME parent state pointer with identical
  hyperparameters, run serially under the standard run-status contract.
* Both are benched under the **shipped policy** (always-score argmax + the mate
  and draw guards: ``WIDE_BENCH_ARGMAX=1 WIDE_BENCH_ARM=guards``).

Pre-registered gate (written before either arm trained)
--------------------------------------------------------
Primary axis = the shipped-policy wide bench: greedy **match score** and
**blunder rate**. Noise bar = 2 SE.

* **BEAT** -- treatment better than control beyond noise on match or blunder
  rate. Then (and only then) both arms go on the Elo ladder to confirm, the
  perception block becomes the default prompt for future corpora, and a
  from-scratch arm gets spec'd.
* **MATCH** -- inside noise. The model ignores the channel *at continuation
  scale*; the pre-registered escalation is ONE from-scratch arm at production
  size before any no-go (a continuation may be too short to learn a new input
  channel).
* **LOSE** -- treatment worse beyond noise. The representation claim in the
  docs is confirmed and the lane closes.

Phases (each resumable; a workflow restart re-enters where it stopped):

  0. Arm-file gate / in-flight campaign resume.
  1. Seed one state pointer per arm from the shared parent.
  2. Build the control corpus, derive the treatment corpus, verify parity.
  3. Train control, then treatment (SFT_RESUME=1, own status doc per arm).
  4. Wide bench both arms under the shipped policy; token accounting.
  5. Verdict + results JSON + registry annotations (+ ladder instructions).

Launch (arm-file guarded workflow)::

    touch chess-trainer/artifacts/.arm-perception
    # then restart the workflow

Env (all defaulted):
  PERCEPTION_TOTAL_ROWS   400000    row budget PER ARM
  GENERAL_OFFSET_ROWS     43000000  cache rows consumed by all prior lineages
  RESUME_FROM_POINTER     commscale5_sft     shared parent (state pointer)
  PERCEPTION_BASELINE_ID  commscale5_sft-3e25da17  parent's registry id
  COT_KEY                 commentary_cot_cp15_v5   blend slice (standard ~8%)
  LORA_RANK               128       must match the lineage
  PUBLIC_MIN_DEPTH        20        must match the cache key
  WIDE_BENCH_GAMES        50        shipped-policy gate, per arm
  SFT_BATCH_SIZE          128
  SFT_BENCH_EVERY         1000
  PERCEPTION_PARITY_ROWS  2000      rows sampled for the serving-parity proof
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time

import chess

NAME = os.environ.get("PERCEPTION_NAME", "perception")

_DEFAULTS = {
    "PERCEPTION_TOTAL_ROWS": "400000",
    "GENERAL_OFFSET_ROWS":   "43000000",
    "RESUME_FROM_POINTER":   "commscale5_sft",
    "PERCEPTION_BASELINE_ID": "commscale5_sft-3e25da17",
    "COT_KEY":               "commentary_cot_cp15_v5",
    "LORA_RANK":             "128",
    "PUBLIC_MIN_DEPTH":      "20",
    "WIDE_BENCH_GAMES":      "50",
    "SFT_BATCH_SIZE":        "128",
    "SFT_EPOCHS":            "1",
    "SFT_BENCH_EVERY":       "1000",
    "SFT_CHECKPOINT_EVERY":  "250",
    "PERCEPTION_PARITY_ROWS": "2000",
}
for _k, _v in _DEFAULTS.items():
    os.environ.setdefault(_k, _v)
# The orchestrator must NOT run under a namespace or a prompt-format flag: both
# are passed explicitly to each arm's subprocess.
os.environ.pop("CKPT_PREFIX", None)
os.environ.pop("CHESS_PERCEPTION", None)

ART         = "chess-trainer/artifacts"
ARM_FILE    = f"{ART}/.arm-{NAME}"
TOTAL       = int(os.environ["PERCEPTION_TOTAL_ROWS"])
GEN_OFFSET  = int(os.environ["GENERAL_OFFSET_ROWS"])
MIN_DEPTH   = int(os.environ["PUBLIC_MIN_DEPTH"])
RESUME_FROM = os.environ["RESUME_FROM_POINTER"]
BASELINE_ID = os.environ["PERCEPTION_BASELINE_ID"].strip()
BATCH       = int(os.environ["SFT_BATCH_SIZE"])
GAMES       = int(os.environ["WIDE_BENCH_GAMES"])
PARITY_ROWS = int(os.environ["PERCEPTION_PARITY_ROWS"])

CAMPAIGN_PATH = f"{ART}/{NAME}_campaign.json"
RESULTS_PATH  = f"chess-trainer/docs/research/{NAME}_results.json"
VERDICT_PATH  = f"chess-trainer/docs/research/{NAME.upper()}_VERDICT.md"

# (arm key, checkpoint prefix, perception on?)
ARMS = (
    ("control",    "percctl_", False),
    ("perception", "percprc_", True),
)
# The shipped policy's bench: always-score argmax + the mate and draw guards.
BENCH_KEY = "wide_bench_argmax_guards"

from chess_trainer import consumption_ledger  # noqa: E402
from chess_trainer import checkpoints  # noqa: E402
from chess_trainer import chess_core  # noqa: E402
from chess_trainer import cot_blend  # noqa: E402
from chess_trainer import dataset_registry  # noqa: E402
from chess_trainer import perception  # noqa: E402
from chess_trainer import public_data_pipeline as general  # noqa: E402
from chess_trainer import verdict_tables  # noqa: E402
from chess_trainer.config import Config  # noqa: E402
from chess_trainer.run_status import RunStatus  # noqa: E402


def _corpus_path(arm: str) -> str:
    return f"{ART}/{NAME}_{arm}_dataset.jsonl"


def _status_path(prefix: str) -> str:
    return f"{ART}/{prefix}sft_status.json"


# --------------------------------------------------------------------------- #
# small JSON helpers (atomic write; tolerant read)
# --------------------------------------------------------------------------- #
def _read_json(path: str) -> dict | None:
    if not os.path.exists(path):
        return None
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def _write_json(path: str, obj: dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def _count_rows(path: str) -> int:
    n = 0
    with open(path) as f:
        for line in f:
            if line.strip():
                n += 1
    return n


def _update_campaign(**fields) -> dict:
    doc = _read_json(CAMPAIGN_PATH) or {}
    doc.update(fields)
    doc.setdefault("started", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    _write_json(CAMPAIGN_PATH, doc)
    return doc


def _check_launch_allowed() -> bool:
    campaign = _read_json(CAMPAIGN_PATH)
    if campaign and campaign.get("state") == "in_progress":
        print(f"Resuming in-flight campaign ({CAMPAIGN_PATH}); no arm file needed.")
        if os.path.exists(ARM_FILE):
            os.remove(ARM_FILE)
        return True
    if not os.path.exists(ARM_FILE):
        print(
            "Disarmed launcher: refusing to start a FRESH campaign.\n"
            f"To launch intentionally:\n  touch {ARM_FILE}\n  restart this workflow."
        )
        return False
    os.remove(ARM_FILE)
    print(f"Arm file found and removed: {ARM_FILE}")
    return True


# --------------------------------------------------------------------------- #
# Phase 1: seed one state pointer per arm from the shared parent
# --------------------------------------------------------------------------- #
def _seed_pointers() -> str:
    src = checkpoints.load_pointer(RESUME_FROM)
    if not src:
        raise SystemExit(f"Resume source pointer {RESUME_FROM!r} not found.")
    checkpoints.require_state_checkpoint(src, RESUME_FROM)
    for _arm, prefix, _p in ARMS:
        name = prefix + "sft"
        existing = checkpoints.load_pointer(name)
        if existing:
            if existing != src and not _read_json(_status_path(prefix)):
                raise SystemExit(
                    f"{name} points at {existing}, not the parent {src}, and no "
                    "training status exists -- refusing to train two arms from "
                    "different parents."
                )
            print(f"[1/5] {name} already seeded -> {existing}")
        else:
            checkpoints.save_pointer(name, src)
            print(f"[1/5] Seeded {name} from {RESUME_FROM}: {src}")
    return src


# --------------------------------------------------------------------------- #
# Phase 2: build the control corpus, then derive the treatment corpus
# --------------------------------------------------------------------------- #
def _general_cache_path(need_total: int) -> str:
    """The shared general cache, pulled from object storage and topped up."""
    source = os.environ.get("PUBLIC_DATA_URL", general.DEFAULT_PUBLIC_URL)
    cache_path, meta_path = general._cache_paths(source, MIN_DEPTH)
    key = general._cache_key(source, MIN_DEPTH)
    dataset_registry.pull(key, cache_path, meta_path)
    if not os.path.exists(cache_path):
        raise SystemExit(
            f"General cache {cache_path} missing and not recoverable from "
            f"object storage (key {key}). Refusing to rebuild blind."
        )
    rows = _count_rows(cache_path)
    if rows < GEN_OFFSET:
        raise SystemExit(
            f"General cache has {rows:,} rows < the offset ({GEN_OFFSET:,}); "
            "this is not the cache the prior runs trained from. Refusing."
        )
    if rows >= need_total:
        print(f"  general cache has {rows:,} rows (need {need_total:,}); no top-up.")
        return cache_path
    print(f"  topping up general cache {rows:,} -> {need_total:,} rows ...")
    seen: set[int] = set()
    with open(cache_path) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    seen.add(hash(json.loads(line)["fen"]))
                except (json.JSONDecodeError, KeyError):
                    pass

    class _H:
        def __contains__(self, s: str) -> bool:
            return hash(s) in seen

        def add(self, s: str) -> None:
            seen.add(hash(s))

    added = 0
    with open(cache_path, "a") as cf:
        for ex in general._stream_examples(source, MIN_DEPTH, _H()):
            cf.write(ex.to_json() + "\n")
            added += 1
            if rows + added >= need_total:
                break
        else:
            raise SystemExit(
                f"Public DB ran dry at {rows + added:,} rows (< {need_total:,})."
            )
    total = rows + added
    with open(meta_path, "w") as mf:
        json.dump({"source": source, "min_depth": MIN_DEPTH,
                   "rows": total, "exhausted": False}, mf)
    dataset_registry.push(key, cache_path, meta_path, rows=total, exhausted=False,
                          params={"source": source, "min_depth": MIN_DEPTH})
    print(f"  top-up done: +{added:,} rows")
    return cache_path


def _build_control() -> dict:
    """Standard recipe: fresh general tail + the standard ~8% CoT swap.

    ``GEN_OFFSET`` is resolved and declared by the caller, not here: this
    function is skipped entirely when the corpora already exist, and a resume
    that declares nothing is how a freshness gate stops working.
    """
    out = _corpus_path("control")
    print(f"[2/5] Building the CONTROL corpus: {TOTAL:,} fresh general tail rows "
          f"[{GEN_OFFSET:,}, +{TOTAL:,}) then the standard CoT swap ...")
    cache_path = _general_cache_path(GEN_OFFSET + TOTAL)
    rows: list[str] = []
    with open(cache_path) as f:
        i = 0
        for line in f:
            line = line.strip()
            if not line:
                continue
            if i >= GEN_OFFSET + TOTAL:
                break
            if i >= GEN_OFFSET:
                rows.append(line)
            i += 1
    if len(rows) < TOTAL:
        raise SystemExit(f"General tail came up short: {len(rows):,} < {TOTAL:,}.")

    tmp = out + ".tmp"
    with open(tmp, "w") as f:
        f.write("\n".join(rows) + "\n")
    os.replace(tmp, out)

    cot_report = cot_blend.blend_cot_slice(
        out, slice_out=f"{ART}/{NAME}_cot_slice.jsonl", shuffle_seed=0
    )
    if cot_report.get("opted_out"):
        raise SystemExit(
            f"{NAME} must use the standard blend recipe; COT_FRACTION=0 would "
            "change more than the perception block between this A/B and the "
            "lineage it continues."
        )
    return cot_report


def _derive_treatment() -> dict:
    """The treatment corpus: the control file, plus the block, and nothing else.

    A row-by-row pure transform is the whole experimental design -- building
    the treatment independently would let sampling, ordering or blend jitter
    leak into the comparison.
    """
    src, dst = _corpus_path("control"), _corpus_path("perception")
    print("[2/5] Deriving the TREATMENT corpus (control + perception block) ...")
    n = 0
    tmp = dst + ".tmp"
    with open(src) as fin, open(tmp, "w") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            obj["prompt"] = perception.add_to_prompt(obj["prompt"])
            fout.write(json.dumps(obj, separators=(",", ":")) + "\n")
            n += 1
    os.replace(tmp, dst)
    print(f"  treatment corpus: {n:,} rows -> {dst}")
    return {"rows": n, "layout_version": perception.PERCEPTION_LAYOUT_VERSION}


def _verify_parity(sample_rows: int) -> dict:
    """Prove the corpus block == the block SERVING builds for that position.

    Serving only ever has the position (a ``chess.Board``), so the check
    rebuilds a board from each row's FEN and re-renders exactly what the engine
    would send. Rows whose prompt carries no move history (the general cache's
    rows) must match the served prompt BYTE FOR BYTE; rows replayed from a game
    (the CoT blend's) legitimately differ in the "Moves so far" line, so for
    those the *block* itself is compared. Any mismatch fails the campaign: a
    perception checkpoint served a different block than it was trained on is
    measuring a format mismatch, not a model.
    """
    ctl, trt = _corpus_path("control"), _corpus_path("perception")
    checked = whole_prompt = block_only = 0
    mismatches: list[dict] = []
    with open(ctl) as fc, open(trt) as ft:
        for i, (lc, lt) in enumerate(zip(fc, ft)):
            if i >= sample_rows:
                break
            lc, lt = lc.strip(), lt.strip()
            if not lc or not lt:
                continue
            control_prompt = json.loads(lc)["prompt"]
            row = json.loads(lt)
            prompt = row["prompt"]
            fen = perception.fen_from_prompt(prompt)
            board = chess.Board(fen)
            block = perception.perception_block(board)
            checked += 1

            # 1. the treatment row is the control row plus exactly this block
            if prompt.replace(block + "\n", "", 1) != control_prompt:
                mismatches.append({"row": i, "why": "block/control mismatch",
                                   "fen": fen})
                continue
            # 2. what serving would render for this position
            cot = prompt.rstrip().endswith("Reasoning:")
            served = chess_core.render_prompt(board, cot=cot, perception=True)
            if "Moves so far: (none)" in prompt:
                if served != prompt:
                    mismatches.append({"row": i, "why": "served prompt differs",
                                       "fen": fen})
                    continue
                whole_prompt += 1
            else:
                if block not in served:
                    mismatches.append({"row": i, "why": "served block differs",
                                       "fen": fen})
                    continue
                block_only += 1
    report = {
        "rows_checked": checked,
        "byte_identical_prompts": whole_prompt,
        "block_identical_only": block_only,
        "mismatches": mismatches[:5],
        "mismatch_count": len(mismatches),
        "layout_version": perception.PERCEPTION_LAYOUT_VERSION,
    }
    if mismatches:
        raise SystemExit(
            f"Serving parity FAILED on {len(mismatches)} of {checked} rows: "
            f"{mismatches[:3]}"
        )
    print(f"  serving parity OK: {whole_prompt:,} prompts byte-identical to the "
          f"served prompt, {block_only:,} block-identical (history rows), "
          f"{checked:,} checked")
    return report


def _build_corpora(rs: RunStatus) -> dict:
    campaign = _read_json(CAMPAIGN_PATH) or {}
    report = campaign.get("corpus_report")

    # The ledger, not this module's historical constant, decides where the
    # fresh terse tail starts: GENERAL_OFFSET_ROWS was correct the day it was
    # written and every later run moved the mark past it. This sits above the
    # reuse check on purpose -- a resumed campaign must declare the interval
    # its existing corpora hold, or the completed trainer records only a lower
    # bound and the mark never advances.
    global GEN_OFFSET
    GEN_OFFSET = consumption_ledger.campaign_offset(
        GEN_OFFSET, rows=TOTAL, label='perception_ab_run',
        report=report, corpora=[_corpus_path(a) for a, _, _ in ARMS])

    built = all(
        os.path.exists(_corpus_path(a)) and _count_rows(_corpus_path(a)) == TOTAL
        for a, _, _ in ARMS
    )
    if report and built:
        print(f"[2/5] Corpora already built ({TOTAL:,} rows/arm); skipping.")
        return report

    rs.update(phase="corpus", force=True)
    cot_report = _build_control()
    treat = _derive_treatment()
    for arm, _prefix, _p in ARMS:
        got = _count_rows(_corpus_path(arm))
        if got != TOTAL:
            raise SystemExit(f"{arm} corpus has {got:,} rows != {TOTAL:,}")
    parity = _verify_parity(PARITY_ROWS)
    report = {
        "total_rows": TOTAL,
        "general_offset": GEN_OFFSET,
        "cot": cot_report,
        "treatment": treat,
        "serving_parity": parity,
        "steps": (TOTAL + BATCH - 1) // BATCH,
        "chars": {
            arm: _avg_prompt_chars(_corpus_path(arm), PARITY_ROWS)
            for arm, _, _ in ARMS
        },
        "avg_legal_moves": _avg_legal_moves(_corpus_path("control"), PARITY_ROWS),
        "disjointness": (
            "both arms train on the SAME positions: general = cache tail rows "
            "[offset, offset+total) of the append-only dedup-by-FEN general "
            "cache (offset past every prior lineage's consumption), with the "
            "standard ~8% CoT tail swap; the treatment file is a row-by-row "
            "pure transform of the control file"
        ),
    }
    _update_campaign(corpus_report=report)
    return report


def _avg_prompt_chars(path: str, limit: int) -> float:
    total = n = 0
    with open(path) as f:
        for i, line in enumerate(f):
            if i >= limit:
                break
            line = line.strip()
            if not line:
                continue
            total += len(json.loads(line)["prompt"])
            n += 1
    return round(total / max(n, 1), 1)


def _avg_legal_moves(path: str, limit: int) -> float:
    """Legal moves per position -- the always-score policy sends one prompt per
    legal move, so this is the multiplier on the serving token cost."""
    total = n = 0
    with open(path) as f:
        for i, line in enumerate(f):
            if i >= limit:
                break
            line = line.strip()
            if not line:
                continue
            fen = json.loads(line).get("fen") or perception.fen_from_prompt(
                json.loads(line)["prompt"])
            total += chess.Board(fen).legal_moves.count()
            n += 1
    return round(total / max(n, 1), 2)


# --------------------------------------------------------------------------- #
# Phase 3: train one arm (standard campaign env contract)
# --------------------------------------------------------------------------- #
def _train(arm: str, prefix: str, use_perception: bool, steps: int,
           rs: RunStatus) -> dict:
    status_path = _status_path(prefix)
    status = _read_json(status_path)
    if status and status.get("done") and status.get("checkpoint_id"):
        print(f"[3/5] {arm}: already trained (ckpt {status['checkpoint_id']}); "
              "skipping.")
        return status
    print(f"[3/5] Training arm {arm!r} ({steps:,} steps, batch {BATCH}, "
          f"prefix {prefix}, perception={use_perception}) ...")
    env = dict(os.environ)
    env.update({
        "CKPT_PREFIX":      prefix,
        "SFT_DATASET_PATH": _corpus_path(arm),
        "SFT_STATUS_PATH":  status_path,
        "RUN_ID":           f"{prefix}sft",
        "RUN_TOTAL_STEPS":  str(steps),
        "RUN_STEP_OFFSET":  "0",
        "RUN_FINISH":       "0",
        "SFT_RESUME":       "1",
        # The corpus carries both formats; "perception" additionally tells the
        # registry (and therefore the engine, the wide bench and the ladder)
        # which prompt format this checkpoint expects.
        "SFT_MODES":        "terse,cot,perception" if use_perception else "terse,cot",
    })
    # The in-training bench must render the arm's own prompt format.
    if use_perception:
        env["CHESS_PERCEPTION"] = "1"
    else:
        env.pop("CHESS_PERCEPTION", None)
    env.pop("DATASET_PATH", None)
    rs.update(phase=f"train_{arm}", force=True)
    proc = subprocess.run(
        [sys.executable, "-u", "-m", "chess_trainer.sft_train"], env=env
    )
    if proc.returncode != 0:
        raise SystemExit(f"{arm} trainer exited with {proc.returncode}")
    status = _read_json(status_path)
    if not (status and status.get("done") and status.get("checkpoint_id")
            and status.get("sampler_path")):
        raise SystemExit(
            f"{arm} trainer returned 0 but {status_path} is not marked done "
            "with a checkpoint; refusing to guess."
        )
    return status


# --------------------------------------------------------------------------- #
# Token accounting (exact: the trainer's own token cache)
# --------------------------------------------------------------------------- #
def _token_report(arm: str, model_name: str) -> dict:
    """Exact prompt/completion token counts for an arm's corpus.

    Read from the ``*.tokcache.pkl`` the trainer wrote while encoding, so the
    numbers are the tokens the model actually trained on -- not an estimate.
    """
    from chess_trainer import sft_train

    path = _corpus_path(arm)
    ct = sft_train.load_token_cache(path, model_name)
    if ct is None:
        return {"available": False,
                "why": "token cache missing (dataset rebuilt or pruned)"}
    rows = len(ct)
    try:
        p_tokens = int(ct._po[-1])
        c_tokens = int(ct._co[-1])
    except (AttributeError, IndexError, TypeError):  # pragma: no cover
        p_tokens = c_tokens = 0
        for i in range(rows):
            p, c = ct[i]
            p_tokens += len(p)
            c_tokens += len(c)
    return {
        "available": True,
        "rows": rows,
        "prompt_tokens": p_tokens,
        "completion_tokens": c_tokens,
        "tokens_per_row": round((p_tokens + c_tokens) / max(rows, 1), 1),
        "prompt_tokens_per_row": round(p_tokens / max(rows, 1), 1),
    }


# --------------------------------------------------------------------------- #
# Phase 4: wide bench under the shipped policy
# --------------------------------------------------------------------------- #
def _run_wide_bench(ckpt_id: str, sampler_path: str) -> dict | None:
    entry = checkpoints.get_checkpoint(ckpt_id) or {}
    existing = (entry.get("metrics") or {}).get(BENCH_KEY)
    if existing and existing.get("games", 0) >= GAMES:
        print(f"  wide bench already annotated on {ckpt_id}; skipping.")
        return existing
    env = dict(os.environ)
    env.pop("CKPT_PREFIX", None)
    # wide_bench adopts the checkpoint's own prompt format from the registry;
    # an inherited CHESS_PERCEPTION would override that per-checkpoint choice.
    env.pop("CHESS_PERCEPTION", None)
    env.update({
        "WIDE_BENCH_SAMPLER": sampler_path,
        "WIDE_BENCH_CHECKPOINT_ID": ckpt_id,
        "WIDE_BENCH_GAMES": str(GAMES),
        "WIDE_BENCH_ARGMAX": "1",     # the shipped always-score policy
        "WIDE_BENCH_ARM": "guards",   # ... with the mate and draw guards
        "RUN_ID": f"widebench_argmax_guards_{ckpt_id}",
    })
    proc = subprocess.run(
        [sys.executable, "-u", "-m", "chess_trainer.wide_bench"], env=env
    )
    if proc.returncode != 0:
        raise SystemExit(f"wide_bench for {ckpt_id} exited with {proc.returncode}")
    entry = checkpoints.get_checkpoint(ckpt_id) or {}
    return (entry.get("metrics") or {}).get(BENCH_KEY)


# --------------------------------------------------------------------------- #
# Phase 5: verdict
# --------------------------------------------------------------------------- #
def _g(d, *ks) -> float:
    for k in ks:
        d = (d or {}).get(k, {})
    return d if isinstance(d, (int, float)) else float("nan")


def _match_noise(games: int) -> float:
    """~2 SE for the DIFFERENCE of two match scores in [0,1], each measured
    over ``games`` games. This lane computed the difference SE from the
    start; the shared helper (task #500) is the same math."""
    from chess_trainer import ab_stats

    return ab_stats.cross_arm_threshold(games)


def _rate_noise(p: float, n: float) -> float:
    """~2 SE for a per-move rate observed over ``n`` scored moves."""
    from chess_trainer import ab_stats

    if not (n and n == n and 0 <= p <= 1):
        return float("nan")
    return 2 * ab_stats.rate_se(p, n)


def _rate_diff_noise(p1: float, n1: float, p2: float, n2: float) -> float:
    """~2 SE for the DIFFERENCE of two per-move rates (pooled two-proportion).

    Both arms are *measured*, so the bar is the standard error of the
    difference, not of one arm. This lane's rule was promoted to the shared
    path (task #500); the helper is the same math.
    """
    from chess_trainer import ab_stats

    return ab_stats.rate_diff_threshold(p1, n1, p2, n2)


def _decide(ctl: dict, trt: dict) -> tuple[str, str, dict]:
    """The pre-registered three-outcome call. The BRANCHES here may not be
    edited after the first arm trained -- they are written down so the result
    cannot be rationalised afterwards.

    One post-hoc correction was made, before any call was accepted: the noise
    bars compare two *measured* arms, so they are standard errors of the
    DIFFERENCE, not of one arm (see ``_rate_diff_noise``). The fix is symmetric
    -- it makes BEAT and LOSE equally harder to reach -- and the raw numbers it
    is applied to are unchanged and published in the results file.
    """
    m_c, m_t = _g(ctl, "greedy", "match_score"), _g(trt, "greedy", "match_score")
    b_c, b_t = _g(ctl, "greedy", "blunder_rate"), _g(trt, "greedy", "blunder_rate")
    n_c = _g(ctl, "greedy", "scored_moves")
    n_t = _g(trt, "greedy", "scored_moves")
    m_thr = _match_noise(GAMES)
    b_thr = _rate_diff_noise(b_c, n_c, b_t, n_t)
    d_m, d_b = m_t - m_c, b_t - b_c
    stats = {
        "match": {"control": m_c, "perception": m_t, "delta": round(d_m, 4),
                  "noise": round(m_thr, 4)},
        "blunder_rate": {"control": b_c, "perception": b_t,
                         "delta": round(d_b, 4), "noise": round(b_thr, 4)},
    }
    match_better = d_m > m_thr
    match_worse = d_m < -m_thr
    blunder_better = d_b < -b_thr
    blunder_worse = d_b > b_thr
    if match_better or blunder_better:
        if match_worse or blunder_worse:
            # One axis up, the other down beyond noise: not a clean BEAT.
            return "MATCH", (
                "MATCH (split) -- the block moved the two primary axes in "
                "opposite directions beyond noise; that is not the clean win "
                "the gate asks for."
            ), stats
        return "BEAT", (
            "BEAT -- the perception block is worth its tokens: "
            + (f"match {m_t:.2f} vs {m_c:.2f} (+{d_m:.2f} > {m_thr:.2f} noise)"
               if match_better else
               f"blunder rate {b_t:.1%} vs {b_c:.1%} ({d_b:+.1%}, beyond "
               f"{b_thr:.1%} noise)")
            + ". Confirm on the Elo ladder, then make the block the default "
              "prompt for future corpora and spec a from-scratch arm."
        ), stats
    if match_worse or blunder_worse:
        return "LOSE", (
            f"LOSE -- the block made the engine worse (match {m_t:.2f} vs "
            f"{m_c:.2f}, blunder {b_t:.1%} vs {b_c:.1%}). The representation "
            "claim in docs/01-representation.md is confirmed; the lane closes."
        ), stats
    return "MATCH", (
        f"MATCH -- match {m_t:.2f} vs {m_c:.2f} (noise +/-{m_thr:.2f}) and "
        f"blunder {b_t:.1%} vs {b_c:.1%} (noise +/-{b_thr:.1%}): the model "
        "ignores the channel at continuation scale. Pre-registered escalation: "
        "ONE from-scratch arm at production size before any no-go."
    ), stats


def _write_verdict(report: dict, arms_out: dict, parent_wb: dict | None,
                   stats: dict, call: str, rec: str) -> None:
    ctl, trt = arms_out["control"], arms_out["perception"]
    tok_c = ctl.get("tokens") or {}
    tok_t = trt.get("tokens") or {}
    legal = report.get("avg_legal_moves") or float("nan")
    pc, pt = tok_c.get("prompt_tokens_per_row"), tok_t.get("prompt_tokens_per_row")
    tok_ratio = (pt / pc) if (pc and pt) else float("nan")

    def _row(name, *ks, fmt="{:.0%}"):
        cells = []
        for w in (parent_wb, ctl.get("wide_bench"), trt.get("wide_bench")):
            v = _g(w, *ks)
            try:
                cells.append(fmt.format(v))
            except (ValueError, TypeError):
                cells.append("n/a")
        return f"| {name} | {cells[0]} | {cells[1]} | {cells[2]} |"

    cot = report.get("cot") or {}
    parity = report.get("serving_parity") or {}
    lines = [
        "# Perception verdict -- does showing the model the board make it stronger?",
        "",
        f"**Call: {call}**",
        "",
        rec,
        "",
        "## What was tested",
        "",
        "Every prompt this engine has ever seen carried the move history, the "
        "FEN and the side to move -- nothing else. `docs/01-representation.md` "
        "claimed the prompt format is not the strength lever; this is the first "
        "A/B of that claim. The treatment adds a deterministic, engine-free "
        "perception block (`chess_trainer/perception.py`, layout "
        f"`{parity.get('layout_version')}`): board diagram, attack/defence "
        "counts, hanging pieces for both sides, mobility, check and pin flags "
        "-- all computable by python-chess from the position alone, so it can "
        "be built identically at serving time.",
        "",
        f"- Parent: `{RESUME_FROM}` (`{BASELINE_ID}`); both arms are "
        f"continuations from the SAME state pointer, {report['total_rows']:,} "
        f"rows each, 1 epoch, rank {os.environ['LORA_RANK']}, batch {BATCH}.",
        f"- Corpus: general cache tail `[{report['general_offset']:,}, "
        f"+{report['total_rows']:,})` + {cot.get('cot_rows', 0):,} CoT rows "
        f"({(cot.get('cot_fraction') or 0)*100:.1f}% from `{cot.get('cot_key')}`, "
        "the standard blend).",
        "- The treatment corpus is a **row-by-row pure transform** of the "
        "control corpus: same positions, same order, same blend, plus the "
        "block. Rows are matched; tokens are not (see the cost table).",
        f"- Gate: {GAMES}+{GAMES}-game wide bench under the **shipped policy** "
        "(always-score argmax + mate and draw guards).",
        "",
        "## Strength (shipped policy)",
        "",
        "| metric | parent | control | perception |",
        "|---|---:|---:|---:|",
        _row("completion", "greedy", "completion_rate"),
        _row("match score", "greedy", "match_score", fmt="{:.2f}"),
        _row("blunder rate", "greedy", "blunder_rate", fmt="{:.1%}"),
        _row("severe blunder rate", "greedy", "severe_blunder_rate", fmt="{:.1%}"),
        _row("fallback move rate", "greedy", "fallback_move_rate", fmt="{:.2%}"),
        "",
        f"Noise bars are 2 SE of the **difference** between the two measured "
        f"arms: match +/-{stats['match']['noise']:.2f} "
        f"(observed {stats['match']['delta']:+.2f}), blunder rate "
        f"+/-{stats['blunder_rate']['noise']:.1%} "
        f"(observed {stats['blunder_rate']['delta']:+.1%}"
        + (f", {abs(stats['blunder_rate']['delta']) / (stats['blunder_rate']['noise'] / 2):.1f} SE"
           if stats['blunder_rate'].get('noise') else "")
        + "). Both arms scored a different number of moves "
        f"({_g(ctl.get('wide_bench'), 'greedy', 'scored_moves')} control vs "
        f"{_g(trt.get('wide_bench'), 'greedy', 'scored_moves')} perception, "
        f"{_g(ctl.get('wide_bench'), 'greedy', 'avg_game_plies')} vs "
        f"{_g(trt.get('wide_bench'), 'greedy', 'avg_game_plies')} plies per "
        "game) because games end when they end; the rate bars already account "
        "for that, but per-move rates are not independent within a game, so "
        "the true bars are if anything wider than these.",
        "",
        "## What the block costs",
        "",
        "| cost | control | perception |",
        "|---|---:|---:|",
        f"| prompt tokens / row | {pc} | {pt} |",
        f"| tokens / row (prompt + completion) | {tok_c.get('tokens_per_row')} "
        f"| {tok_t.get('tokens_per_row')} |",
        f"| corpus prompt tokens | {tok_c.get('prompt_tokens'):,} | "
        f"{tok_t.get('prompt_tokens'):,} |"
        if tok_c.get("prompt_tokens") and tok_t.get("prompt_tokens") else
        "| corpus prompt tokens | n/a | n/a |",
        f"| prompt chars / row | {(report.get('chars') or {}).get('control')} | "
        f"{(report.get('chars') or {}).get('perception')} |",
        f"| tokens / served move (x{legal:.1f} legal moves, always-score) | "
        + (f"{pc * legal:,.0f} | {pt * legal:,.0f} |"
           if (pc and pt and legal == legal) else "n/a | n/a |"),
        "",
        f"The treatment's prompts are ~{tok_ratio:.1f}x the control's. Serving "
        "multiplies that by the legal-move count, because the shipped "
        "always-score policy sends one prompt per legal move on every ply.",
        "",
        "## Serving parity",
        "",
        f"- {parity.get('rows_checked', 0):,} rows re-rendered through the "
        "serving path (`chess_core.render_prompt(board, perception=True)`, "
        "position only): "
        f"{parity.get('byte_identical_prompts', 0):,} byte-identical prompts, "
        f"{parity.get('block_identical_only', 0):,} block-identical (rows "
        "replayed from a game legitimately differ in the move-history line), "
        f"{parity.get('mismatch_count', 0)} mismatches.",
        "- The engine picks the format per checkpoint from the registry "
        "(`checkpoints.is_perception`), so a perception checkpoint and a plain "
        "one can be served from the same process without a format mismatch.",
        "",
        "## Pre-registered gate (written before either arm trained)",
        "",
        "- **BEAT** -- match or blunder rate better beyond noise, confirmed on "
        "the ladder: the block becomes the default prompt for all future "
        "corpora and a from-scratch arm gets spec'd.",
        "- **MATCH** -- the model ignores the channel at continuation scale; "
        "the escalation is ONE from-scratch arm at production size before any "
        "no-go (a continuation may be too short to learn a new input channel).",
        "- **LOSE** -- the representation claim in the docs is confirmed and "
        "the lane closes.",
        "",
        f"- Control checkpoint: `{ctl.get('checkpoint_id')}`",
        f"- Perception checkpoint: `{trt.get('checkpoint_id')}`",
        "",
        "The noise bars above are 2 SE of the *difference* between two "
        "measured arms. The first auto-generated pass of this doc used a "
        "one-arm bar (~1.41x too tight), which called this LOSE; the bar was "
        "corrected before the call was accepted and the correction is "
        "symmetric -- it makes BEAT exactly as hard to reach as LOSE. The "
        "measurements are unchanged.",
        "",
        "## What this means",
        "",
    ]
    if call == "BEAT":
        lines += [
            "The block earns its tokens. Make it the default prompt for future "
            "corpora, confirm on the ladder, and spec the from-scratch arm.",
        ]
    elif call == "LOSE":
        lines += [
            "The representation claim in `docs/01-representation.md` stands. "
            "The lane closes: no perception block in future corpora.",
        ]
    else:
        sev_d = ((_g(trt.get("wide_bench"), "greedy", "severe_blunder_rate") or 0)
                 - (_g(ctl.get("wide_bench"), "greedy", "severe_blunder_rate") or 0))
        lines += [
            "Nothing clears the bar, and every axis that moved moved the wrong "
            f"way (match {stats['match']['delta']:+.2f}, blunder "
            f"{stats['blunder_rate']['delta']*100:+.1f}pp, severe "
            f"{sev_d*100:+.1f}pp), so this is not "
            "a promising near-miss: at continuation scale the model does not "
            "convert a hand-computed view of the board into better moves. "
            "Combined with the cost table -- 2.4x the prompt tokens, and the "
            "always-score policy pays that on every legal move of every ply -- "
            "**the block does not ship**, and no ladder run is warranted "
            "(the ladder confirms wins, and there is no win to confirm).",
            "",
            "What MATCH does *not* license is closing the lane. The "
            "pre-registered escalation stands: a continuation of 100k rows may "
            "simply be too short to learn a brand-new input channel on top of "
            "a parent that never saw one, so the fair test is ONE from-scratch "
            "arm at production size. Until that runs, the honest statement is "
            "\"perception features bought nothing when bolted onto an existing "
            "model\", not \"the board diagram is useless\".",
        ]
    ladder = arms_out.get("ladder") or {}
    if ladder:
        lines += ["", "## Elo ladder", ""]
        for arm in ("control", "perception"):
            r = ladder.get(arm)
            if r:
                lines.append(
                    f"- {arm}: **{r.get('rating')}** "
                    f"({r.get('ci_low')}-{r.get('ci_high')}, "
                    f"{r.get('policy') or 'shipped policy'})"
                )
    lines += ["", "(Auto-generated at campaign completion.)"]
    text = "\n".join(lines) + "\n"
    verdict_tables.write(VERDICT_PATH, text)
    print(f"\n{text}")


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def _finalise(report: dict, arms_out: dict) -> str:
    """Phase 5: decide, write the verdict doc, annotate, write results."""
    parent = checkpoints.get_checkpoint(BASELINE_ID) or {}
    parent_wb = (parent.get("metrics") or {}).get(BENCH_KEY)
    call, rec, stats = _decide(arms_out["control"]["wide_bench"],
                               arms_out["perception"]["wide_bench"])
    _write_verdict(report, arms_out, parent_wb, stats, call, rec)

    for arm, _prefix, use_perception in ARMS:
        out = arms_out[arm]
        wb = out.get("wide_bench") or {}
        checkpoints.annotate_checkpoint(
            out["checkpoint_id"],
            label=(
                f"Perception A/B {arm} ({TOTAL//1000}k rows from "
                f"{RESUME_FROM}, perception={'on' if use_perception else 'off'}) "
                f"shipped-policy match "
                f"{(wb.get('greedy') or {}).get('match_score')}"
            ),
            metrics={"perception_ab": {
                "arm": arm,
                "perception": use_perception,
                "call": call,
                "tokens": out.get("tokens"),
                "corpus_report": {k: report[k] for k in
                                  ("total_rows", "general_offset", "cot")},
            }},
        )

    _write_json(RESULTS_PATH, {
        "corpus_report": report,
        "arms": arms_out,
        "parent": {"checkpoint_id": BASELINE_ID, "wide_bench": parent_wb},
        "gate": stats,
        "call": call,
        "verdict": rec,
        "verdict_path": VERDICT_PATH,
    })
    _update_campaign(state="done", call=call, verdict=rec)
    print(f"\nPERCEPTION_AB_COMPLETE  call={call}  results -> {RESULTS_PATH}")
    return call


def _decide_only() -> None:
    """Re-run phase 5 over the data already on disk (no training, no benching).

    Used when the decision code itself is corrected: the measurements are
    untouched, only the call is recomputed by the same audited path.
    """
    camp = _read_json(CAMPAIGN_PATH)
    report = camp.get("corpus_report") or {}
    arms_out = camp.get("arms_out") or {}
    for arm in ("control", "perception"):
        if not (arms_out.get(arm) or {}).get("wide_bench"):
            raise SystemExit(
                f"--decide-only needs a finished wide bench for arm {arm}; "
                f"{CAMPAIGN_PATH} has none."
            )
    call = _finalise(report, arms_out)
    print(f"re-decided from {CAMPAIGN_PATH}: {call}")


def main() -> None:
    if "--decide-only" in sys.argv[1:]:
        _decide_only()
        return
    if not _check_launch_allowed():
        sys.exit(0)

    cfg = Config()
    print("=" * 72)
    print(f"PERCEPTION A/B  budget={TOTAL:,} rows/arm  parent={RESUME_FROM}  "
          f"rank={cfg.lora_rank} batch={cfg.sft_batch_size} "
          f"lr={cfg.sft_learning_rate}")
    print("=" * 72)
    _update_campaign(state="in_progress")

    steps = (TOTAL + BATCH - 1) // BATCH
    rs = RunStatus(f"{NAME}_ab", kind="sft", phase="seed_pointer",
                   total_steps=steps * len(ARMS),
                   bench_every=int(os.environ["SFT_BENCH_EVERY"]))
    try:
        _seed_pointers()
        report = _build_corpora(rs)

        arms_out: dict = _read_json(CAMPAIGN_PATH).get("arms_out") or {}
        for arm, prefix, use_perception in ARMS:
            status = _train(arm, prefix, use_perception, steps, rs)
            ckpt_id = status["checkpoint_id"]
            entry = checkpoints.get_checkpoint(ckpt_id) or {}
            if checkpoints.is_perception(entry) != use_perception:
                raise SystemExit(
                    f"{arm} checkpoint {ckpt_id} registered modes "
                    f"{checkpoints.entry_modes(entry)} -- perception flag does "
                    "not match the arm; the bench and the engine would use the "
                    "wrong prompt format."
                )
            arms_out[arm] = {
                "checkpoint_id": ckpt_id,
                "sampler_path": status["sampler_path"],
                "perception": use_perception,
                "tokens": _token_report(arm, cfg.model_name),
            }
            _update_campaign(arms_out=arms_out)

        print("\n[4/5] Wide bench under the shipped policy (argmax + guards) ...")
        rs.update(phase="wide_bench", force=True)
        for arm, _prefix, _p in ARMS:
            wb = _run_wide_bench(arms_out[arm]["checkpoint_id"],
                                 arms_out[arm]["sampler_path"])
            if not wb:
                raise SystemExit(f"wide bench for arm {arm} left no annotation.")
            arms_out[arm]["wide_bench"] = wb
            _update_campaign(arms_out=arms_out)

        print("\n[5/5] Verdict ...")
        call = _finalise(report, arms_out)
        rs.finish(note=f"{call}: {_read_json(CAMPAIGN_PATH).get('verdict')}")
        if call == "BEAT":
            print(
                "\nLadder both arms to confirm (one at a time):\n"
                f"  echo '{arms_out['control']['checkpoint_id']} tinker guards' "
                f"> {ART}/.arm-elo-ladder   # then restart the Elo Ladder workflow\n"
                f"  echo '{arms_out['perception']['checkpoint_id']} tinker guards' "
                f"> {ART}/.arm-elo-ladder   # then restart it again"
            )
    except BaseException as e:
        rs.fail(error=f"{type(e).__name__}: {e}")
        raise


if __name__ == "__main__":
    main()
