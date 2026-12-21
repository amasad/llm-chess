"""
fw4b_run.py -- full-weight SFT of Qwen3-4B on Fireworks (task: remove the rank cap)
===================================================================================

Every SFT run so far has been LoRA rank-capped (Tinker LoRA rank<=128; River
rank-32, where dose-effect decay showed up). Fireworks' managed fine-tuning
supports FULL-PARAMETER SFT directly on catalog ``qwen3-4b`` (``loraRank: 0``;
no HF upload needed). This campaign runs a full-weight SFT on the exact
production corpus slice the current leader trained on -- a small-scale test of
the ChessLLM pure-SFT-at-scale result: does removing the rank cap change the
legality/completion curve at matched data?

Matched-data design
-------------------
The corpus is byte-identical to the ``commscale5`` leader's: the same general
cache tail rows ``[GENERAL_OFFSET_ROWS, +TOTAL)`` with the same standard ~8%
CoT blend (``COT_KEY``, ``shuffle_seed=0``). Same data, different training
regime (full-param 4B on Fireworks vs LoRA rank-128 8B on Tinker). The base
model necessarily differs (4.4B is the smallest full-param-tunable catalog
option); the verdict must caveat that.

Mid-run checkpoints
-------------------
Fireworks managed jobs emit only a final model, and (verified live 2026-08-01)
managed FULL-PARAM outputs are NOT re-tunable ("model is not tunable for
supervised full-parameter fine-tuning") while ``warmStartFrom`` only accepts
PEFT adapters -- so sequential chunk-chaining is impossible for full-param.
Instead the campaign runs INDEPENDENT PREFIX JOBS from the catalog base: one
job per entry in ``FW4B_PREFIXES`` (comma-separated row counts), each training
on rows ``[0, prefix)`` of the shuffled corpus. Smaller prefixes are the
mid-epoch points on the data-scale curve; the largest is the final model. All
prefix models are recorded in the campaign doc and the registry annotation.

Phases (each resumable; campaign doc mirrors prodmix_run):

  0. Arm-file gate / in-flight campaign resume (``.arm-fw4b``).
  1. Build the blended corpus (cache-tail pull + cot_blend standard swap).
  2. Per-chunk: convert shard to Fireworks chat JSONL, upload, launch the
     full-param job (``loraRank: 0``, LR ~10x below LoRA norms), poll to
     completion. Job names are persisted BEFORE polling so a reboot
     re-attaches instead of relaunching.
  3. Deploy the final model (scale-to-zero after READY), register it in the
     checkpoint registry (never touching ``default``).
  4. Standard 50+50 wide bench + verdict markdown vs the LoRA leader at
     matched data. If the final chunk underperforms the baseline, the
     mid-epoch chunk model is deployed/benched too (mid-epoch-peak check).

Launch (arm-file guarded workflow "FW4B Full SFT")::

    touch chess-trainer/artifacts/.arm-fw4b
    # then restart the workflow

Env (all defaulted):
  FW4B_TOTAL_ROWS      2000000    fixed row budget (3M dataset cap respected)
  GENERAL_OFFSET_ROWS  36920000   commscale5's slice start (matched data)
  COT_KEY              commentary_cot_cp15_v5 (commscale5's blend source)
  FW4B_PREFIXES        500000,2000000   independent prefix jobs (mid + final)
  FW4B_BASE_MODEL      accounts/fireworks/models/qwen3-4b
  FW4B_LR              2e-5       full-param norm (~10x below LoRA 2e-4)
  FW4B_BATCH           256        the proven Fireworks throughput point
  FW4B_BASELINE_ID     commscale5_sft-3e25da17 (LoRA leader, same corpus)
  WIDE_BENCH_GAMES     50
  RUN_ID               fw4b_sft
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.request

_DEFAULTS = {
    "FW4B_TOTAL_ROWS":     "2000000",
    "GENERAL_OFFSET_ROWS": "36920000",
    "COT_KEY":             "commentary_cot_cp15_v5",
    "FW4B_PREFIXES":       "500000,2000000",
    "FW4B_BASE_MODEL":     "accounts/fireworks/models/qwen3-4b",
    "FW4B_LR":             "2e-5",
    # 256 OOM'd twice mid-run on long jobs (~178 GiB GPU at the ceiling,
    # stochastic CUDA OOM after hours); 128 leaves activation headroom.
    "FW4B_BATCH":          "128",
    "FW4B_BASELINE_ID":    "commscale5_sft-3e25da17",
    "WIDE_BENCH_GAMES":    "50",
    "PUBLIC_MIN_DEPTH":    "20",
    "RUN_ID":              "fw4b_sft",
}
for k, v in _DEFAULTS.items():
    os.environ.setdefault(k, v)
os.environ.pop("CKPT_PREFIX", None)

ART          = "chess-trainer/artifacts"
NAME         = "fw4b"
ARM_FILE     = f"{ART}/.arm-{NAME}"
TOTAL        = int(os.environ["FW4B_TOTAL_ROWS"])
GEN_OFFSET   = int(os.environ["GENERAL_OFFSET_ROWS"])
MIN_DEPTH    = int(os.environ["PUBLIC_MIN_DEPTH"])
PREFIXES     = [int(x) for x in os.environ["FW4B_PREFIXES"].split(",") if x.strip()]
CHUNKS       = len(PREFIXES)
BASE_MODEL   = os.environ["FW4B_BASE_MODEL"]
LR           = float(os.environ["FW4B_LR"])
BATCH        = int(os.environ["FW4B_BATCH"])
BASELINE_ID  = os.environ["FW4B_BASELINE_ID"].strip()
RUN_ID       = os.environ["RUN_ID"]

CAMPAIGN_PATH = f"{ART}/{NAME}_campaign.json"
CORPUS_OUT    = f"{ART}/{NAME}_dataset.jsonl"
RESULTS_PATH  = f"chess-trainer/docs/research/{NAME}_results.json"
VERDICT_PATH  = f"chess-trainer/docs/research/{NAME.upper()}_VERDICT.md"

from chess_trainer import consumption_ledger
from chess_trainer import checkpoints
from chess_trainer import cot_blend
from chess_trainer import dataset_registry
from chess_trainer import public_data_pipeline as general
from chess_trainer import fireworks_io as fw
from chess_trainer import verdict_tables
from chess_trainer.run_status import RunStatus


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


def _campaign() -> dict:
    return _read_json(CAMPAIGN_PATH) or {}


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
# Phase 1: build the blended corpus (identical recipe to prodmix/commscale5)
# --------------------------------------------------------------------------- #
def _general_cache_path(need_total: int) -> str:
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
    if rows < need_total:
        raise SystemExit(
            f"General cache has {rows:,} rows < needed {need_total:,}. This "
            "campaign reuses the exact commscale5 slice; refusing to top up."
        )
    print(f"  general cache has {rows:,} rows (need {need_total:,}).")
    return cache_path


def _build_corpus() -> dict:
    campaign = _campaign()
    report = campaign.get("corpus_report")
    # The ledger, not this module's historical constant, decides where the
    # fresh terse tail starts: GENERAL_OFFSET_ROWS was correct the day it
    # was written and every later run moved the mark past it.
    global GEN_OFFSET
    GEN_OFFSET = consumption_ledger.campaign_offset(
        GEN_OFFSET, rows=TOTAL, label='fw4b_run',
        report=report, corpora=[CORPUS_OUT])

    if report and os.path.exists(CORPUS_OUT) and _count_rows(CORPUS_OUT) == TOTAL:
        print(f"[1/4] Corpus already built ({TOTAL:,} rows); skipping.")
        return report

    print(f"[1/4] Building corpus: {TOTAL:,} terse tail rows "
          f"[{GEN_OFFSET:,}, +{TOTAL:,}) then the standard CoT swap ...")
    cache_path = _general_cache_path(GEN_OFFSET + TOTAL)
    tmp = CORPUS_OUT + ".tmp"
    written = 0
    with open(cache_path) as f, open(tmp, "w") as out:
        i = 0
        for line in f:
            line = line.strip()
            if not line:
                continue
            if i >= GEN_OFFSET + TOTAL:
                break
            if i >= GEN_OFFSET:
                out.write(line + "\n")
                written += 1
            i += 1
    if written < TOTAL:
        raise SystemExit(f"Terse tail came up short: {written:,} < {TOTAL:,}.")
    os.replace(tmp, CORPUS_OUT)

    cot_report = cot_blend.blend_cot_slice(
        CORPUS_OUT, slice_out=f"{ART}/{NAME}_cot_slice.jsonl", shuffle_seed=0
    )
    if cot_report.get("opted_out"):
        raise SystemExit(f"{NAME} is a CoT-blend production run; COT_FRACTION=0 "
                         "makes no sense here.")

    report = {
        "total_rows": TOTAL,
        "general_offset": GEN_OFFSET,
        "cot": cot_report,
        "matched_data": "byte-identical recipe to commscale5_sft (same cache "
                        "tail offset, same CoT key/fraction, shuffle_seed=0)",
    }
    _update_campaign(corpus_report=report)
    return report


# --------------------------------------------------------------------------- #
# Phase 2: chunked full-parameter SFT jobs on Fireworks
# --------------------------------------------------------------------------- #
def _chunk_bounds(i: int) -> tuple[int, int]:
    """Prefix job i trains on corpus rows [0, PREFIXES[i])."""
    return 0, PREFIXES[i]


def _convert_chunk(i: int) -> str:
    """Write shard i of the corpus in Fireworks chat JSONL; return the path."""
    out = f"{ART}/{NAME}_chunk{i}.fireworks.jsonl"
    start, end = _chunk_bounds(i)
    if os.path.exists(out) and _count_rows(out) == end - start:
        return out
    system_prompt = ("You are a chess engine. Given a board position, output "
                     "a legal UCI move.")
    tmp = out + ".tmp"
    n = 0
    with open(CORPUS_OUT) as f, open(tmp, "w") as o:
        idx = 0
        for line in f:
            line = line.strip()
            if not line:
                continue
            if idx >= end:
                break
            if idx >= start:
                row = json.loads(line)
                o.write(json.dumps({"messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": row.get("prompt", "")},
                    {"role": "assistant", "content": row.get("completion", "")},
                ]}) + "\n")
                n += 1
            idx += 1
    if n != end - start:
        raise SystemExit(f"chunk {i} conversion short: {n} != {end - start}")
    os.replace(tmp, out)
    return out


def _poll_job(job_name: str, rs: RunStatus, chunk_i: int) -> dict:
    """Poll a Fireworks job to completion, reporting percent into run status."""
    read_errors = 0
    while True:
        try:
            job = fw.get_sft_job_status(job_name)
        except Exception as e:
            # Transient API/network blips (503 upstream resets etc.) must not
            # kill the poller -- the training job keeps running server-side.
            read_errors += 1
            print(f"[fw4b] status read failed ({read_errors}/30): {e}",
                  flush=True)
            if read_errors >= 30:  # ~30 min of continuous failures
                raise
            time.sleep(60)
            continue
        read_errors = 0
        state = job.get("state", "UNKNOWN")
        pct = ((job.get("jobProgress") or {}).get("percent") or 0)
        rs.update(step=chunk_i * 100 + min(int(pct), 100),
                  metrics={"fw_state": state, "fw_chunk": chunk_i + 1,
                           "fw_percent": pct})
        print(f"[fw4b] chunk {chunk_i+1}/{CHUNKS} job={job_name} "
              f"state={state} pct={pct}", flush=True)
        if state in ("COMPLETED", "JOB_STATE_COMPLETED"):
            return job
        if state in ("FAILED", "JOB_STATE_FAILED", "JOB_STATE_CANCELLED"):
            raise RuntimeError(
                f"Fireworks job {job_name} ended {state}: "
                f"{job.get('status') or job.get('error')}"
            )
        time.sleep(60)


def _run_chunks(rs: RunStatus) -> list[str]:
    """Run the CHUNKS sequential full-param jobs; return chunk output models."""
    campaign = _campaign()
    chunks: list[dict] = campaign.get("chunks") or [
        {} for _ in range(CHUNKS)
    ]
    for i in range(CHUNKS):
        c = chunks[i]
        if c.get("output_model"):
            print(f"[2/4] chunk {i+1}/{CHUNKS} already done -> {c['output_model']}")
            continue
        rs.update(phase=f"chunk{i+1}", force=True)

        if not c.get("dataset"):
            shard = _convert_chunk(i)
            print(f"[2/4] prefix job {i+1}: uploading {shard} ...")
            c["dataset"] = fw.upload_training_file(shard)
            chunks[i] = c
            _update_campaign(chunks=chunks)
            print(f"  uploaded -> {c['dataset']}")

        if not c.get("job"):
            # Independent prefix job from the catalog base. Managed full-param
            # outputs are NOT re-tunable and warmStartFrom only takes PEFT
            # adapters (both verified live 2026-08-01), so chaining is not an
            # option -- every job starts from BASE_MODEL.
            print(f"[2/4] prefix job {i+1} ({PREFIXES[i]:,} rows): launching "
                  f"full-param job (base={BASE_MODEL}, loraRank=0, lr={LR}, "
                  f"batch={BATCH}) ...")
            job_name = fw.launch_sft_job(
                c["dataset"], lora_rank=0, n_epochs=1, learning_rate=LR,
                batch_size=BATCH, job_display_name=f"{NAME}-p{PREFIXES[i]}",
                base_model=BASE_MODEL,
            )
            c["job"] = job_name
            c["batch"] = BATCH
            c["lr"] = LR
            chunks[i] = c
            _update_campaign(chunks=chunks)   # persisted BEFORE polling
            print(f"  launched -> {job_name}")

        job = _poll_job(c["job"], rs, i)
        model = job.get("outputModel") or job.get("model") or ""
        if not model:
            raise RuntimeError(f"chunk {i+1} job completed with no outputModel")
        c["output_model"] = model
        chunks[i] = c
        _update_campaign(chunks=chunks)
        rs.update(step=(i + 1) * 100, force=True,
                  metrics={"fw_chunk_done": i + 1, "fw_model": model})
        print(f"[2/4] chunk {i+1}/{CHUNKS} complete -> {model}")
    return [c["output_model"] for c in chunks]


# --------------------------------------------------------------------------- #
# Phase 3: deploy + register
# --------------------------------------------------------------------------- #
def _scale_to_zero(deployment: str) -> None:
    try:
        fw._post(f"/v1/{deployment}?update_mask=min_replica_count",
                 {"minReplicaCount": 0})
    except Exception:
        req = urllib.request.Request(
            f"{fw._API_BASE}/v1/{deployment}?update_mask=min_replica_count",
            data=json.dumps({"minReplicaCount": 0}).encode(),
            headers=fw._headers(), method="PATCH")
        with urllib.request.urlopen(req, timeout=60) as r:
            if r.status != 200:
                raise RuntimeError(f"scale-to-zero PATCH got {r.status}")
    print(f"  {deployment}: minReplicaCount patched to 0 (scale-to-zero)")


def _deploy_and_register(model: str, tag: str, label: str) -> tuple[str, str]:
    """Deploy ``model`` (scale-to-zero after READY) + register; return
    (checkpoint_id, sampler_path)."""
    campaign = _campaign()
    deployments = campaign.get("deployments") or {}
    dep = deployments.get(model)
    if not dep:
        dep = fw.ensure_deployment(model, display_name=f"{NAME}-{tag}")
        _scale_to_zero(dep)
        deployments[model] = dep
        _update_campaign(deployments=deployments)
    pointer = f"fireworks://{model}#{dep}"
    ckpt_id = checkpoints.register_checkpoint_once(
        f"{NAME}_sft", pointer, label=label, modes=["terse", "cot"],
    )
    return ckpt_id, pointer


# --------------------------------------------------------------------------- #
# Phase 4: wide bench + verdict
# --------------------------------------------------------------------------- #
def _run_wide_bench(ckpt_id: str, sampler_path: str) -> dict | None:
    games = int(os.environ["WIDE_BENCH_GAMES"])
    entry = checkpoints.get_checkpoint(ckpt_id) or {}
    existing = (entry.get("metrics") or {}).get("wide_bench")
    if existing and existing.get("games", 0) >= games:
        print(f"  wide bench already annotated on {ckpt_id}; skipping.")
        return existing
    env = dict(os.environ)
    env.pop("CKPT_PREFIX", None)
    env.update({
        "CHESS_PROVIDER": "fireworks",
        "WIDE_BENCH_SAMPLER": sampler_path,
        "WIDE_BENCH_CHECKPOINT_ID": ckpt_id,
        "WIDE_BENCH_GAMES": str(games),
        "RUN_ID": f"widebench_{ckpt_id}",
    })
    proc = subprocess.run(
        [sys.executable, "-u", "-m", "chess_trainer.wide_bench"], env=env
    )
    if proc.returncode != 0:
        raise SystemExit(f"wide_bench for {ckpt_id} exited with {proc.returncode}")
    entry = checkpoints.get_checkpoint(ckpt_id) or {}
    return (entry.get("metrics") or {}).get("wide_bench")


def _g(d, *ks):
    for k in ks:
        d = (d or {}).get(k, {})
    return d if isinstance(d, (int, float)) else float("nan")


def _write_verdict(report: dict, arms: list[dict], baseline_id: str,
                   baseline_wb: dict | None) -> str:
    """``arms``: [{"name", "checkpoint_id", "wide_bench"}, ...] fw4b arms."""
    games = int(os.environ["WIDE_BENCH_GAMES"])
    best = max(arms, key=lambda a: _g(a["wide_bench"], "sampled", "match_score")
               if _g(a["wide_bench"], "sampled", "match_score") == _g(
                   a["wide_bench"], "sampled", "match_score") else -1)
    sam = _g(best["wide_bench"], "sampled", "match_score")
    b_sam = _g(baseline_wb, "sampled", "match_score")
    ok = baseline_wb is None or (sam == sam and sam >= b_sam)
    rec = (
        f"FULL-WEIGHT WINS OR TIES -- best fw4b arm ({best['name']}) sampled "
        f"match {sam:.2f} >= LoRA leader {b_sam:.2f} at matched data. Removing "
        "the rank cap changes the curve (caveat: 4.4B full-param vs 8B "
        "LoRA-128 -- base size differs)."
        if ok else
        f"RANK CAP NOT THE BINDING CONSTRAINT -- best fw4b arm ({best['name']}) "
        f"sampled match {sam:.2f} < LoRA leader {b_sam:.2f} at matched data "
        "(caveat: 4.4B full-param vs 8B LoRA-128 -- base size differs, so this "
        "bounds the 4B full-weight option, not full-weight per se)."
    )

    cols = [("baseline (LoRA)", baseline_wb)] + [
        (a["name"], a["wide_bench"]) for a in arms
    ]

    def _row(name, *ks, fmt="{:.0%}"):
        cells = []
        for _, w in cols:
            v = _g(w, *ks)
            try:
                cells.append(fmt.format(v))
            except (ValueError, TypeError):
                cells.append("n/a")
        return "| " + name + " | " + " | ".join(cells) + " |"

    cot = report.get("cot") or {}
    lines = [
        "# FW4B verdict (full-weight Qwen3-4B SFT on Fireworks vs the "
        "rank-capped LoRA leader)",
        "",
        f"- Corpus: {report['total_rows']:,} rows (matched data: the exact "
        f"commscale5 slice, offset {report['general_offset']:,}), "
        f"{cot.get('cot_rows', 0):,} CoT rows "
        f"({(cot.get('cot_fraction') or 0)*100:.1f}%) from `{cot.get('cot_key')}`.",
        f"- Training: full-parameter (`loraRank: 0`) on catalog `qwen3-4b`, "
        f"lr {LR}, batch {BATCH}, 1 epoch as {CHUNKS} independent prefix jobs "
        f"({', '.join(f'{p:,}' for p in PREFIXES)} rows; smaller prefixes = "
        "mid-epoch points; full-param outputs are not re-tunable so chaining "
        "is impossible).",
        f"- Baseline: `{baseline_id}` (Tinker LoRA rank-128 on Qwen3-8B, same "
        "corpus).",
        f"- Gate: {games}+{games}-game wide bench.",
        "",
        f"## Verdict: **{rec}**",
        "",
        "| metric | " + " | ".join(n for n, _ in cols) + " |",
        "|---" * (len(cols) + 1) + "|",
        _row("greedy completion", "greedy", "completion_rate"),
        _row("greedy match score", "greedy", "match_score", fmt="{:.2f}"),
        _row("greedy blunder rate", "greedy", "blunder_rate"),
        _row("sampled completion", "sampled", "completion_rate"),
        _row("sampled match score", "sampled", "match_score", fmt="{:.2f}"),
        _row("sampled blunder rate", "sampled", "blunder_rate"),
        _row("sampled severe blunders", "sampled", "severe_blunder_rate"),
        "",
        "Mid-epoch chunk models (unbenched ones can be deployed/benched later; "
        "see fw4b_campaign.json `chunks`):",
        "",
    ] + [
        f"- chunk {i+1}/{CHUNKS}: `{m}`"
        for i, m in enumerate(_campaign().get("chunks", []) and
                              [c.get("output_model", "?")
                               for c in _campaign()["chunks"]])
    ] + [
        "",
        "(Auto-generated at campaign completion.)",
    ]
    text = "\n".join(lines) + "\n"
    verdict_tables.write(VERDICT_PATH, text)
    print(f"\n{text}")
    return rec


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main() -> None:
    if os.environ.get("CHESS_PROVIDER", "").lower() != "fireworks":
        print("ERROR: run with CHESS_PROVIDER=fireworks.")
        sys.exit(1)
    if not _check_launch_allowed():
        sys.exit(0)

    print("=" * 70)
    print(f"FW4B  full-parameter SFT of {BASE_MODEL}  budget={TOTAL:,} rows  "
          f"chunks={CHUNKS}  lr={LR}  batch={BATCH}")
    print("=" * 70)
    _update_campaign(state="in_progress")

    rs = RunStatus(RUN_ID, kind="sft", phase="corpus",
                   total_steps=CHUNKS * 100)
    try:
        report = _build_corpus()
        chunk_models = _run_chunks(rs)
        final_model = chunk_models[-1]

        rs.update(phase="deploy", force=True)
        print(f"\n[3/4] Deploy + register {final_model} ...")
        ckpt_id, pointer = _deploy_and_register(
            final_model, "final",
            label=(f"FW4B full-weight SFT (qwen3-4b, {TOTAL//1000}k rows, "
                   f"~8% CoT blend, loraRank=0, lr={LR}) [final chunk "
                   f"{CHUNKS}/{CHUNKS}]"),
        )

        print(f"\n[4/4] Wide bench ({ckpt_id}) ...")
        rs.update(phase="wide_bench", force=True)
        wb = _run_wide_bench(ckpt_id, pointer)
        if not wb:
            raise SystemExit("wide bench left no annotation.")
        arms = [{"name": f"fw4b final ({CHUNKS}/{CHUNKS})",
                 "checkpoint_id": ckpt_id, "wide_bench": wb}]

        baseline_entry = checkpoints.get_checkpoint(BASELINE_ID) or {}
        baseline_wb = (baseline_entry.get("metrics") or {}).get("wide_bench")

        # Mid-epoch-peak check: if the final chunk underperforms the LoRA
        # baseline on sampled match, bench the mid-epoch chunk model too.
        b_sam = _g(baseline_wb, "sampled", "match_score")
        f_sam = _g(wb, "sampled", "match_score")
        if CHUNKS >= 2 and b_sam == b_sam and f_sam == f_sam and f_sam < b_sam:
            mid_i = (CHUNKS // 2) - 1
            mid_model = chunk_models[mid_i]
            print(f"\n[4/4] Final underperforms baseline; benching mid-epoch "
                  f"chunk {mid_i+1} ({mid_model}) ...")
            mid_id, mid_ptr = _deploy_and_register(
                mid_model, f"mid{mid_i+1}",
                label=(f"FW4B full-weight SFT (qwen3-4b, mid-epoch chunk "
                       f"{mid_i+1}/{CHUNKS})"),
            )
            mid_wb = _run_wide_bench(mid_id, mid_ptr)
            if mid_wb:
                arms.append({"name": f"fw4b mid ({mid_i+1}/{CHUNKS})",
                             "checkpoint_id": mid_id, "wide_bench": mid_wb})

        rec = _write_verdict(report, arms, BASELINE_ID, baseline_wb)

        cot = report.get("cot") or {}
        checkpoints.annotate_checkpoint(
            ckpt_id,
            label=(f"FW4B full-weight SFT (qwen3-4b, {TOTAL//1000}k rows, "
                   f"{(cot.get('cot_fraction') or 0)*100:.0f}% CoT blend, "
                   f"loraRank=0) wide sampled match "
                   f"{(wb.get('sampled') or {}).get('match_score')}"),
            metrics={"fw4b": {
                "corpus_report": report,
                "chunk_models": chunk_models,
                "lr": LR, "batch": BATCH, "chunks": CHUNKS,
                "base_model": BASE_MODEL,
                "baseline_id": BASELINE_ID,
            }},
        )

        _write_json(RESULTS_PATH, {
            "corpus_report": report,
            "chunk_models": chunk_models,
            "arms": arms,
            "baseline": {"checkpoint_id": BASELINE_ID, "wide_bench": baseline_wb},
            "verdict": rec,
            "verdict_path": VERDICT_PATH,
        })
        _update_campaign(state="done", verdict=rec, checkpoint_id=ckpt_id)
        rs.finish(note=rec)
        print(f"\nFW4B_COMPLETE  results -> {RESULTS_PATH}")
    except BaseException as e:
        rs.fail(error=f"{type(e).__name__}: {e}")
        raise


if __name__ == "__main__":
    main()
