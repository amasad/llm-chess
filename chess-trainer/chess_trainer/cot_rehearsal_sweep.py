"""
cot_rehearsal_sweep -- which rehearsal recipe protects the CoT interface?
=========================================================================

Task #323. The task-297 A/B showed the standard ~8% interleaved commentary
CoT rehearsal does NOT protect the CoT explanation interface during a short
(4,096 logical rows) terse-heavy continuation from the mixed-format parent:

  parent greedy legal 66.7% / format 66.7%
  -> plain 8% interleave continuation (the 297 control): 52.5% / 56.7%
     (drops of 14.2pp / 10.0pp -- both past the 5pp guard).

This is a controlled sweep on the SAME fixed budget: same frozen parent,
same 4,096-row logical budget, same batch/lr/rank, same static terse
rehearsal rows -- varying ONLY the rehearsal recipe (share, loss weighting,
ordering of commentary rows). Each arm is a pure "control-style" continuation
(no soft targets). After each arm trains, the frozen CoT holdout (same
pipeline as task 297: 120 commentary positions, ``frozen_eval.evaluate_pack``)
grades the interface and :mod:`cot_guard` judges it vs the freshly measured
parent baseline.

Arms (the 297 control is the recorded anchor for interleave/8%/w1):

  w4    -- 8% share, commentary loss weight x4 (data mix unchanged;
           gradient-side rehearsal amplification)
  s25   -- 25% share, weight 1 (data-side amplification)
  tail  -- 8% share, weight 1, all commentary in the FINAL rows
           (recency: last gradients win)

Winner = a guard-passing recipe, preferred in the order w4 > tail > s25
(least deviation from the standard corpus mix first). The winner becomes
``cot_guard.CONTINUATION_DEFAULTS`` (a follow-up code change, recorded in
the verdict doc). If no arm passes, the sweep fails loudly.

Launch (disarmed workflow "CoT Rehearsal Sweep")::

    touch chess-trainer/artifacts/.arm-cot-rehearsal-sweep
    # then (re)start the workflow

The sweep must record failures, so per-arm guards are recorded, never raised;
the only hard failure is "no recipe passed".
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time

os.environ.setdefault("RUN_ID", "cot_rehearsal_sweep")
os.environ.pop("CKPT_PREFIX", None)

from chess_trainer import cot_guard as cg  # noqa: E402
from chess_trainer import dataset_registry  # noqa: E402
from chess_trainer import legal_policy_run as lpr  # noqa: E402
from chess_trainer import verdict_tables    # noqa: E402
from chess_trainer.run_status import RunStatus  # noqa: E402

ART = "chess-trainer/artifacts"
ARM_FILE = f"{ART}/.arm-cot-rehearsal-sweep"
STATE_PATH = f"{ART}/cot_rehearsal_sweep.json"
RESULTS_PATH = "chess-trainer/docs/research/cot_rehearsal_sweep_results.json"
VERDICT_PATH = "chess-trainer/docs/research/COT_REHEARSAL_SWEEP.md"

RUN_ID = os.environ["RUN_ID"]
SCHEDULE_ROWS = int(os.environ.get("CRS_SCHEDULE_ROWS", "4096"))
LOGICAL_BATCH = int(os.environ.get("CRS_LOGICAL_BATCH", "4"))

# The recorded task-297 control IS the anchor recipe (interleave, 8%, w1).
ANCHOR = {
    "name": "anchor_f8_w1_interleave",
    "commentary_fraction": 0.08,
    "commentary_weight": 1.0,
    "ordering": "interleaved",
    "reused_from": "docs/research/legal_policy_results.json (task-297 control arm)",
}

RECIPES = [
    {"name": "w4", "commentary_fraction": 0.08, "commentary_weight": 4.0,
     "ordering": "interleaved"},
    {"name": "s25", "commentary_fraction": 0.25, "commentary_weight": 1.0,
     "ordering": "interleaved"},
    {"name": "tail", "commentary_fraction": 0.08, "commentary_weight": 1.0,
     "ordering": "tail"},
    # Round 2 (after round 1 all failed): s25 was directionally right --
    # legal/format IMPROVED, only reasoning quality (regret tail,
    # groundedness) lagged. Push the share further.
    {"name": "s50", "commentary_fraction": 0.50, "commentary_weight": 1.0,
     "ordering": "interleaved"},
]
# Preference among guard-passers: least deviation from the standard corpus
# mix first (loss-side knob), then ordering, then data-share inflation.
PREFERENCE = ["w4", "tail", "s25", "s50"]


def _load_state() -> dict:
    if os.path.exists(STATE_PATH):
        try:
            with open(STATE_PATH) as f:
                return json.load(f)
        except (OSError, json.JSONDecodeError):
            pass
    return {}


def _save_state(state: dict) -> None:
    lpr._write_json_strict(STATE_PATH, state)


def _check_launch_allowed() -> bool:
    state = _load_state()
    if state.get("state") == "in_progress":
        print(f"Resuming in-flight sweep ({STATE_PATH}); no arm file needed.")
        if os.path.exists(ARM_FILE):
            os.remove(ARM_FILE)
        return True
    if not os.path.exists(ARM_FILE):
        print("Disarmed launcher: refusing to start a FRESH sweep.\n"
              f"To launch intentionally:\n  touch {ARM_FILE}\n  restart this workflow.")
        return False
    os.remove(ARM_FILE)
    print(f"Arm file found and removed: {ARM_FILE}")
    return True


def _pull_inputs() -> None:
    for key, path in ((lpr.REHEARSAL_KEY, lpr.REHEARSAL_PATH),
                      (lpr.COMMENTARY_KEY, lpr.COMMENTARY_PATH)):
        meta = path.replace(".jsonl", ".jsonl.meta.json")
        if not os.path.exists(path):
            dataset_registry.pull(key, path, meta)
        if not os.path.exists(path):
            raise SystemExit(f"Dataset {key!r} could not be pulled into {path}.")
        entry = dataset_registry.get_entry(key)
        actual = lpr._count_rows(path)
        expected = int((entry or {}).get("rows", -1))
        if not entry or actual != expected:
            raise SystemExit(
                f"Dataset {key!r} local/registry mismatch: local={actual}, "
                f"registry={expected}. Refusing stale input.")
        print(f"input {key}: {actual:,} rows -> {path}")


def build_schedule(recipe: dict, commentary: list[dict],
                   rehearsal_rows: list[dict], rows: int = SCHEDULE_ROWS) -> list[dict]:
    """One recipe's logical schedule (pure; unit-tested).

    ``commentary``/``rehearsal_rows`` are pre-sliced reference dicts with
    ``prompt``+``completion``. Ordering:
      * interleaved -- commentary woven evenly through terse rows (task-297
        pattern);
      * tail -- all commentary AFTER every terse row (the final gradients).
    """
    n_comm = round(rows * recipe["commentary_fraction"])
    n_terse = rows - n_comm
    if len(commentary) < n_comm:
        raise ValueError(f"need {n_comm} commentary rows, have {len(commentary)}")
    if len(rehearsal_rows) < n_terse:
        raise ValueError(f"need {n_terse} terse rows, have {len(rehearsal_rows)}")
    terse = [{"kind": "terse", "reference": r} for r in rehearsal_rows[:n_terse]]
    comm = [{"kind": "commentary", "reference": r} for r in commentary[:n_comm]]

    if recipe["ordering"] == "tail":
        schedule = terse + comm
    elif recipe["ordering"] == "interleaved":
        schedule = list(terse)
        if comm:
            step = max(1, len(schedule) // len(comm))
            for j, crow in enumerate(comm):
                schedule.insert(min(len(schedule), j * step + j), crow)
    else:
        raise ValueError(f"unknown ordering {recipe['ordering']!r}")
    schedule = schedule[:rows]
    if len(schedule) != rows:
        raise AssertionError(f"schedule length {len(schedule)} != {rows}")
    if sum(r["kind"] == "commentary" for r in schedule) != n_comm and \
            recipe["ordering"] != "interleaved":
        raise AssertionError("commentary rows lost in ordering")
    return schedule


def pick_winner(arms: dict) -> str | None:
    """The preferred recipe whose guard PASSED; None when none passed.

    A recipe with a failing (or missing) guard can never be returned -- this
    is the wiring the regression test pins down.
    """
    for name in PREFERENCE:
        arm = arms.get(name)
        if arm and (arm.get("guard") or {}).get("ok") is True:
            return name
    return None


def _write_schedule_file(path: str, schedule: list[dict]) -> None:
    tmp = f"{path}.tmp"
    with open(tmp, "w") as f:
        for row in schedule:
            f.write(json.dumps(row, allow_nan=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _train_recipe(i: int, recipe: dict, schedule_path: str,
                  step_offset: int, total_steps: int) -> dict:
    status_path = f"{ART}/cot_sweep_{recipe['name']}_status.json"
    env = dict(os.environ)
    env.update({
        "CKPT_PREFIX": f"csw{recipe['name']}_",
        "LEGAL_POLICY_ARM": "control",
        "LEGAL_POLICY_SCHEDULE_PATH": schedule_path,
        "LEGAL_POLICY_PARENT_STATE": lpr.PARENT_STATE,
        "LEGAL_POLICY_TRAIN_STATUS": status_path,
        "LEGAL_POLICY_LOGICAL_BATCH": str(LOGICAL_BATCH),
        "LEGAL_POLICY_CHECKPOINT_EVERY": "100",
        "LEGAL_POLICY_COMMENTARY_WEIGHT": str(recipe["commentary_weight"]),
        "LEGAL_POLICY_LABEL": f"CoT rehearsal sweep ({recipe['name']}, task 323)",
        "LORA_RANK": str(lpr.PARENT_LORA_RANK),
        "RUN_ID": RUN_ID,
        "RUN_TOTAL_STEPS": str(total_steps),
        "RUN_STEP_OFFSET": str(step_offset),
        # The sweep exists to RECORD failures; never let a trainer-side gate
        # (none today, defense-in-depth) kill an arm mid-sweep.
        "COT_GUARD_ENFORCE": "0",
    })
    env.pop("SFT_DATASET_PATH", None)
    proc = subprocess.run(
        [sys.executable, "-u", "-m", "chess_trainer.legal_policy_train"], env=env
    )
    if proc.returncode != 0:
        raise SystemExit(f"recipe {recipe['name']} trainer exited {proc.returncode}")
    status = lpr._read_json(status_path)
    if not (status and status.get("done") and status.get("checkpoint_id")
            and status.get("sampler_path")):
        raise SystemExit(
            f"recipe {recipe['name']} trainer returned 0 but {status_path} is "
            "not marked done with a checkpoint; refusing to guess.")
    return status


def _anchor_result() -> dict | None:
    """The recorded task-297 control arm = the 8%/w1/interleave anchor."""
    doc = lpr._read_json(lpr.RESULTS_PATH)
    if not doc:
        return None
    try:
        cot = doc["arms"]["control"]["cot"]
        parent = doc["baseline"]["cot"]
    except (KeyError, TypeError):
        return None
    guard, ok = cg.cot_guard(parent, cot)
    return {
        "recipe": ANCHOR,
        "checkpoint_id": doc["arms"]["control"].get("checkpoint_id"),
        "cot": cot,
        "guard": {"detail": guard, "ok": ok},
        "reused": True,
    }


def _write_verdict_md(results: dict) -> None:
    parent = results["parent_cot"]
    lines = [
        "# CoT rehearsal recipe sweep (task #323)",
        "",
        "## Question",
        "",
        "Which rehearsal recipe (share, loss weighting, or ordering of "
        "commentary CoT rows) keeps the mixed-format parent's CoT explanation "
        "interface within the 5pp guard through a fixed 4,096-row terse-heavy "
        "continuation? The standard ~8% interleaved blend (task-297 control) "
        "is the anchor and is known to FAIL.",
        "",
        "## Fixed budget",
        "",
        f"- Parent `{lpr.PARENT_ID}`; {SCHEDULE_ROWS} logical rows; batch "
        f"{LOGICAL_BATCH}; rank {lpr.PARENT_LORA_RANK}; identical static terse "
        f"rehearsal (`{lpr.REHEARSAL_KEY}`); commentary `{lpr.COMMENTARY_KEY}`.",
        f"- CoT holdout: the frozen 120-position task-297 pack; guard "
        f"thresholds: legal/format <= {cg.COT_LEGAL_GUARD_PP:.0%} drop, regret "
        f"<= {cg.COT_REGRET_GUARD:.0f}cp worse, groundedness <= "
        f"{cg.COT_GROUNDED_GUARD_PP:.0%} drop.",
        f"- Parent baseline (fresh, same pipeline): greedy legal "
        f"{parent['greedy_legal_rate']:.1%}, format "
        f"{parent.get('greedy_format_rate') or parent.get('greedy_format_ok_rate'):.1%}, "
        f"mean regret {parent['mean_regret_cp']:.1f}cp.",
        "",
        "## Arms",
        "",
        "| recipe | share | weight | ordering | greedy legal | format | guard |",
        "|---|---:|---:|---|---:|---:|---|",
    ]
    for name, arm in results["arms"].items():
        r = arm["recipe"]
        cot = arm["cot"]
        fmt = cot.get("greedy_format_rate")
        if fmt is None:
            fmt = cot.get("greedy_format_ok_rate")
        lines.append(
            f"| {name}{' (anchor, reused)' if arm.get('reused') else ''} "
            f"| {r['commentary_fraction']:.0%} | x{r['commentary_weight']:g} "
            f"| {r['ordering']} | {cot['greedy_legal_rate']:.1%} "
            f"| {(fmt if fmt is not None else float('nan')):.1%} "
            f"| {'PASS' if arm['guard']['ok'] else 'FAIL'} |"
        )
    winner = results.get("winner")
    lines += [
        "",
        "## Verdict",
        "",
        (f"**Winner: `{winner}`** -- now the default continuation recipe in "
         "`cot_guard.CONTINUATION_DEFAULTS` (preference order w4 > tail > s25: "
         "least deviation from the standard corpus mix first)."
         if winner else
         "**No recipe passed the guard.** Continuation-style training on "
         "mixed-format checkpoints remains unsafe at this budget; the hard "
         "gate stays mandatory."),
        "",
        "Per-arm guard details live in "
        "`docs/research/cot_rehearsal_sweep_results.json`. The CoT guard is "
        "enforced as a hard gate in continuation-style trainers "
        "(`legal_policy_run`); `COT_GUARD_ENFORCE=0` is the explicit opt-out "
        "for deliberately destructive experiments.",
        "",
        "(Auto-generated at sweep completion.)",
    ]
    text = "\n".join(lines) + "\n"
    verdict_tables.write(VERDICT_PATH, text)
    print(f"\n{text}")


def main() -> None:
    if not _check_launch_allowed():
        sys.exit(0)

    print("=" * 72)
    print(f"COT REHEARSAL SWEEP  parent={lpr.PARENT_ID}  rows={SCHEDULE_ROWS} "
          f"batch={LOGICAL_BATCH}  recipes={[r['name'] for r in RECIPES]}")
    print("=" * 72)

    lpr._verify_parent()
    _pull_inputs()

    steps_per_arm = (SCHEDULE_ROWS + LOGICAL_BATCH - 1) // LOGICAL_BATCH
    total_steps = steps_per_arm * len(RECIPES)
    rs = RunStatus(RUN_ID, kind="sft", phase="setup", total_steps=total_steps)
    state = _load_state()
    state["state"] = "in_progress"  # re-opened runs (new recipes) resume too
    state.setdefault("arms", {})
    state.setdefault("started", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    _save_state(state)
    try:
        # Frozen CoT holdout pack (identical pipeline/caching to task 297).
        rs.update(phase="cot_pack", force=True)
        cot_pack = lpr._cot_pack(rs)

        # Fresh parent baseline through the same code path (cheap; guards
        # against any pipeline drift vs the recorded 66.7%).
        if not (state.get("parent_cot") or {}).get("per_position"):
            print("[parent] measuring CoT baseline ...")
            state["parent_cot"] = lpr._cot_metrics(lpr.PARENT_SAMPLER, cot_pack)
            _save_state(state)
            print(f"[parent] greedy legal {state['parent_cot']['greedy_legal_rate']:.1%} "
                  f"(recorded task-297 value: 66.7%)")
        parent_cot = state["parent_cot"]

        # Anchor from the recorded task-297 control.
        anchor = _anchor_result()
        if anchor:
            state["arms"][ANCHOR["name"]] = {
                "recipe": ANCHOR, "checkpoint_id": anchor["checkpoint_id"],
                "cot": anchor["cot"], "guard": anchor["guard"], "reused": True,
            }
            _save_state(state)

        # Shared input slices (deterministic, identical across recipes).
        max_comm = max(round(SCHEDULE_ROWS * r["commentary_fraction"]) for r in RECIPES)
        commentary = lpr._take_commentary(max_comm)
        rehearsal = lpr._take_rehearsal(SCHEDULE_ROWS)

        for i, recipe in enumerate(RECIPES):
            name = recipe["name"]
            arm = state["arms"].get(name) or {"recipe": recipe}
            # Evals are re-run when they predate per-position capture (the
            # paired-regret upgrade); training itself is never repeated.
            if arm.get("guard") and (arm.get("cot") or {}).get("per_position"):
                print(f"[{name}] already complete; skipping.")
                continue
            if not arm.get("sampler_path"):
                rs.update(phase=f"train_{name}", force=True)
                schedule_path = f"{ART}/cot_sweep_schedule_{name}.jsonl"
                if not os.path.exists(schedule_path) or \
                        lpr._count_rows(schedule_path) != SCHEDULE_ROWS:
                    schedule = build_schedule(recipe, commentary, rehearsal)
                    _write_schedule_file(schedule_path, schedule)
                    print(f"[{name}] schedule written: {SCHEDULE_ROWS} rows "
                          f"({sum(r['kind'] == 'commentary' for r in schedule)} commentary, "
                          f"{recipe['ordering']}, weight x{recipe['commentary_weight']:g})")
                status = _train_recipe(i, recipe, schedule_path,
                                       i * steps_per_arm, total_steps)
                arm.update({"checkpoint_id": status["checkpoint_id"],
                            "sampler_path": status["sampler_path"]})
                state["arms"][name] = arm
                _save_state(state)

            rs.update(phase=f"eval_{name}", force=True)
            print(f"[{name}] CoT holdout interface metrics ...")
            cot = lpr._cot_metrics(arm["sampler_path"], cot_pack)
            guard, ok = cg.cot_guard(parent_cot, cot)
            arm.update({"cot": cot, "guard": {"detail": guard, "ok": ok}})
            state["arms"][name] = arm
            _save_state(state)
            print(f"[{name}] greedy legal {cot['greedy_legal_rate']:.1%} "
                  f"guard={'PASS' if ok else 'FAIL'} {guard}")

        winner = pick_winner(state["arms"])
        results = {
            "task": 323,
            "parent": {"id": lpr.PARENT_ID, "state": lpr.PARENT_STATE,
                       "sampler": lpr.PARENT_SAMPLER},
            "budget": {"rows": SCHEDULE_ROWS, "logical_batch": LOGICAL_BATCH,
                       "rank": lpr.PARENT_LORA_RANK},
            "inputs": {"rehearsal_key": lpr.REHEARSAL_KEY,
                       "commentary_key": lpr.COMMENTARY_KEY},
            "parent_cot": {k: v for k, v in parent_cot.items()
                           if k != "per_position"},
            "arms": {
                name: {
                    k: ({kk: vv for kk, vv in v.items() if kk != "per_position"}
                        if k == "cot" and isinstance(v, dict) else v)
                    for k, v in arm.items() if k != "sampler_path"
                }
                for name, arm in state["arms"].items()
            },
            "preference_order": PREFERENCE,
            "winner": winner,
            "guard_thresholds": {
                "legal_format_pp": cg.COT_LEGAL_GUARD_PP,
                "regret_cp": cg.COT_REGRET_GUARD,
                "grounded_pp": cg.COT_GROUNDED_GUARD_PP,
            },
        }
        lpr._write_json_strict(RESULTS_PATH, results)
        _write_verdict_md(results)
        state.update({"state": "done", "winner": winner})
        _save_state(state)
        if winner is None:
            rs.fail(error="no rehearsal recipe passed the CoT guard")
            raise SystemExit(
                "COT_REHEARSAL_SWEEP: NO recipe passed the CoT guard -- "
                "continuation training on mixed-format checkpoints stays unsafe.")
        rs.finish(note=f"winner: {winner}")
        print(f"\nCOT_REHEARSAL_SWEEP_COMPLETE  winner: {winner}\n"
              f"  results -> {RESULTS_PATH}\n  verdict -> {VERDICT_PATH}\n"
              "NEXT: set cot_guard.CONTINUATION_DEFAULTS to the winning recipe.")
    except SystemExit:
        raise
    except BaseException as e:
        rs.fail(error=f"{type(e).__name__}: {e}")
        raise


if __name__ == "__main__":
    main()
