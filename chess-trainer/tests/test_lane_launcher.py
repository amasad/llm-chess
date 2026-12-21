"""The generic lane runner honors the re-arm-until-clean-exit contract (task #560).

Ad-hoc background processes (nohup/setsid) get silently reaped in this
environment; the durable pattern is an arm-file supervisor riding a workflow.
``scripts/lane_launcher.sh`` generalizes that pattern for any future one-shot
lane (checkpoint relays, verdict supervisors, re-armed closed campaigns).
Contract per lane:

* exit 0        -> arm consumed, lane clean;
* exit 3        -> a LIVE owner holds the lease: arm KEPT, no retry;
* exit 4        -> arm removed mid-run: clean abort honored;
* exit 1..127   -> real failure: arm consumed (no money-burning retry loop);
* exit >=128    -> signal death: retried up to 6 times; exhausted retries KEEP
  the arm so the next workflow restart auto-resumes; an arm that vanished
  between attempts stops the retries (abort beats retry).

The children are tiny shell commands driven by a per-attempt exit-code plan,
so these tests never touch real lanes or the real arm directory.
"""

from __future__ import annotations

import os
import subprocess

LAUNCHER = os.path.abspath("chess-trainer/scripts/lane_launcher.sh")

# The child bumps an attempt counter, logs its env, and exits per the plan.
_CHILD = (
    'N=$(cat "$S/count" 2>/dev/null || echo 0); N=$((N+1)); echo "$N" > "$S/count"; '
    'echo "attempt=$N arm=${LANE_ARM_FILE:-<unset>} knob=${TEST_LANE_KNOB:-<unset>}" >> "$S/env_seen"; '
    'LINE=$(sed -n "${N}p" "$S/plan"); [ -z "$LINE" ] && LINE=0; '
    'case "$LINE" in *" rmarm") rm -f "$LANE_ARM_FILE";; esac; '
    'exit "${LINE%% *}"'
)


def _run(
    tmp_path,
    plan,
    extra_env_lines=(),
    arm_exists=True,
    lanes=("demo",),
    terminate_arm=True,
):
    state = tmp_path / "shim"
    state.mkdir(exist_ok=True)
    (state / "plan").write_text("\n".join(plan) + "\n")
    (state / "count").write_text("0\n")
    arm_dir = tmp_path / "arms"
    arm_dir.mkdir(exist_ok=True)
    arms = []
    for lane in lanes:
        arm = arm_dir / f".arm-lane-{lane}"
        if arm_exists:
            lines = [_CHILD] + list(extra_env_lines)
            arm.write_text("\n".join(lines) + ("\n" if terminate_arm else ""))
        arms.append(arm)
    env = dict(os.environ)
    env.update({
        "LANE_WORKSPACE": str(tmp_path),
        "LANE_ARM_DIR": str(arm_dir),
        "LANE_RETRY_SLEEP": "0",
        "S": str(state),
    })
    proc = subprocess.run(["bash", LAUNCHER], env=env,
                          capture_output=True, text=True, timeout=120)
    attempts = int((state / "count").read_text().strip())
    return proc, arms[0], attempts, state


def test_disarmed_runner_exits_quietly(tmp_path):
    proc, _, attempts, _ = _run(tmp_path, ["0"], arm_exists=False)
    assert proc.returncode == 0
    assert "Disarmed lane runner" in proc.stdout
    assert attempts == 0


def test_clean_finish_consumes_arm_and_exports_contract(tmp_path):
    proc, arm, attempts, state = _run(
        tmp_path, ["0"], extra_env_lines=["TEST_LANE_KNOB=xyz"])
    assert proc.returncode == 0
    assert attempts == 1
    assert not arm.exists(), "a clean finish consumes the arm file"
    assert "arm file consumed" in proc.stdout
    seen = (state / "env_seen").read_text()
    assert f"arm={arm}" in seen, "child must see LANE_ARM_FILE for abort polling"
    assert "knob=xyz" in seen, "KEY=VALUE arm lines must be exported"


def test_unterminated_final_env_line_is_exported(tmp_path):
    proc, _, attempts, state = _run(
        tmp_path,
        ["0"],
        extra_env_lines=["TEST_LANE_KNOB=final-line"],
        terminate_arm=False,
    )
    assert proc.returncode == 0
    assert attempts == 1
    assert "knob=final-line" in (state / "env_seen").read_text()


def test_unterminated_single_command_line_still_runs(tmp_path):
    proc, arm, attempts, _ = _run(
        tmp_path, ["0"], terminate_arm=False)
    assert proc.returncode == 0
    assert attempts == 1
    assert not arm.exists()
    assert "EMPTY arm file" not in proc.stdout


def test_secret_like_values_never_reach_launcher_output(tmp_path):
    """Env VALUES and the raw command must not be echoed to the console."""
    secret = "sk-" + "TEST-ONLY-NEVER-LOG-THIS"
    proc, arm, _, state = _run(
        tmp_path, ["0"], extra_env_lines=[f"TEST_LANE_KNOB={secret}"])
    assert proc.returncode == 0
    assert secret not in proc.stdout + proc.stderr, \
        "arm-file env values must never be logged"
    assert "TEST_LANE_KNOB=<set>" in proc.stdout, "name-only logging expected"
    # the child still receives the real value...
    assert f"knob={secret}" in (state / "env_seen").read_text()
    # ...and the command line (which could embed tokens) is not echoed either
    assert _CHILD not in proc.stdout + proc.stderr
    assert "not echoed" in proc.stdout


def test_live_owner_exit3_keeps_arm_and_never_retries(tmp_path):
    proc, arm, attempts, _ = _run(tmp_path, ["3", "0"])
    assert proc.returncode == 0
    assert attempts == 1, "a live owner is not a crash to retry"
    assert arm.exists(), "the arm belongs to the live owner; keep it"
    assert "LIVE owner" in proc.stdout


def test_arm_stop_exit4_honored_without_retry(tmp_path):
    proc, arm, attempts, _ = _run(tmp_path, ["4 rmarm", "0"])
    assert proc.returncode == 0
    assert attempts == 1
    assert not arm.exists()
    assert "clean abort honored" in proc.stdout


def test_real_failure_consumes_arm_and_does_not_retry(tmp_path):
    proc, arm, attempts, _ = _run(tmp_path, ["1", "0"])
    assert proc.returncode == 1
    assert attempts == 1, "exit 1 is a real failure, not a reap -- no retry"
    assert not arm.exists(), "real failures disarm (no money-burning loops)"


def test_signal_death_retries_then_succeeds(tmp_path):
    proc, arm, attempts, _ = _run(tmp_path, ["137", "139", "0"])
    assert proc.returncode == 0
    assert attempts == 3
    assert not arm.exists()
    assert "auto-resuming" in proc.stdout


def test_arm_removed_between_signal_retries_stops_retrying(tmp_path):
    proc, arm, attempts, _ = _run(tmp_path, ["137 rmarm", "0"])
    assert proc.returncode == 0
    assert attempts == 1, "abort beats retry once the arm is gone"
    assert "honoring the abort" in proc.stdout


def test_exhausted_signal_retries_keep_arm_for_next_restart(tmp_path):
    proc, arm, attempts, _ = _run(tmp_path, ["137"] * 6)
    assert proc.returncode == 137
    assert attempts == 6
    assert arm.exists(), "arm survives so the next workflow restart resumes"
    assert "arm file kept so the next workflow restart auto-resumes" in proc.stdout


def test_multiple_lanes_run_sequentially(tmp_path):
    proc, _, attempts, _ = _run(tmp_path, ["0", "0"], lanes=("aaa", "bbb"))
    assert proc.returncode == 0
    assert attempts == 2, "both armed lanes ran"
    assert "lane aaa done" in proc.stdout and "lane bbb done" in proc.stdout


def _run_legacy(tmp_path, legacy_arm=False, doc_state=None):
    """The workflow slot that hosted agree_cot_run was repurposed; a legacy
    .arm-agree-cot (or in_progress campaign doc) must still get executed."""
    arm_dir = tmp_path / "arms"
    arm_dir.mkdir(exist_ok=True)
    legacy = arm_dir / ".arm-agree-cot"
    if legacy_arm:
        legacy.write_text("")
    doc = arm_dir / "agree_cot_campaign.json"
    if doc_state:
        doc.write_text('{"state": "%s"}' % doc_state)
    marker = tmp_path / "ran"
    env = dict(os.environ)
    env.update({
        "LANE_WORKSPACE": str(tmp_path),
        "LANE_ARM_DIR": str(arm_dir),
        "LANE_RETRY_SLEEP": "0",
        "LANE_LEGACY_AGREE_CMD": f'touch "{marker}"',
    })
    proc = subprocess.run(["bash", LAUNCHER], env=env,
                          capture_output=True, text=True, timeout=60)
    return proc, marker, arm_dir


def test_legacy_agree_cot_arm_still_launches_after_workflow_swap(tmp_path):
    proc, marker, arm_dir = _run_legacy(tmp_path, legacy_arm=True)
    assert proc.returncode == 0
    assert "legacy agree-cot arm/campaign detected" in proc.stdout
    assert marker.exists(), "legacy .arm-agree-cot must still run the campaign"
    assert not (arm_dir / ".arm-lane-agree-cot").exists(), \
        "the translated lane arm is consumed on clean exit"


def test_legacy_in_progress_campaign_resumes_without_any_arm(tmp_path):
    proc, marker, _ = _run_legacy(tmp_path, doc_state="in_progress")
    assert proc.returncode == 0
    assert marker.exists(), "an in_progress campaign doc alone must resume"


def test_finished_legacy_campaign_does_not_relaunch(tmp_path):
    proc, marker, _ = _run_legacy(tmp_path, doc_state="done")
    assert proc.returncode == 0
    assert not marker.exists(), "a done campaign must not be relaunched"
    assert "Disarmed lane runner" in proc.stdout


def test_empty_arm_file_is_consumed_and_reported(tmp_path):
    arm_dir = tmp_path / "arms"
    arm_dir.mkdir()
    (arm_dir / ".arm-lane-blank").write_text("")
    env = dict(os.environ)
    env.update({"LANE_WORKSPACE": str(tmp_path), "LANE_ARM_DIR": str(arm_dir),
                "LANE_RETRY_SLEEP": "0"})
    proc = subprocess.run(["bash", LAUNCHER], env=env,
                          capture_output=True, text=True, timeout=60)
    assert proc.returncode == 1
    assert "EMPTY arm file" in proc.stdout
    assert not (arm_dir / ".arm-lane-blank").exists()
