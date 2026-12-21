"""The harvest launcher honors the ownership exit-code contract (task #504).

The supervisor retry loop used to treat every non-zero exit as a crash worth
eight retries, and the fresh-vs-resume banner was decided by the arm file's
mtime -- pure cosmetics. The contract now:

* exit 0  -> arm consumed, launcher exits 0;
* exit 3  -> a LIVE owner holds the lease: no retry, arm KEPT for the owner;
* exit 4  -> arm removed mid-run: clean abort honored, no retry;
* other   -> retried, but an arm file that vanished between attempts stops
  the retry loop (abort beats retry);
* the banner reports real progress state (phase markers), not arm age.

The child process is a PATH-shimmed fake ``python`` driven by a per-attempt
exit-code plan, so these tests never touch the real harvest, the real arm
path, or the network.
"""

from __future__ import annotations

import os
import subprocess

import pytest

LAUNCHER = os.path.abspath("chess-trainer/scripts/commentary_harvest_launcher.sh")

_SHIM = """#!/usr/bin/env bash
S="$SHIM_STATE_DIR"
N=$(cat "$S/count" 2>/dev/null || echo 0)
N=$((N+1))
echo "$N" > "$S/count"
{
  echo "attempt=$N"
  echo "arm=${HARVEST_ARM_FILE:-<unset>}"
  echo "phases=${HARVEST_PHASES:-<unset>}"
  echo "knob=${TEST_HARVEST_KNOB:-<unset>}"
} >> "$S/env_seen"
LINE=$(sed -n "${N}p" "$S/plan")
[ -z "$LINE" ] && LINE=0
CODE=${LINE%% *}
case "$LINE" in
  *" rmarm") rm -f "$HARVEST_ARM_FILE" ;;
esac
exit "$CODE"
"""


def _run(tmp_path, plan, arm_text="all\n", markers=0, arm_exists=True):
    state = tmp_path / "shim"
    state.mkdir(exist_ok=True)
    (state / "plan").write_text("\n".join(plan) + "\n")
    (state / "count").write_text("0\n")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    shim = bin_dir / "python"
    shim.write_text(_SHIM)
    shim.chmod(0o755)
    arm = tmp_path / "arm-test"
    if arm_exists:
        arm.write_text(arm_text)
    mdir = tmp_path / "markers"
    mdir.mkdir(exist_ok=True)
    for i in range(markers):
        (mdir / f"phase_m{i}.done").write_text("{}")
    env = dict(os.environ)
    env.update({
        "PATH": f"{bin_dir}:{env['PATH']}",
        "HARVEST_ARM_PATH": str(arm),
        "HARVEST_MARKER_DIR": str(mdir),
        "HARVEST_RETRY_SLEEP": "0",
        "SHIM_STATE_DIR": str(state),
    })
    proc = subprocess.run(["bash", LAUNCHER], env=env,
                          capture_output=True, text=True, timeout=120)
    attempts = int((state / "count").read_text().strip())
    return proc, arm, attempts, state


def test_disarmed_launcher_exits_quietly(tmp_path):
    proc, _, attempts, _ = _run(tmp_path, ["0"], arm_exists=False)
    assert proc.returncode == 0
    assert "Disarmed launcher" in proc.stdout
    assert attempts == 0


def test_clean_finish_consumes_arm_and_exports_contract(tmp_path):
    proc, arm, attempts, state = _run(
        tmp_path, ["0"], arm_text="p1,p2\nTEST_HARVEST_KNOB=xyz\n")
    assert proc.returncode == 0
    assert attempts == 1
    assert not arm.exists(), "a clean finish consumes the arm file"
    assert "arm file consumed" in proc.stdout
    assert "fresh start: no phase markers" in proc.stdout
    seen = (state / "env_seen").read_text()
    assert f"arm={arm}" in seen, "child must see HARVEST_ARM_FILE for polling"
    assert "phases=p1,p2" in seen
    assert "knob=xyz" in seen, "KEY=VALUE arm lines must still be exported"


def test_live_owner_exit3_keeps_arm_and_never_retries(tmp_path):
    proc, arm, attempts, _ = _run(tmp_path, ["3", "0"])
    assert proc.returncode == 0
    assert attempts == 1, "a live owner is not a crash to retry"
    assert arm.exists(), "the arm belongs to the live owner; keep it"
    assert "LIVE harvester" in proc.stdout


def test_arm_stop_exit4_honored_without_retry(tmp_path):
    proc, arm, attempts, _ = _run(tmp_path, ["4", "0"])
    assert proc.returncode == 0
    assert attempts == 1
    assert not arm.exists()
    assert "clean abort honored" in proc.stdout


def test_crash_retries_then_succeeds(tmp_path):
    proc, arm, attempts, _ = _run(tmp_path, ["1", "1", "0"])
    assert proc.returncode == 0
    assert attempts == 3
    assert not arm.exists()
    assert "resuming from the phase markers" in proc.stdout


def test_arm_removed_between_crash_attempts_stops_retrying(tmp_path):
    proc, arm, attempts, _ = _run(tmp_path, ["1 rmarm", "0"])
    assert proc.returncode == 0
    assert attempts == 1, "abort beats retry once the arm is gone"
    assert "honoring the abort" in proc.stdout


def test_resume_banner_counts_phase_markers_not_arm_age(tmp_path):
    proc, _, _, _ = _run(tmp_path, ["0"], markers=2)
    assert "RESUMING: 2 phase marker(s) already present" in proc.stdout


def test_exhausted_retries_keep_arm_for_next_restart(tmp_path):
    proc, arm, attempts, _ = _run(tmp_path, ["1"] * 8)
    assert proc.returncode == 1
    assert attempts == 8
    assert arm.exists(), "arm survives so the next workflow restart resumes"
    assert "arm file kept so the next workflow restart auto-resumes" in proc.stdout
