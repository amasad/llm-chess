#!/usr/bin/env bash
# NOTE (task #560): no dedicated workflow hosts this launcher anymore. To
# re-run it durably, ride the generic Lane Runner workflow:
#     printf '%s\n' 'bash chess-trainer/scripts/rawlit_rebench_launcher.sh' > chess-trainer/artifacts/.arm-lane-rawlit-rebench
#     # (plus this launcher's own arm file below), then restart "Lane Runner".
# rawlit wider-rebench launcher -- task #547 (RAWLIT_PREREG.md, #547 section).
#
# One-shot 300-game/arm re-bench of the banked rawlit endpoint checkpoints.
# Arm-file gated so a workflow restart (package installs reboot every
# workflow) cannot double-launch; the bench lanes resume from game caches, so
# the supervisor loop just re-enters after transient provider crashes.
cd /home/runner/workspace || exit 1
A=chess-trainer/artifacts/.arm-rawlit-rebench
C=chess-trainer/artifacts/rawlit_rebench.json
if [ ! -f "$A" ] && ! grep -q '"state": "in_progress"' "$C" 2>/dev/null; then
  echo "Disarmed launcher: touch $A, then restart this workflow."
  exit 0
fi
if [ -f "$A" ]; then
  NOW=$(date +%s); MT=$(stat -c %Y "$A" 2>/dev/null || echo "$NOW"); AGE=$(((NOW-MT)/60))
  echo "armed: rawlit wider re-bench (arm file ${AGE} min old)"
  rm -f "$A"
else
  echo "resuming in-progress rawlit re-bench (no arm file) -- see $C"
fi
RC=0
for i in 1 2 3 4 5 6; do
  PYTHONPATH=chess-trainer python -u -m chess_trainer.rawlit_rebench 2>&1
  RC=$?
  [ $RC -eq 0 ] && break
  echo "supervisor: rebench exited $RC (attempt $i/6) -- resuming in 180s"
  sleep 180
done
exit $RC
