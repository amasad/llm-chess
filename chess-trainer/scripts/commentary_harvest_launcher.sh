#!/usr/bin/env bash
# NOTE (task #560): no dedicated workflow hosts this launcher anymore. To
# re-run it durably, ride the generic Lane Runner workflow:
#     printf '%s\n' 'bash chess-trainer/scripts/commentary_harvest_launcher.sh' > chess-trainer/artifacts/.arm-lane-commentary-harvest
#     # (plus this launcher's own arm file below), then restart "Lane Runner".
# Arm-file launcher for the task #482 commentary supply harvest.
#
# Armed by writing the phase list into the arm file (or "all"):
#     echo "archives,twic,index" > chess-trainer/artifacts/.arm-commentary-harvest
#     # then restart the workflow that hosts this launcher
#
# Ownership (task #504): the harvest run acquires the standard single-writer
# lease before any side effect. Exit-code contract with the child:
#     0  clean finish            -> arm file consumed, launcher exits 0
#     3  live owner holds lease  -> do NOT retry; arm kept for the owner
#     4  arm removed mid-run     -> clean abort honored; no retry
#  else  crash                   -> retried up to 8 times from the phase
#                                   markers; abort honored between attempts
#
# Abort: `rm` the arm file. The child polls it (HARVEST_ARM_FILE) at phase
# boundaries and inside the long loops, pushes its append-only logs, and
# exits 4 at the next safe boundary -- removal acts mid-run, not just at the
# next restart.
#
# Every phase is marker-resumable (artifacts/commentary_harvest/phase_*.done)
# and every long phase resumes inside itself (per-file downloads, append-only
# graded logs), so a reaped or rebooted launcher picks up where it stopped.
# The arm file is retained until a clean exit so a container restart
# auto-resumes.
set -u
cd /home/runner/workspace || exit 1

# HARVEST_ARM_PATH exists for the supervisor tests; production always uses
# the default path (the Scale 5x Confirm workflow arms exactly this file).
A=${HARVEST_ARM_PATH:-chess-trainer/artifacts/.arm-commentary-harvest}
if [ ! -f "$A" ]; then
  echo "Disarmed launcher: echo '<phase,phase,...>' (or 'all') > $A, then restart this workflow."
  exit 0
fi
export HARVEST_ARM_FILE="$A"

# Line 1 is the phase list; any further "KEY=VALUE" lines are exported, so a
# re-arm can change one phase's behaviour (INDEX_REBUILD=1, caps, budgets)
# without editing this script or the workflow command.
read -r PHASES < "$A"
PHASES=${PHASES:-all}
while IFS= read -r LINE; do
  case "$LINE" in
    [A-Z_]*=*) export "${LINE?}"; echo "env: ${LINE%%=*}=${LINE#*=}" ;;
  esac
done < <(tail -n +2 "$A")
if [ "$PHASES" = "all" ]; then
  unset HARVEST_PHASES
else
  export HARVEST_PHASES="$PHASES"
fi

# Honest fresh-vs-resume label: what decides between them is real progress
# state (phase markers), not the arm file's age. Completed phases will be
# skipped on this start unless HARVEST_FORCE re-runs them.
# (HARVEST_MARKER_DIR override exists for the supervisor tests.)
MD=${HARVEST_MARKER_DIR:-chess-trainer/artifacts/commentary_harvest}
NDONE=$(ls "$MD"/phase_*.done 2>/dev/null | wc -l | tr -d ' ')
if [ "${NDONE:-0}" -gt 0 ]; then
  echo "------------------------------------------------------------------"
  echo "RESUMING: $NDONE phase marker(s) already present -- completed phases"
  echo "will be skipped (set HARVEST_FORCE=<phase,...> to redo). rm $A to abort."
  echo "------------------------------------------------------------------"
else
  echo "fresh start: no phase markers present"
fi
echo "armed: commentary supply harvest [${HARVEST_PHASES:-all}]"
echo "arm file retained until clean exit; rm $A stops the run at the next safe boundary"

SLEEP=${HARVEST_RETRY_SLEEP:-60}
RC=0
for i in 1 2 3 4 5 6 7 8; do
  PYTHONPATH=chess-trainer python -u -m chess_trainer.commentary_harvest_run 2>&1
  RC=$?
  if [ $RC -eq 0 ]; then break; fi
  if [ $RC -eq 3 ]; then
    echo "supervisor: a LIVE harvester owns the run lease -- not starting a second."
    echo "supervisor: arm file kept for the live owner; exiting cleanly."
    exit 0
  fi
  if [ $RC -eq 4 ]; then
    echo "supervisor: arm file removed -- clean abort honored (no retry)."
    rm -f "$A"
    exit 0
  fi
  if [ ! -f "$A" ]; then
    echo "supervisor: harvest exited $RC but the arm file is gone -- honoring the abort (no retry)."
    exit 0
  fi
  echo "supervisor: harvest exited $RC (attempt $i/8) -- resuming from the phase markers in ${SLEEP}s"
  sleep "$SLEEP"
done

if [ $RC -eq 0 ]; then
  rm -f "$A"
  echo "launcher done (exit $RC); arm file consumed"
else
  echo "supervisor: exiting $RC -- arm file kept so the next workflow restart auto-resumes"
fi
exit $RC
