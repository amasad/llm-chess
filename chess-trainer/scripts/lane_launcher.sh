#!/usr/bin/env bash
# lane_launcher.sh -- generic workflow-ridden arm-file supervisor (task #560).
#
# Why: ad-hoc background processes (nohup/setsid) get silently reaped in this
# environment; only workflow-managed processes survive, and even workflows die
# on container reboots. The durable pattern (proven by the Wide Bench / Elo
# Ladder launchers and the task-548 GPU relay) is an arm-file supervisor that
# RIDES A WORKFLOW and retains its arm file until a clean exit, so any reap or
# reboot auto-resumes on the next workflow (re)start with no manual recovery.
#
# This script generalizes that pattern so future one-shot lanes (checkpoint
# relays, verdict supervisors, re-armed closed campaigns) never need a new
# workflow slot or a nohup. It is hosted by the "Lane Runner" workflow.
#
# Arming a lane:
#     printf '%s\n' 'PYTHONPATH=chess-trainer python -u -m chess_trainer.my_run' \
#         > chess-trainer/artifacts/.arm-lane-<name>
#     # optional KEY=VALUE lines after line 1 are exported to the child
#     # (never put secrets in an arm file -- only variable NAMES are logged,
#     #  but the file itself is plain disk state; real credentials belong in
#     #  the workflow / Replit environment)
#     # then restart the "Lane Runner" workflow
#
# Contract per lane (re-arm-until-clean-exit, matching the Wide Bench/Elo
# Ladder convention):
#     exit 0        clean finish        -> arm file consumed
#     exit 3        live owner holds the run lease -> arm KEPT for the owner,
#                                          lane reported clean (no retry)
#     exit 4        arm removed mid-run -> clean abort honored (no retry)
#     exit 1..127   real failure        -> arm file consumed (money-burning
#                                          retry loops stay prevented)
#     exit >=128    signal death (reap) -> retried up to 6 times from the
#                                          lane's own caches; if the launcher
#                                          itself is reaped or retries run out,
#                                          the arm file SURVIVES so the next
#                                          workflow restart auto-resumes
#
# Abort: rm the arm file. The child sees it via $LANE_ARM_FILE (poll it at
# safe boundaries and exit 4), and the supervisor stops retrying once it is
# gone. Multiple armed lanes run sequentially in name order.
set -u
cd "${LANE_WORKSPACE:-/home/runner/workspace}" || exit 1
D=${LANE_ARM_DIR:-chess-trainer/artifacts}
SLEEP=${LANE_RETRY_SLEEP:-15}

# Legacy Agreement CoT compatibility: this workflow slot used to host
# chess_trainer.agree_cot_run directly. That module still guards itself via
# its own arm file (.arm-agree-cot) and resumes an in_progress campaign with
# no arm at all, so translate either legacy signal into a lane arm; the
# module's own guard remains the authority on whether anything actually runs.
LEGACY_AGREE=${LANE_LEGACY_AGREE_ARM:-$D/.arm-agree-cot}
LEGACY_AGREE_DOC=${LANE_LEGACY_AGREE_DOC:-$D/agree_cot_campaign.json}
if { [ -f "$LEGACY_AGREE" ] || grep -q '"state": "in_progress"' "$LEGACY_AGREE_DOC" 2>/dev/null; } \
    && [ ! -f "$D/.arm-lane-agree-cot" ]; then
  printf '%s\n' "${LANE_LEGACY_AGREE_CMD:-PYTHONPATH=chess-trainer python -u -m chess_trainer.agree_cot_run}" \
    > "$D/.arm-lane-agree-cot"
  echo "legacy agree-cot arm/campaign detected -- created $D/.arm-lane-agree-cot to keep it runnable"
fi

shopt -s nullglob
ARMS=("$D"/.arm-lane-*)
shopt -u nullglob
if [ ${#ARMS[@]} -eq 0 ]; then
  echo "Disarmed lane runner: no $D/.arm-lane-* files."
  echo "Arm one: printf '<command>\\n' > $D/.arm-lane-<name>, then restart this workflow."
  exit 0
fi

OVERALL=0
for A in "${ARMS[@]}"; do
  [ -f "$A" ] || continue
  LANE=${A##*/.arm-lane-}
  # `read` returns nonzero at EOF when the final line has no newline, while
  # still assigning that valid line to CMD.  Preserve it; only a genuinely
  # zero-byte/blank first line is an empty arm.
  CMD=""
  IFS= read -r CMD < "$A" || true
  if [ -z "${CMD:-}" ]; then
    echo "lane $LANE: EMPTY arm file (line 1 must be the command) -- consuming it"
    rm -f "$A"
    OVERALL=1
    continue
  fi
  ENVLINES=()
  while IFS= read -r LINE || [ -n "$LINE" ]; do
    case "$LINE" in
      # Log only the NAME, never the value: arm-file env lines end up in the
      # workflow console otherwise. (Real secrets should not travel via arm
      # files at all -- put them in the workflow/Replit environment.)
      [A-Z_]*=*) ENVLINES+=("$LINE"); echo "lane $LANE env: ${LINE%%=*}=<set>" ;;
    esac
  done < <(tail -n +2 "$A")

  NOW=$(date +%s); MT=$(stat -c %Y "$A" 2>/dev/null || echo "$NOW"); AGE=$(((NOW-MT)/60))
  if [ "$AGE" -ge 30 ]; then
    echo "------------------------------------------------------------------"
    echo "RESUMING previously-armed lane '$LANE' (arm file is $AGE min old) -- rm $A to abort"
    echo "------------------------------------------------------------------"
  else
    echo "fresh arm: lane '$LANE' (armed $AGE min ago)"
  fi
  # Do not echo the command itself: line 1 could embed tokens/URLs; the arm
  # file on disk is the source of truth for what will run.
  echo "lane $LANE command: (line 1 of $A -- not echoed)"
  echo "arm file retained until clean exit; rm $A stops the lane at its next safe boundary"

  RC=0
  for i in 1 2 3 4 5 6; do
    LANE_ARM_FILE="$A" env ${ENVLINES[@]+"${ENVLINES[@]}"} bash -c "$CMD" 2>&1
    RC=$?
    if [ "$RC" -lt 128 ]; then break; fi
    if [ ! -f "$A" ]; then
      echo "lane $LANE: arm file removed mid-run -- honoring the abort, not retrying"
      RC=0
      break
    fi
    echo "lane $LANE supervisor: child died with signal exit $RC (attempt $i/6) -- auto-resuming in ${SLEEP}s"
    sleep "$SLEEP"
  done

  if [ "$RC" -eq 3 ]; then
    echo "lane $LANE: a LIVE owner holds the run lease -- arm file kept for the owner; lane clean"
    RC=0
  elif [ "$RC" -eq 4 ]; then
    echo "lane $LANE: clean abort honored (arm removed mid-run)"
    rm -f "$A"
    RC=0
  elif [ "$RC" -lt 128 ]; then
    rm -f "$A"
    echo "lane $LANE done (exit $RC); arm file consumed"
  else
    echo "lane $LANE supervisor: exhausted retries at signal exit $RC -- arm file kept so the next workflow restart auto-resumes"
  fi
  [ "$RC" -ne 0 ] && OVERALL=$RC
done
exit "$OVERALL"
