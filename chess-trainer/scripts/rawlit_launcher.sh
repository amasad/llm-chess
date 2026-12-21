#!/usr/bin/env bash
# NOTE (task #560): no dedicated workflow hosts this launcher anymore. To
# re-run it durably, ride the generic Lane Runner workflow:
#     printf '%s\n' 'bash chess-trainer/scripts/rawlit_launcher.sh' > chess-trainer/artifacts/.arm-lane-rawlit
#     # (plus this launcher's own arm file below), then restart "Lane Runner".
# rawlit campaign launcher -- task #522 (docs/research/RAWLIT_PREREG.md).
#
# Raw chess-literature pretraining stage before terse SFT: three arms
# (control / rawstage / treat) trained serially from fresh Qwen3-8B, then the
# pre-registered wide-bench decision. Arm-file gated so a workflow restart
# (package installs reboot every workflow) cannot double-launch; the campaign
# itself is durable (campaign doc + per-arm trainer resume), so the
# supervisor loop just re-enters it after transient provider crashes.
cd /home/runner/workspace || exit 1
A=chess-trainer/artifacts/.arm-rawlit
C=chess-trainer/artifacts/rawlit_campaign.json
if [ ! -f "$A" ] && ! grep -q '"state": "in_progress"' "$C" 2>/dev/null; then
  echo "Disarmed launcher: touch $A, then restart this workflow."
  exit 0
fi
if [ -f "$A" ]; then
  NOW=$(date +%s); MT=$(stat -c %Y "$A" 2>/dev/null || echo "$NOW"); AGE=$(((NOW-MT)/60))
  echo "armed: rawlit raw-literature pretraining campaign (arm file ${AGE} min old)"
else
  echo "resuming in-progress rawlit campaign (no arm file) -- see $C"
fi
export SFT_PIPELINE_DEPTH=${SFT_PIPELINE_DEPTH:-16}
RC=0
for i in 1 2 3 4 5 6; do
  PYTHONPATH=chess-trainer python -u -m chess_trainer.rawlit_run 2>&1
  RC=$?
  [ $RC -eq 0 ] && break
  echo "supervisor: rawlit campaign exited $RC (attempt $i/6) -- resuming in 180s"
  sleep 180
done
exit $RC
