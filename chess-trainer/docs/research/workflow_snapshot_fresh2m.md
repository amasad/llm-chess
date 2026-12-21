# Snapshot of the 'Fresh 2M Run' workflow (removed 2026-08-09 to free a slot for GPU Relay, task #548)

Restore with this exact command if the lane is ever re-armed:

```
cd /home/runner/workspace; A=chess-trainer/artifacts/.arm-fresh2m; C=chess-trainer/artifacts/fresh2m_campaign.json; if [ ! -f "$A" ] && ! grep -q '"state": "in_progress"' "$C" 2>/dev/null; then echo "Disarmed launcher: touch $A, then restart this workflow."; exit 0; fi; if [ -f "$A" ]; then NOW=$(date +%s); MT=$(stat -c %Y "$A" 2>/dev/null || echo $NOW); AGE=$((NOW-MT)); if [ $AGE -ge 1800 ]; then echo "------------------------------------------------------------------"; echo "RESUMING a previously-armed fresh-only 2M run (arm file is $((AGE/60)) min old) -- rm $A to abort"; echo "------------------------------------------------------------------"; else echo "armed: fresh-only 2M continuation (arm file $((AGE/60)) min old)"; fi; fi; export SFT_PIPELINE_DEPTH=${SFT_PIPELINE_DEPTH:-16}; RC=0; for i in 1 2 3 4 5 6 7 8; do PYTHONPATH=chess-trainer python -u -m chess_trainer.fresh2m_run 2>&1; RC=$?; if [ $RC -eq 0 ]; then break; fi; echo "supervisor: fresh2m exited $RC (attempt $i/8) -- resuming the in-flight campaign in 180s"; sleep 180; done; exit $RC
```
