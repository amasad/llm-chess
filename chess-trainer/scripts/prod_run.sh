#!/usr/bin/env bash
# Production entrypoint for the chess VM deployment: webapp server + Lichess
# bridge under one supervisor.
#
# - The webapp server is the deployment's health surface: if it dies, we exit
#   and the platform restarts the whole VM.
# - The Lichess bridge runs in a restart loop. This is load-bearing for two
#   reasons: (1) transient crashes (API errors, wedged streams) recover without
#   a redeploy; (2) during a rolling redeploy the old instance still holds the
#   single-bridge lease, so the new bridge's first acquire is DENIED by design
#   -- the loop retries until the old lease goes stale and takeover succeeds.
set -u
cd "$(dirname "$0")/../.."   # workspace root, same cwd the run command used
export PYTHONPATH=chess-trainer

BOT_RETRY_SECS="${BOT_RETRY_SECS:-60}"

term() {
  kill "$WEB_PID" 2>/dev/null
  [ -n "${BOT_LOOP_PID:-}" ] && kill "$BOT_LOOP_PID" 2>/dev/null
  exit 0
}
trap term TERM INT

CHESS_STATIC_DIR=artifacts/chess/dist/public python -m chess_trainer.webapp.server &
WEB_PID=$!

(
  while true; do
    python -u -m chess_trainer.lichess_bot
    rc=$?
    echo "[prod-run] lichess bridge exited (rc=$rc); retrying in ${BOT_RETRY_SECS}s" >&2
    sleep "$BOT_RETRY_SECS"
  done
) &
BOT_LOOP_PID=$!

wait "$WEB_PID"
rc=$?
echo "[prod-run] webapp server exited (rc=$rc); shutting down" >&2
kill "$BOT_LOOP_PID" 2>/dev/null
exit "$rc"
