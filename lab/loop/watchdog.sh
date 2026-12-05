#!/bin/bash
# Outside the container (on the login node): every 2 minutes, total the loop agent's own API spend in the current
# budget period from its Claude Code session logs, and pause it until the period ends once it reaches the cap ($50 since
# 2026-11-13). Judging is not counted. A period is 24 hours from the time in $LOOP_ROOT/control/period_start (UTC, e.g.
# 2026-11-12T17:40:00Z; the operator reset it then); without that file, periods are UTC days. While paused, the flags the
# container's supervisor reads (control/paused-YYYY-MM-DD, today's and tomorrow's UTC date) are kept; when a new
# period starts they are removed. Logs to state/spend.log. One watchdog per agent: LOOP_ROOT is that agent's loop folder
# (agent B: LOOP_ROOT_B), LOOP_SESSIONS its ~/.claude/projects (default $LOOP_AGENT_HOME/.claude/projects).
set -uo pipefail
CAP=${LOOP_DAILY_CAP_USD:-50}   # $30 until 2026-11-13, then $50
LOOP_ROOT=${LOOP_ROOT:?set LOOP_ROOT, the loop folder of this agent}
SESSIONS=${LOOP_SESSIONS:-${LOOP_AGENT_HOME:?set LOOP_SESSIONS or LOOP_AGENT_HOME}/.claude/projects}
HERE=$(cd "$(dirname "$0")" && pwd)
C=$LOOP_ROOT/control
mkdir -p "$C"
period() {  # prints "start end" of the current period
  python3 -I - "$C/period_start" <<'PY'
import sys
from datetime import datetime, timedelta, timezone
now = datetime.now(timezone.utc)
try:
    anchor = datetime.strptime(open(sys.argv[1]).read().strip(), "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
except (OSError, ValueError):
    anchor = now.replace(hour=0, minute=0, second=0, microsecond=0)
start = anchor + timedelta(days=(now - anchor) // timedelta(days=1))
f = "%Y-%m-%dT%H:%M:%SZ"
print(start.strftime(f), (start + timedelta(days=1)).strftime(f))
PY
}
current=
while :; do
  read -r start end < <(period)
  if [ "$start" != "$current" ]; then
    current=$start
    rm -f "$C"/paused-*
    echo "$(date -u +%FT%TZ) budget period $start to $end (cap \$$CAP)" >> "$LOOP_ROOT/state/spend.log"
  fi
  line=$(python3 -I "$HERE/spend.py" "$SESSIONS" "$start" "$end" 2>/dev/null || echo '{"usd": 0}')
  echo "$(date -u +%FT%TZ) $line" >> "$LOOP_ROOT/state/spend.log"
  usd=$(python3 -I -c 'import json,sys; print(json.loads(sys.argv[1]).get("usd", 0))' "$line")
  if python3 -I -c 'import sys; sys.exit(0 if float(sys.argv[1]) >= float(sys.argv[2]) else 1)' "$usd" "$CAP"; then
    [ -f "$C/paused-$(date -u +%F)" ] || echo "$(date -u +%FT%TZ) cap reached: \$$usd of \$$CAP; paused until $end" >> "$LOOP_ROOT/state/spend.log"
    touch "$C/paused-$(date -u +%F)" "$C/paused-$(date -u -d tomorrow +%F)"
  fi
  sleep 120
done
