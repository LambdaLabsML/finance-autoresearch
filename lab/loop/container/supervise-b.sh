#!/bin/bash
# Inside agent B's container: keep agent B's loop running (role b, on agent A's lab server at $LAB_URL) except while
# paused (/control/paused-YYYY-MM-DD from agent B's spend watchdog) or when /control/stop exists.
set -uo pipefail
export HOME=/work/home PATH=/opt/lab/bin:/usr/local/bin:/usr/bin:/bin THE_LAB_API_URL=$LAB_URL
cd /work/harness-lab
for i in $(seq 60); do curl -s -o /dev/null -u "$THE_LAB_USER:$THE_LAB_PASSWORD" "${LAB_URL%/api/v1}/" && break; sleep 5; done
echo "$(date -u +%FT%TZ) lab server at $LAB_URL"
AGENT=
while :; do
  day=$(date -u +%F)
  if [ -f "/control/paused-$day" ] || [ -f /control/stop ]; then
    if [ -n "$AGENT" ] && kill -0 "$AGENT" 2>/dev/null; then
      echo "$(date -u +%FT%TZ) pausing agent B ($( [ -f /control/stop ] && echo stop flag || echo daily spend cap))"
      pkill -TERM -P "$AGENT" 2>/dev/null; kill -TERM "$AGENT" 2>/dev/null; AGENT=
    fi
  elif [ -z "$AGENT" ] || ! kill -0 "$AGENT" 2>/dev/null; then
    echo "$(date -u +%FT%TZ) starting agent B's loop"
    the-lab-agent loop -d "$LAB_INTERVAL" --model "$LAB_MODEL" --url "$LAB_URL" --role b .the_lab/PROMPT.b.md >> /work/home/agent-loop.log 2>&1 &
    AGENT=$!
  fi
  sleep 60
done
