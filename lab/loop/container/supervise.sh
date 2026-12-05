#!/bin/bash
# Inside the agent's container: start the lab server, then keep the agent's loop running except on days it is paused
# (/control/paused-YYYY-MM-DD, written by the spend watchdog outside) or when /control/stop exists.
set -uo pipefail
export HOME=/work/home PATH=/opt/lab/bin:/usr/local/bin:/usr/bin:/bin THE_LAB_API_URL=http://127.0.0.1:$LAB_PORT/api/v1
cd /work/harness-lab
the-lab . --host 0.0.0.0 --port "$LAB_PORT" > /work/home/lab-server.log 2>&1 &
SERVER=$!
for i in $(seq 60); do curl -s -o /dev/null -u "$THE_LAB_USER:$THE_LAB_PASSWORD" "http://127.0.0.1:$LAB_PORT/" && break; sleep 2; done
echo "$(date -u +%FT%TZ) lab server up on port $LAB_PORT"
AGENT=
while kill -0 "$SERVER" 2>/dev/null; do
  day=$(date -u +%F)
  if [ -f "/control/paused-$day" ] || [ -f /control/stop ]; then
    if [ -n "$AGENT" ] && kill -0 "$AGENT" 2>/dev/null; then
      echo "$(date -u +%FT%TZ) pausing the agent ($( [ -f /control/stop ] && echo stop flag || echo daily spend cap))"
      pkill -TERM -P "$AGENT" 2>/dev/null; kill -TERM "$AGENT" 2>/dev/null; AGENT=
    fi
  elif [ -z "$AGENT" ] || ! kill -0 "$AGENT" 2>/dev/null; then
    echo "$(date -u +%FT%TZ) starting the agent loop"
    the-lab-agent loop -d "$LAB_INTERVAL" --model "$LAB_MODEL" --port "$LAB_PORT" .the_lab/PROMPT.md >> /work/home/agent-loop.log 2>&1 &
    AGENT=$!
  fi
  sleep 60
done
echo "$(date -u +%FT%TZ) lab server exited"
