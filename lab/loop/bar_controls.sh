#!/bin/bash
# Bar runs (2026-11-16 21:30, option 2): every 6 hours, 3 fresh tries of the bar's code on each GPU type. They
# grow the bar's pooled tries and serve as the drift check (record reports drift_z against the rest of the pool).
# Checks every 10 minutes; a GPU type whose bar has no unselected try in the last 6 hours gets a control request (at
# most one in flight per type, retried after 3 hours).
#   bar_controls.sh   (protocol v1, from the trusted checkout; runs until killed; log on stdout)
# Settings (environment): LOOP_ROOT (its requests/ folder takes both GPU types' requests), LOOP_STATE (default
# $LOOP_ROOT/state).
STATE=${LOOP_STATE:-${LOOP_ROOT:?}/state}
declare -A REQ=([gh200]=$LOOP_ROOT/requests [b200]=$LOOP_ROOT/requests)
PY=(python3 -I "$(cd "$(dirname "$0")" && pwd)/loop_state.py")
while :; do
  for gpu in gh200 b200; do
    [ -d "${REQ[$gpu]}" ] || continue
    if [ "$gpu" = b200 ] && ! squeue -h -u "$(id -un)" -n lab-b-holder -t RUNNING | grep -q .; then continue; fi
    read -r sha last < <("${PY[@]}" last-fresh "$STATE" "$gpu")
    [ -n "$sha" ] && [ "$sha" != start ] || continue
    now=$(date +%s); mark=$STATE/control-pending-$gpu
    [ $((now - last)) -lt 21600 ] && { rm -f "$mark"; continue; }
    [ -f "$mark" ] && [ $((now - $(stat -c %Y "$mark"))) -lt 10800 ] && continue
    touch "$STATE/control-$sha-$gpu" "$mark"
    id=${sha:0:12}-control-$gpu-$(date -u +%m%dT%H%M%S)-bar
    printf '{"id": "%s", "sha": "%s", "stage": "control", "gpu": "%s"}\n' "$id" "$sha" "$gpu" > "${REQ[$gpu]}/.$id.tmp"
    mv "${REQ[$gpu]}/.$id.tmp" "${REQ[$gpu]}/$id.json"
    echo "$(date -u +%FT%TZ) $gpu: bar ${sha:0:12} last unselected try $(( (now - last) / 60 )) min ago; queued $id"
  done
  sleep 600
done
