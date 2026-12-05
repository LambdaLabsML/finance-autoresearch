#!/bin/bash
# Agent B's experiment script under protocol v1 (2026-11-16): like request_score.sh, but the request is marked for agent
# B's held B200s ("gpu": "b200"), which only the helper started with LOOP_TAKE=b200 takes. The operator copies it into
# the agents' clone as .the_lab/bin/request_score_b200 (agent B's instructions name that path). Use it with the
# experiment requirement tags ["b200"]:   bash .the_lab/bin/request_score_b200 <stage>
set -euo pipefail
STAGE=${1:?stage: screen, confirm, more or final}
REQUESTS=${LOOP_REQUESTS:-/requests} RESULTS=${LOOP_RESULTS:-/visible/results}
case $STAGE in screen|confirm|more|final) ;; *) echo "unknown stage $STAGE" >&2; exit 2 ;; esac
git diff --quiet HEAD -- || { echo "uncommitted changes: commit the harness change first" >&2; exit 2; }
SHA=$(git rev-parse HEAD)
ID=${SHA:0:12}-$STAGE-b200-$(date -u +%m%dT%H%M%S)-$$
printf '{"id": "%s", "sha": "%s", "stage": "%s", "gpu": "b200"}\n' "$ID" "$SHA" "$STAGE" > "$REQUESTS/.$ID.tmp"
mv "$REQUESTS/.$ID.tmp" "$REQUESTS/$ID.json"
echo "requested $STAGE for ${SHA:0:12} on agent B's B200s (request $ID); a pass takes about 30 to 60 minutes"
while [ ! -f "$RESULTS/$ID.done" ]; do sleep 30; done
cat "$RESULTS/$ID.log" 2>/dev/null || true
tail -1 "$RESULTS/$ID.metrics"
[ "$(cat "$RESULTS/$ID.done")" = 0 ]
