#!/bin/bash
# (Copy for the agents' containers, which mount this folder read-only at /trusted: bash /trusted/request_score.sh ...)
# The loop's experiment script, run inside the agent's container: ask the scoring helper outside the container to
# score this commit, wait, and print its metrics line.
#
#   lab/loop/request_score.sh screen | probe FILE   (protocol v2; v1 also had confirm, remeasure, final, paired)
#
# The helper (lab/loop/score_daemon.sh, on the B200 login node) runs the practice pass on the GH200, grades it, and
# applies the keep-or-drop rule. It refuses commits that change anything outside harness/. Transcripts and per-question
# scores appear under /visible/<run>/ when it is done.
set -euo pipefail
STAGE=${1:?stage: screen, confirm, remeasure, final or paired}
REQUESTS=${LOOP_REQUESTS:-/requests} RESULTS=${LOOP_RESULTS:-/visible/results}
case $STAGE in screen|confirm|more|remeasure|final|paired|probe) ;; *) echo "unknown stage $STAGE" >&2; exit 2 ;; esac
# probe FILE: a quick check on analysis-half questions you choose (protocol v2): FILE lists their ids, one per line.
if [ "$STAGE" = probe ]; then QFILE=${2:?probe needs a file of analysis-half question ids, one per line}; [ -f "$QFILE" ] || { echo "no $QFILE" >&2; exit 2; }; fi
git diff --quiet HEAD -- || { echo "uncommitted changes: commit the harness change first" >&2; exit 2; }
SHA=$(git rev-parse HEAD)
ID=${SHA:0:12}-$STAGE-$(date -u +%m%dT%H%M%S)-$$
[ "$STAGE" = probe ] && grep -o '[A-Za-z0-9_-]*' "$QFILE" | head -200 > "$REQUESTS/$ID.questions"
printf '{"id": "%s", "sha": "%s", "stage": "%s"}\n' "$ID" "$SHA" "$STAGE" > "$REQUESTS/.$ID.tmp"
mv "$REQUESTS/.$ID.tmp" "$REQUESTS/$ID.json"
echo "requested $STAGE for ${SHA:0:12} (request $ID); a pass takes about 30 to 60 minutes"
while [ ! -f "$RESULTS/$ID.done" ]; do sleep 30; done
cat "$RESULTS/$ID.log" 2>/dev/null || true
tail -1 "$RESULTS/$ID.metrics"
[ "$(cat "$RESULTS/$ID.done")" = 0 ]
