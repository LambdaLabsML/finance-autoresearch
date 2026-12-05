#!/bin/bash
# The loop's scoring helper: runs on the login node, outside the agents' containers, from a trusted checkout.
#
#   LOOP_CLUSTER=gh200 lab/loop/score_daemon.sh LOOP_REPO     protocol v1: one helper per GPU type (LOOP_TAKE picks
#                                                            which requests); helpers share the request folder and
#                                                            claim each request atomically
#   LOOP_TAKE=any LOOP_CLUSTER=v2 LOOP_EVALUATE=v2/evaluate_v2.sh lab/loop/score_daemon.sh LOOP_REPO     protocol v2
#
# Settings (environment): LOOP_ROOT (required), plus what the evaluate script and check_candidate.py read
# (lab/loop/settings.example.env lists them all).
#
# Watches $LOOP_ROOT/requests for {"id", "sha", "stage"} files written by request_score.sh inside the container, one
# at a time (so the loop holds at most one GH200 job). For each it fetches the commit from LOOP_REPO (the agent's
# clone), refuses it per check_candidate.py (changes outside harness/, names from the 27 questions, risky operations),
# and scores the candidate's harness/ on a worktree of this trusted commit, keyed by the candidate's commit. Writes
# $LOOP_ROOT/visible/results/<id>.{log,metrics,done}; the container sees that folder read-only.
set -uo pipefail
LOOP_REPO=${1:?path to the agent clone of harness-lab}
TRUSTED=$(cd "$(dirname "$0")" && git rev-parse --show-toplevel)
BASE=$(git -C "$TRUSTED" rev-parse HEAD)
LOOP_ROOT=${LOOP_ROOT:?set LOOP_ROOT, the loop folder (requests/, visible/, state/, worktrees/)}
REQ=$LOOP_ROOT/requests RES=$LOOP_ROOT/visible/results WT=$LOOP_ROOT/worktrees
mkdir -p "$REQ" "$RES" "$WT" "$LOOP_ROOT/state"
log() { echo "$(date -u +%FT%TZ) $*" >> "$LOOP_ROOT/state/daemon.log"; }
log "started: trusted checkout $TRUSTED at ${BASE:0:12}, agent clone $LOOP_REPO"

finish() {  # id, exit code, message
  [ -n "$3" ] && echo "$3" >> "$RES/$1.log"
  local kind=failed; [ "$2" = 2 ] && kind=refused
  [ -f "$RES/$1.metrics" ] || printf '{"metrics": {"%s": 1}}\n' "$kind" > "$RES/$1.metrics"
  echo "$2" > "$RES/$1.done"; log "request $1 done ($2)"
}

while :; do
  # `touch $LOOP_ROOT/state/restart-<cluster>` restarts this helper on the trusted checkout's current code, between
  # requests, so an update never cuts a request off.
  if [ -f "$LOOP_ROOT/state/restart-${LOOP_CLUSTER:-gh200}" ]; then
    rm -f "$LOOP_ROOT/state/restart-${LOOP_CLUSTER:-gh200}"; log "restarting ${LOOP_CLUSTER:-gh200} helper on new code"
    exec "$0" "$LOOP_REPO"
  fi
  # Each helper takes only requests for its GPU type: "gpu": "b200" (agent B's request_score_b200) or none (gh200).
  next=
  for f in "$REQ"/*.json; do
    [ -f "$f" ] || continue
    g=$(python3 -I -c 'import json, sys; print(json.load(open(sys.argv[1])).get("gpu", "gh200"))' "$f" 2>/dev/null || echo gh200)
    { [ "${LOOP_TAKE:-gh200}" = any ] || [ "$g" = "${LOOP_TAKE:-gh200}" ]; } && { next=$f; break; }   # any: protocol v2
  done
  if [ -z "$next" ]; then sleep 15; continue; fi
  claimed=$REQ/.claimed-$$-$(basename "$next")
  mv "$next" "$claimed" 2>/dev/null || continue   # another helper took it first
  read -r ID SHA STAGE < <(python3 -I "$TRUSTED/lab/loop/parse_request.py" "$claimed")
  rm -f "$claimed"
  if [ "$ID" = bad ]; then log "ignored malformed request $(basename "$next")"; continue; fi
  log "request $ID: $STAGE of ${SHA:0:12} on ${LOOP_CLUSTER:-gh200}"
  : > "$RES/$ID.log"
  git -C "$TRUSTED" fetch -q "$LOOP_REPO" "+refs/*:refs/${LOOP_REFNS:-loop}/*" 2>> "$RES/$ID.log"   # agent B: loop-b
  if ! git -C "$TRUSTED" cat-file -e "$SHA^{commit}" 2>/dev/null; then
    finish "$ID" 2 "commit ${SHA:0:12} is not on any branch of the loop's repository"; continue
  fi
  why=$(python3 -I "$TRUSTED/lab/loop/check_candidate.py" "$TRUSTED" "$BASE" "$SHA") || {
    finish "$ID" 2 "$why"; continue; }
  # Score the candidate's harness/ on this trusted checkout's everything-else (job scripts, grading, rules), so a
  # candidate branched from an older trusted commit still runs today's scoring code.
  D=$WT/${SHA:0:12}-on-${BASE:0:12}
  # Two helpers can take requests for the same commit at once (the bar runs on both GPU types are queued together);
  # without this lock both build the same worktree and both fail (2026-11-17).
  exec 9> "$D.lock"; flock 9
  if [ ! -d "$D" ]; then
    git -C "$TRUSTED" worktree add -q --detach "$D" "$BASE" 2>> "$RES/$ID.log" &&
      git -C "$D" rm -r -q harness && git -C "$D" checkout "$SHA" -- harness &&
      git -C "$D" -c user.name="loop scorer" -c user.email=loop@localhost commit -q --allow-empty \
        -m "Candidate ${SHA} harness on trusted ${BASE}" 2>> "$RES/$ID.log" || {
      git -C "$TRUSTED" worktree remove --force "$D" 2>/dev/null; flock -u 9
      finish "$ID" 3 "could not assemble the candidate's harness on the trusted checkout"; continue; }
  fi
  flock -u 9
  # Run the request in the background; start the next one as soon as this one's GPU work is done (it then grades
  # while the GPU runs the next request).
  GPUFLAG=$LOOP_ROOT/state/gpu-done-$ID
  # LOOP_EVALUATE=v2/evaluate_v2.sh selects protocol v2 (four development benchmarks, 2026-11-21).
  (
    env -u LOOP_OPERATOR LOOP_ROOT=$LOOP_ROOT LOOP_CANDIDATE_SHA=$SHA LOOP_GPU_DONE=$GPUFLAG LOOP_REQUEST_ID=$ID \
      "$D/lab/loop/${LOOP_EVALUATE:-evaluate.sh}" "$STAGE" > "$RES/$ID.out" 2>&1
    code=$?
    tr -d '\000' < "$RES/$ID.out" > "$RES/$ID.out.clean"   # never let a stray NUL make grep call the log binary
    /usr/bin/grep -a -v '^{"metrics"' "$RES/$ID.out.clean" >> "$RES/$ID.log"
    /usr/bin/grep -a '^{"metrics"' "$RES/$ID.out.clean" | tail -1 > "$RES/$ID.metrics"
    rm -f "$RES/$ID.out.clean" "$RES/$ID.out" "$GPUFLAG"
    [ -s "$RES/$ID.metrics" ] || rm -f "$RES/$ID.metrics"
    finish "$ID" "$code" ""
  ) &
  child=$!
  while kill -0 "$child" 2>/dev/null && [ ! -f "$GPUFLAG" ]; do sleep 10; done
done
