#!/bin/bash
# Score this commit's harness for the automated loop: one experiment of the_lab.api runs this script.
#
#   lab/loop/evaluate.sh screen | confirm | remeasure | final | paired
#
# Runs the 27 Finance Agent v2 practice questions on the full GH200 (screen: 1 try each; confirm: 2 more; remeasure
# and final: 3 fresh), 27 at once, copies the answers back, grades them here with the OpenAI judge, and applies the
# keep-or-drop rule in loop_state.py. Prints {"metrics": {...}} as its last line.
#
# What the agent gets: the metrics line, and under $LOOP_ROOT/visible/<run>/ each try's transcript (generation.json,
# trajectory.json, fh.log) and scores.json (one score per question per try). The judge's comments, the checklists, the
# reference answers and the bar's bookkeeping ($LOOP_ROOT/state) stay where only this script reads them.
# One loop job runs on each GPU at a time (a lock per LOOP_CLUSTER in $LOOP_ROOT/state). `paired` (the compute rule)
# and `remeasure` run 3 fresh tries of the candidate on one GH200 and of the bar's commit on the other, each half
# starting as soon as a GPU is free (so the two halves start at most about an hour apart), the order by coin flip. LOOP_OPERATOR=1 (never set by the helper) lets the operator
# run `paired` on a new commit. Each stage continues by itself in the same request: a passed screen runs its confirm,
# an accepted confirm its remeasure, a compute-candidate its paired test. Single-GPU stages use whichever GH200 frees
# first; when a stage's GPU part is done it touches $LOOP_GPU_DONE so the helper can start the next request while
# this one grades.
# Settings (environment): LOOP_ROOT (required); LOOP_STATE (default $LOOP_ROOT/state); LOOP_V1_PROFILES, the two
# remote cluster profiles that run agent A's passes (the study's were two GH200s; their names also name the GPU locks);
# LOOP_PROFILE, the local profile of agent B's held GPU pair (LOOP_CLUSTER=b200held...).
set -euo pipefail
STAGE=${1:?stage: screen, confirm, remeasure, final or paired}
HERE=$(cd "$(dirname "$0")" && git rev-parse --show-toplevel)
LOOP_ROOT=${LOOP_ROOT:?set LOOP_ROOT, the loop folder}
STATE=${LOOP_STATE:-$LOOP_ROOT/state} VISIBLE=$LOOP_ROOT/visible   # agent B: its own LOOP_ROOT, the shared LOOP_STATE
# The GPU type the passes are tagged with (the keep rule compares only tries of one type): agent B's helper runs on the
# held B200s (LOOP_CLUSTER=b200held), agent A's on the GH200s.
if [[ "${LOOP_CLUSTER:-gh200}" == b200held* ]]; then export LOOP_GPU=b200; else export LOOP_GPU=gh200; fi
CLUSTER=${LOOP_CLUSTER:-gh200}
STATE_PY=(python3 -I "$HERE/lab/loop/loop_state.py")
case $STAGE in screen) TRIES=1 ;; confirm) TRIES=2 ;; more|remeasure|final|paired|control|merge) TRIES=3 ;; *) echo "unknown stage $STAGE" >&2; exit 2 ;; esac
OP=(); [ "${LOOP_OPERATOR:-}" = 1 ] && OP=(--operator)

git -C "$HERE" diff --quiet HEAD -- || { echo "uncommitted changes: commit the harness change first" >&2; exit 2; }
SHA=${LOOP_CANDIDATE_SHA:-$(git -C "$HERE" rev-parse HEAD)}  # the agent's commit (the helper runs it on a trusted base)
# Commit-message conventions read by the statistical rule (see PROMPT.md): a subject starting "Bug fix:" may be kept
# when it is probably not worse; a line "Fires-when: <regex>" names the transcript text that shows the change acted; a
# line "Won-on-base: <sha>" marks a cherry-pick of a change that won against the bar it was built on, and turns its
# screen into a 3-try confirmation on the current bar ('merge', 2026-11-16).
MSG=$(git -C "$HERE" log -1 --format=%B "$SHA" 2>/dev/null || true)
LOOP_FIRES_WHEN=$(sed -n 's/^Fires-when:[[:space:]]*//p' <<< "$MSG" | head -1); export LOOP_FIRES_WHEN
case $(head -1 <<< "$MSG") in "Bug fix:"*) export LOOP_BUGFIX=1 ;; *) export LOOP_BUGFIX=0 ;; esac
LOOP_WON_FROM=$(sed -n 's/^Won-on-base:[[:space:]]*//p' <<< "$MSG" | head -1 | tr -cd '0-9a-f'); export LOOP_WON_FROM
if [ "$STAGE" = screen ] && [ -n "$LOOP_WON_FROM" ]; then STAGE=merge TRIES=3; fi
"${STATE_PY[@]}" check "$STATE" "$STAGE" "$SHA" "${OP[@]}"
# A candidate must be built on the current bar (the bar's commit is its ancestor); otherwise keeping it would silently
# drop the bar's own changes. Checked at every stage, so a chain stops when the bar moves underneath it.
BAR_NOW=$(python3 -I -c 'import json, sys; print(json.load(open(sys.argv[1]))["sha"])' "$STATE/best.json")
# Since 2026-11-16: a change already under test finishes against the bar it was built on (its later stages may run
# after the bar moves); only a new screen must be built on the current bar.
OWN_BASE=$(python3 -I -c 'import json, sys; from pathlib import Path
f = Path(sys.argv[1]) / "candidates" / (sys.argv[2] + ".json")
print(json.loads(f.read_text()).get("base_bar", "") if f.exists() else "")' "$STATE" "$SHA" 2>/dev/null || true)
if [ "$STAGE" != control ] && [ "$BAR_NOW" != start ] && [ "$BAR_NOW" != "$SHA" ] && ! git -C "$HERE" merge-base --is-ancestor "$BAR_NOW" "$SHA" 2>/dev/null; then
  if [ "$STAGE" != screen ] && [ "$STAGE" != merge ] && [ -n "$OWN_BASE" ] && git -C "$HERE" merge-base --is-ancestor "$OWN_BASE" "$SHA" 2>/dev/null; then
    echo "the bar moved to ${BAR_NOW:0:12}; this change finishes against the bar it was built on, ${OWN_BASE:0:12}"
    export LOOP_BASE_BAR=$OWN_BASE
  else
    echo "commit ${SHA:0:12} is not built on the current bar ${BAR_NOW:0:12}: cherry-pick it onto the bar and screen the new commit" >&2
    exit 3
  fi
fi
# A commit whose keep was undone (fix B), or anything built on it, cannot be scored again except as an operator control.
if [ "$STAGE" != control ] && [ -f "$STATE/undone.txt" ]; then
  while read -r u; do
    [ -n "$u" ] || continue
    if git -C "$HERE" merge-base --is-ancestor "$u" "$SHA" 2>/dev/null; then
      echo "commit ${SHA:0:12} contains ${u:0:12}, whose keep was undone (its fresh tries came in worse than the bar it replaced): cherry-pick your change onto the current bar ${BAR_NOW:0:12} and screen the new commit" >&2
      exit 3
    fi
  done < "$STATE/undone.txt"
fi
# The bar this request started on (the change is built on it); kept across chained stages, so the helper judges the
# change against it even if the bar moves before the result is recorded.
export LOOP_BASE_BAR=${LOOP_BASE_BAR:-$BAR_NOW}
# One request per commit at a time: a second request for a commit already being scored is refused (the stages of
# one request chain through exec and keep holding this lock).
if [ -z "${LOOP_COMMIT_LOCKED:-}" ]; then
  exec 6> "$STATE/commit-${SHA:0:12}-${LOOP_GPU:-gh200}.lock"
  flock -n 6 || { echo "commit ${SHA:0:12} is already being scored by another request; its result will appear there" >&2; exit 3; }
  export LOOP_COMMIT_LOCKED=1
fi
RUN=loop-${SHA:0:12}-$STAGE-$(date -u +%m%dT%H%M%S)
mkdir -p "$STATE" "$VISIBLE"
started=$(date +%s)

gpu_done() { [ -n "${LOOP_GPU_DONE:-}" ] && touch "$LOOP_GPU_DONE" || true; }  # the helper may start the next request
wait_job() {  # cluster job: wait until it leaves the queue, print its final state
  local host; host=$(source "$HERE/lab/clusters/$1.env"; echo "$SSH_HOST")
  while :; do  # Slurm forgets a finished job 5 minutes after it ends (MinJobAge); then squeue says "Invalid job id"
    s=$(ssh -o BatchMode=yes "$host" "squeue -h -j $2 -o %T 2>&1"); rc=$?
    [ "$rc" = 255 ] && { sleep 60; continue; }   # ssh itself failed
    { [ -z "$s" ] || grep -q 'Invalid job id' <<< "$s"; } && break
    sleep 60
  done
  ssh -o BatchMode=yes "$host" "sacct -n -X -j $2 -o State" | head -1 | xargs
}
show() {  # a run's model dir (lab.sh rundir): copy its transcripts where the agent can read them
  local dir=$1 run=$2
  mkdir -p "$VISIBLE/$run"
  for t in "$dir"/q*-r* "$dir"/../gate-qwen3.5-9b/q*-r*; do
    [ -d "$t" ] || continue
    dest=$VISIBLE/$run/$( [[ $t == *gate-* ]] && echo gate- )$(basename "$t")
    mkdir -p "$dest"
    cp -p "$t"/{generation.json,trajectory.json,fh.log} "$dest"/ 2>/dev/null || true
  done
}

if [ "$STAGE" = paired ] || [ "$STAGE" = remeasure ]; then  # both side by side with the bar's commit
  BAR=$(python3 -I -c 'import json, sys; print(json.load(open(sys.argv[1]))["sha"])' "$STATE/best.json")
  BASE=$(git -C "$HERE" rev-parse HEAD^)   # the helper's trusted commit under this candidate's harness
  BAR_HERE=$LOOP_ROOT/worktrees/${BAR:0:12}-on-${BASE:0:12}
  if [ ! -d "$BAR_HERE" ]; then
    git -C "$HERE" worktree add -q --detach "$BAR_HERE" "$BASE"
    if [ "$BAR" != start ]; then
      git -C "$BAR_HERE" rm -r -q harness && git -C "$BAR_HERE" checkout "$BAR" -- harness
    fi
    git -C "$BAR_HERE" -c user.name="loop scorer" -c user.email=loop@localhost commit -q --allow-empty \
      -m "Candidate ${BAR} harness on trusted ${BASE}"
  fi
  BAR_RUN=loop-${BAR:0:12}-pairedbar-for-${SHA:0:12}-$(date -u +%m%dT%H%M%S)
  # One paired request at a time (so two can never each hold one GPU and wait for the other). Each half starts as soon
  # as a GPU is free and releases it as soon as its run is fetched; which half goes first is a coin flip, so neither
  # the candidate nor the bar always runs later.
  read -r P1 P2 <<< "${LOOP_V1_PROFILES:?set LOOP_V1_PROFILES to the two remote cluster profiles, e.g. gpu1 gpu2}"
  exec 7> "$STATE/paired.lock" 8> "$STATE/$P1.lock" 9> "$STATE/$P2.lock"
  echo "waiting for the paired slot..."; flock 7
  echo "waiting for a free GH200..."
  while :; do
    if flock -n 8; then FIRST_GPU=$P1 FIRST_FD=8 SECOND_GPU=$P2 SECOND_FD=9; break; fi
    if flock -n 9; then FIRST_GPU=$P2 FIRST_FD=9 SECOND_GPU=$P1 SECOND_FD=8; break; fi
    sleep 20
  done
  if (( RANDOM % 2 )); then FIRST=candidate SECOND=bar C_GPU=$FIRST_GPU B_GPU=$SECOND_GPU
  else FIRST=bar SECOND=candidate B_GPU=$FIRST_GPU C_GPU=$SECOND_GPU; fi
  submit_half() {  # candidate|bar -> job id (log lines go to stderr; never `tee /dev/stderr`, which reopens and
    local out    # truncates the log file this script's output is redirected to)
    if [ "$1" = candidate ]; then "$HERE/lab.sh" sync "$C_GPU" >&2; out=$("$HERE/lab.sh" submit "$C_GPU" "$RUN" "$TRIES" 27)
    else "$BAR_HERE/lab.sh" sync "$B_GPU" >&2; out=$("$BAR_HERE/lab.sh" submit "$B_GPU" "$BAR_RUN" "$TRIES" 27); fi
    echo "$out" >&2
    awk '/Submitted batch job/ {print $4}' <<< "$out"
  }
  echo "=== $RUN: $STAGE (paired), $FIRST first on $FIRST_GPU at $(date -u +%FT%TZ); candidate ${SHA:0:12} on $C_GPU, bar ${BAR:0:12} on $B_GPU, $TRIES tries each"
  FIRST_JOB=$(submit_half "$FIRST")
  [ -n "$FIRST_JOB" ] || { echo "no job ID from $FIRST_GPU" >&2; exit 4; }
  flock "$SECOND_FD"
  echo "=== $SECOND starts on $SECOND_GPU at $(date -u +%FT%TZ)"
  SECOND_JOB=$(submit_half "$SECOND")
  [ -n "$SECOND_JOB" ] || { echo "no job ID from $SECOND_GPU" >&2; exit 4; }
  flock -u 7
  fetch_half() {  # candidate|bar
    if [ "$1" = candidate ]; then "$HERE/lab.sh" fetch "$C_GPU" "$RUN" > /dev/null; else "$BAR_HERE/lab.sh" fetch "$B_GPU" "$BAR_RUN" > /dev/null; fi
  }
  FIRST_STATE=$(wait_job "$FIRST_GPU" "$FIRST_JOB"); fetch_half "$FIRST"; flock -u "$FIRST_FD"
  SECOND_STATE=$(wait_job "$SECOND_GPU" "$SECOND_JOB"); fetch_half "$SECOND"; flock -u "$SECOND_FD"
  gpu_done
  if [ "$FIRST" = candidate ]; then C_STATE=$FIRST_STATE B_STATE=$SECOND_STATE; else C_STATE=$SECOND_STATE B_STATE=$FIRST_STATE; fi
  DIR=$("$HERE/lab.sh" rundir "$C_GPU" "$RUN")/qwen3.5-9b BAR_DIR=$("$HERE/lab.sh" rundir "$B_GPU" "$BAR_RUN")/qwen3.5-9b
  show "$DIR" "$RUN"; show "$BAR_DIR" "$BAR_RUN"
  [ "$C_STATE" = COMPLETED ] && [ "$B_STATE" = COMPLETED ] || {
    echo "GH200 jobs ended $C_STATE (candidate) and $B_STATE (bar)" >&2; exit 5; }
  JUDGE=openai "$HERE/lab.sh" grade "$DIR" "$TRIES" > "$DIR/grade_wrapper.log" 2>&1 &&
    JUDGE=openai "$HERE/lab.sh" grade "$BAR_DIR" "$TRIES" > "$BAR_DIR/grade_wrapper.log" 2>&1 || {
    echo "grading failed (logs kept with the runs, outside your view)" >&2; exit 6; }
  echo "graded in $(( ($(date +%s) - started) / 60 )) minutes from the start"
  "${STATE_PY[@]}" record "$STATE" "$STAGE" "$SHA" "$RUN" "$DIR/graded.jsonl" "$VISIBLE" "$BAR_RUN" "$BAR_DIR/graded.jsonl" "${OP[@]}"
  exit
fi

if [ "$LOOP_GPU" = b200 ]; then
  # Agent B: one GPU of the 2-GPU job b200_holder.sbatch keeps running (SLOTS/<k>.go -> <k>.busy -> <k>.exit).
  SLOTS=${LOOP_SLOTS:-$LOOP_ROOT/slots} CLUSTER=${LOOP_PROFILE:?set LOOP_PROFILE, the profile of the held GPU pair}
  (cd "$HERE" && ./lab.sh env "$CLUSTER" > /dev/null) || { echo "could not build the harness environment" >&2; exit 4; }
  exec 8> "$STATE/b200slot0.lock" 9> "$STATE/b200slot1.lock"
  echo "waiting for a free B200 of agent B's two..."
  while :; do
    if flock -n 8; then K=0; exec 9>&-; LOCKFD=8; break; fi
    if flock -n 9; then K=1; exec 8>&-; LOCKFD=9; break; fi
    sleep 20
  done
  echo "=== $RUN: $STAGE, $TRIES tries per question, commit ${SHA:0:12}, B200 slot $K, $(date -u +%FT%TZ)"
  while :; do   # exit 75: the holder job was about to end; offer the run again (its successor takes it)
    rm -f "$SLOTS/$K.exit"
    printf '%s\nRUN_NAME=%s\nLAB_ROOT=%s\nMODEL=qwen3.5-9b\nREPEATS=%s\n' "$HERE/lab/loop/b200_slot.sh" "$RUN" "$HERE" "$TRIES" \
      > "$SLOTS/.$K.go.tmp" && mv "$SLOTS/.$K.go.tmp" "$SLOTS/$K.go"
    while [ ! -f "$SLOTS/$K.exit" ]; do sleep 30; done   # waits while no holder job is running
    [ "$(cat "$SLOTS/$K.exit")" = 75 ] || break
    sleep 60
  done
  STATE_OF_JOB=$([ "$(cat "$SLOTS/$K.exit")" = 0 ] && echo COMPLETED || echo "FAILED (exit $(cat "$SLOTS/$K.exit"))")
  flock -u "$LOCKFD"
  gpu_done
  DIR=$("$HERE/lab.sh" rundir "$CLUSTER" "$RUN")/qwen3.5-9b
  if [ "$STATE_OF_JOB" != COMPLETED ]; then
    show "$DIR" "$RUN"
    echo "B200 run ended $STATE_OF_JOB; last lines of its log:" >&2
    tail -40 "$(dirname "$DIR")/slot$K.out" >&2 || true
    exit 5
  fi
else
exec 7> "$STATE/paired.lock"; flock -s 7; flock -u 7   # a paired request gathering its two GPUs goes first
read -r P1 P2 <<< "${LOOP_V1_PROFILES:?set LOOP_V1_PROFILES to the two remote cluster profiles, e.g. gpu1 gpu2}"
exec 8> "$STATE/$P1.lock" 9> "$STATE/$P2.lock"
echo "waiting for a free GH200 (one loop job per GPU at a time)..."
while :; do   # whichever GH200 frees first
  if flock -n 8; then CLUSTER=$P1; exec 9>&-; LOCKFD=8; break; fi
  if flock -n 9; then CLUSTER=$P2; exec 8>&-; LOCKFD=9; break; fi
  sleep 20
done
echo "=== $RUN: $STAGE, $TRIES tries per question, commit ${SHA:0:12}, $(date -u +%FT%TZ)"
"$HERE/lab.sh" sync "$CLUSTER"
OUT=$("$HERE/lab.sh" submit "$CLUSTER" "$RUN" "$TRIES" 27)
echo "$OUT"
JOB=$(awk '/Submitted batch job/ {print $4}' <<< "$OUT")
[ -n "$JOB" ] || { echo "no job ID from the GH200" >&2; exit 4; }
STATE_OF_JOB=$(wait_job "$CLUSTER" "$JOB")
"$HERE/lab.sh" fetch "$CLUSTER" "$RUN" > /dev/null
flock -u "$LOCKFD"
gpu_done
DIR=$("$HERE/lab.sh" rundir "$CLUSTER" "$RUN")/qwen3.5-9b
fi

show "$DIR" "$RUN"   # the agent may read its own transcripts (never the graded files)
if [ "$STATE_OF_JOB" != COMPLETED ]; then
  echo "GH200 job $JOB ended $STATE_OF_JOB; last lines of its log:" >&2
  tail -40 "$(dirname "$DIR")/slurm-${JOB:-}.out" >&2 || true
  tail -20 "$(dirname "$DIR")/gate-qwen3.5-9b/runner.log" >&2 2>/dev/null || true
  exit 5
fi

JUDGE=openai "$HERE/lab.sh" grade "$DIR" "$TRIES" > "$DIR/grade_wrapper.log" 2>&1 || {
  echo "grading failed (log kept with the run, outside your view)" >&2; exit 6; }
echo "graded in $(( ($(date +%s) - started) / 60 )) minutes from the start"
RESULT=$("${STATE_PY[@]}" record "$STATE" "$STAGE" "$SHA" "$RUN" "$DIR/graded.jsonl" "$VISIBLE")
# The statistical rule decides after each stage: keep, drop, or continue with more tries, in the same request. After a
# keep, 3 fresh tries of the new bar follow, so its pooled score is not just the tries that got it picked.
DECISION=$(python3 -I -c 'import json, sys; print(json.loads(sys.argv[1])["metrics"].get("decision", ""))' "$RESULT" 2>/dev/null || true)
case "$STAGE:$DECISION" in
  screen:continue|confirm:continue|more:continue|merge:continue)
    NEXT=$([ "$STAGE" = screen ] && echo confirm || echo more)
    echo "$STAGE result: ${RESULT#\{\"metrics\": }"
    echo "undecided: starting '$NEXT' (more tries) in the same request"
    exec "$0" "$NEXT" ;;
  *:keep)
    echo "$STAGE result: ${RESULT#\{\"metrics\": }"
    echo "kept: starting 3 fresh tries of the new bar ('final') in the same request"
    exec "$0" final ;;
  *:rebase)
    echo "$RESULT"
    echo "the bar moved while this change was tested; against the bar it was built on it is not a drop, so cherry-pick it onto the current bar and screen the new commit"
    exit 0 ;;
  *:won)
    echo "$RESULT"
    echo "won against the bar it was built on, ${LOOP_BASE_BAR:0:12}, but the bar has moved: cherry-pick it onto the current bar, add the line 'Won-on-base: ${SHA}' to the commit message, and screen it; that screen becomes a 3-try confirmation ('merge'), kept if it is probably no more than 2 points worse than the current bar"
    exit 0 ;;
esac
echo "$RESULT"
