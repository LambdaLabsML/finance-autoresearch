#!/bin/bash
# Run one-try chunks on the held GPU pair (lab/jobs/b200_holder.sbatch) and grade each with its benchmark's grader
# (protocol v2 with LOOP_RUNNER=slots; the scheduler used for the Nov 19-21 secondary-benchmark runs, made durable).
#   run_chunks.sh SLOTS_DIR LOCK_PREFIX LOG CHUNK...     CHUNK = RUN_NAME:WORKTREE:BENCH, or "-" to leave a slot idle
# Chunks start in pairs (both slots free), so the two members of a pair run in the same window. Writes
# $RUNS/RUN_NAME/qwen3.5-9b/ (RUNS from benches.sh). Returns when every chunk is run and graded.
set -uo pipefail
V2=$(cd "$(dirname "$0")" && pwd); source "$V2/benches.sh"
SLOTS=$1 LOCKP=$2 LOG=$3; shift 3
STATE=${LOOP_STATE:-${LOOP_ROOT:?}/state}; B=$RUNS   # the slot locks are shared with protocol v1's evaluate.sh
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
MIN_LEFT=${MIN_LEFT:-9000}
grade() {  # run bench worktree
  local D=$B/$1/qwen3.5-9b
  grade_chunk "$D" "$2" "$3" && log "graded $1 ($2): $(tail -1 "$D/bench_grade.log" | cut -c1-150)" \
    || log "GRADING FAILED $1 (see $D/bench_grade.log)"
}
QUEUE=("$@")
exec 8> "$STATE/${LOCKP}0.lock" 9> "$STATE/${LOCKP}1.lock"; flock 8; flock 9; log "holding $SLOTS; ${#QUEUE[@]} chunks"
declare -A CUR=() OFFERED=() RESUMES=()
offer() {  # slot chunk
  IFS=: read -r run wt bench <<< "$2"
  rm -f "$SLOTS/$1.exit"
  printf '%s\nRUN_NAME=%s\nLAB_ROOT=%s\nMODEL=qwen3.5-9b\nREPEATS=1\nQUESTIONS_FILE=%s\nMIN_LEFT=%s\nPRACTICE=%s\nBENCH_LABEL=%s\n' \
    "$V2/slot.sh" "$run" "$wt" "$(qfile "$bench")" "$MIN_LEFT" "$V2/job.sbatch" \
    "$([ "$bench" = fa2 ] && echo finance-agent-v2 || echo "secondary-$bench")" > "$SLOTS/.$1.go.tmp" && mv "$SLOTS/.$1.go.tmp" "$SLOTS/$1.go"
  CUR[$1]=$2; OFFERED[$1]=$(date +%s)
}
progress() { find "$B/${1%%:*}/qwen3.5-9b" -name generation.json -newermt "-60 minutes" 2>/dev/null | head -1; }
qi=0
next() { if [ $qi -lt ${#QUEUE[@]} ]; then c=${QUEUE[$qi]}; qi=$((qi + 1)); if [ "$c" = - ]; then CUR[$1]=""; else offer $1 "$c"; log "slot $1: ${c%%:*}"; fi; else CUR[$1]=""; fi; }
next 0; next 1
while [ -n "${CUR[0]}${CUR[1]}" ] || [ $qi -lt ${#QUEUE[@]} ]; do
  if [ -z "${CUR[0]}${CUR[1]}" ]; then next 0; next 1; continue; fi
  for k in 0 1; do
    [ -z "${CUR[$k]}" ] && continue
    c=${CUR[$k]}; IFS=: read -r run wt bench <<< "$c"
    if [ -f "$SLOTS/$k.exit" ]; then
      rc=$(cat "$SLOTS/$k.exit")
      if [ "$rc" = 75 ]; then offer $k "$c"; continue; fi
      n=$(ls $B/$run/qwen3.5-9b/q*-r0/generation.json 2>/dev/null | wc -l); want=$(grep -c . "$(qfile "$bench")")
      log "slot $k: $run ended rc=$rc with $n/$want tries"
      if [ "$n" -lt "$want" ] && [ "${RESUMES[$run]:-0}" -lt 2 ]; then RESUMES[$run]=$(( ${RESUMES[$run]:-0} + 1 )); log "slot $k: $run incomplete, re-offering to resume"; offer $k "$c"; continue; fi
      grade "$run" "$bench" "$wt" &
      CUR[$k]=""
    elif [ -f "$SLOTS/$k.busy" ] && [ $(( $(date +%s) - OFFERED[$k] )) -gt 5400 ] && [ -z "$(progress "$c")" ]; then
      log "slot $k: $run made no progress for 60 min; clearing a stale busy file and re-offering"
      rm -f "$SLOTS/$k.busy"; offer $k "$c"
    fi
  done
  sleep 60
done
flock -u 8; flock -u 9; log "all chunks run; slots released"
[ -n "${LOOP_GPU_DONE:-}" ] && touch "$LOOP_GPU_DONE"
wait; log "all done"
