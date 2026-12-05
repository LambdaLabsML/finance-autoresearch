#!/bin/bash
# Run one-try chunks as ordinary queued Slurm jobs (one GPU each) and grade each with its benchmark's grader.
#   submit_chunks.sh LOG CHUNK...     CHUNK = RUN_NAME:WORKTREE:BENCH ("-" entries are ignored)
# While anyone else has jobs waiting on the GPU partition, at most LOOP_MAX_GPUS (8) of these are in the queue at once;
# when no one else is waiting, all are (2026-11-23: leave room for others, use idle GPUs). Checked again
# every minute as runs finish. An incomplete run is resubmitted (twice at most; the runner resumes
# it). Returns when every chunk has run and been graded.
set -uo pipefail
V2=$(cd "$(dirname "$0")" && pwd); source "$V2/benches.sh"
LOG=$1; shift; B=$RUNS   # RUNS, the partition and the queue options: from the LOOP_PROFILE profile (benches.sh)
PARTITION=$(profile_var SLURM_PARTITION)
# 128G: at 64G long FinRetrieval/FinDeepResearch runs were OOM-killed (peak ~63G; 2026-11-23); the held pair had 128G.
SBATCH_ARGS="$(profile_var SLURM_QUEUE_ARGS) --gres=gpu:1 --cpus-per-task=32 --time=12:00:00 --no-requeue"
# Host memory by benchmark: FinRetrieval and FinDeepResearch runs peaked at 91-133 GB with the cached-SEC bar and one FDR
# run was killed at 128G (2026-11-23); the others stay under ~50 GB. Our nodes had ~365 GB per GPU.
mem_for() { case $1 in fr_*|fdr_*) echo 256G ;; *) echo 128G ;; esac; }
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
declare -A JOB=() TRIES=() CHUNK=()
submit() {  # chunk (PROBE_DIR, if set, is passed to the job through the environment). Quick checks go ahead of
  # decision runs in the queue (--nice on the others), so agents get feedback sooner; LOOP_PRIORITY=1 (bar
  # measurements, which every decision waits for) goes first.
  IFS=: read -r run wt bench <<< "$1"
  mkdir -p "$B/$run"
  local out
  out=$(V2_DIR=$V2 RUN_NAME=$run LAB_ROOT=$wt BENCH_LABEL=$([ "$bench" = fa2 ] && echo finance-agent-v2 || echo "secondary-$bench") \
    QUESTIONS_FILE=$(qfile "$bench") sbatch --export=ALL $SBATCH_ARGS --mem=$(mem_for "$bench") $([[ $bench == *_probe ]] || [ -n "${LOOP_PRIORITY:-}" ] || echo --nice=50) --job-name="v2-$bench" -o "$B/$run/slurm-%j.out" \
    "$V2/queued_job.sh" 2>&1) || { log "SUBMIT FAILED $run: $out"; return 1; }
  JOB[$run]=$(awk '/Submitted batch job/ {print $4}' <<< "$out"); CHUNK[$run]=$1; TRIES[$run]=$(( ${TRIES[$run]:-0} + 1 ))
  log "submitted $run as job ${JOB[$run]}"
}
MAX=${LOOP_MAX_GPUS:-8}
WAITING=(); for c in "$@"; do [ "$c" = - ] || WAITING+=("$c"); done
others_waiting() { squeue -p "$PARTITION" -h -t PENDING -o %u 2>/dev/null | grep -vcx "$(id -un)"; }
ours() { squeue -u "$(id -un)" -h -o %j 2>/dev/null | grep -c '^v2-'; }   # every loop run in the queue (tests and quick checks)
# sec.gov throttles a machine that searches too fast: three FinanceBench runs started together lost 64-76% of their SEC
# searches (2026-11-22/23; one at a time: 1-5%). So at most one run per benchmark is in the queue at once, across all
# loop work (job names are v2-<benchmark>_<kind>); FinRetrieval, mostly non-US companies, may have two.
family_count() { squeue -u "$(id -un)" -h -o %j 2>/dev/null | grep -c "^v2-${1}_\|^v2-${1}\$"; }
# Since the bar's sec_http.py (cache + 4 requests/s per node + waiting out throttling, 2026-11-23), up to 3 per benchmark.
family_limit() { echo "${LOOP_PER_BENCHMARK:-3}"; }
fill() {
  local cap=$MAX i c fam rest=(); [ "$(others_waiting)" -gt 0 ] || cap=1000
  for c in "${WAITING[@]}"; do
    IFS=: read -r _ _ bench <<< "$c"; fam=${bench%%_*}
    if [ "$(ours)" -lt "$cap" ] && [ "$(family_count "$fam")" -lt "$(family_limit "$fam")" ]; then submit "$c"; sleep 2
    else rest+=("$c"); fi
  done
  WAITING=("${rest[@]}"); }
fill
while [ ${#JOB[@]} -gt 0 ] || [ ${#WAITING[@]} -gt 0 ]; do
  sleep 60
  for run in "${!JOB[@]}"; do
    squeue -h -j "${JOB[$run]}" 2>/dev/null | grep -q . && continue
    IFS=: read -r _ wt bench <<< "${CHUNK[$run]}"
    n=$(ls $B/$run/qwen3.5-9b/q*-r0/generation.json 2>/dev/null | wc -l); want=$(grep -c . "$(qfile "$bench")")
    log "$run (job ${JOB[$run]}) left the queue with $n/$want tries"
    unset "JOB[$run]"
    if [ "$n" -lt "$want" ] && [ "${TRIES[$run]}" -le 2 ]; then WAITING=("${CHUNK[$run]}" "${WAITING[@]}"); continue; fi   # resumed via fill (one per benchmark)
    ( grade_chunk "$B/$run/qwen3.5-9b" "$bench" "$wt" && log "graded $run ($bench): $(tail -1 "$B/$run/qwen3.5-9b/bench_grade.log" | cut -c1-150)" \
        || log "GRADING FAILED $run (see $B/$run/qwen3.5-9b/bench_grade.log)" ) &
  done
  fill
done
[ -n "${LOOP_GPU_DONE:-}" ] && touch "$LOOP_GPU_DONE"
wait; log "all done"
