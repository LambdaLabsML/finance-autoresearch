#!/bin/bash
# One chunk (one try of one benchmark half) on one GPU of the held GPU pair: slot.sh SLOT SPEC (run by
# lab/jobs/b200_holder.sbatch). Like lab/loop/b200_slot.sh, plus: BENCH_LABEL and QUESTIONS_FILE from SPEC, and it
# refuses (exit 75) unless the holder has at least MIN_LEFT seconds left, so a long run is not cut off when the 12-hour
# holder ends. LOOP_PROFILE (the held pair's cluster profile) comes from the holder's environment.
set -euo pipefail
k=$1; spec=$2
left=$(squeue -h -j "$SLURM_JOB_ID" -o %L 2>/dev/null || echo 12:00:00)
secs=$(python3 -I -c 'import sys; t = sys.argv[1]; d, _, hms = t.rpartition("-"); p = [int(x) for x in hms.split(":")]
p = [0] * (3 - len(p)) + p; print(int(d or 0) * 86400 + p[0] * 3600 + p[1] * 60 + p[2])' "$left")
MIN_LEFT=4500
while IFS='=' read -r key val; do
  case $key in RUN_NAME|LAB_ROOT|MODEL|REPEATS|QUESTIONS_FILE|MIN_LEFT|PRACTICE|BENCH_LABEL) printf -v "$key" '%s' "$val" ;; esac
done < <(tail -n +2 "$spec")
[ "$secs" -gt "$MIN_LEFT" ] || { echo "holder job ends in $left (< $MIN_LEFT s): refusing (exit 75)"; exit 75; }
export CUDA_VISIBLE_DEVICES=$(cut -d, -f$((k + 1)) <<< "$HOLDER_CVD") GPUS_OVERRIDE=1 PORT_OFFSET=$((k * 5000))
export STEP_GPUS=$(tr ',' '\n' <<< "$HOLDER_CVD" | wc -l) STEP_CVD=$k
export CLUSTER=${LOOP_PROFILE:?set LOOP_PROFILE in the holder job environment} LAB_ROOT MODEL BENCHMARK=${BENCH_LABEL:?} QUESTIONS_FILE
export XDG_CACHE_HOME=/tmp/fh-cache-$SLURM_JOB_ID-$k
rm -rf "$XDG_CACHE_HOME"; mkdir -p "$XDG_CACHE_HOME"
PRIVATE=${LAB_PRIVATE_ENV:-$HOME/.config/finance-autoresearch/private.env}
if [ -f "$PRIVATE" ]; then set -a; source "$PRIVATE"; set +a; fi   # FH_SEC_USER_AGENT
OUT=$(source "$LAB_ROOT/lab/clusters/$CLUSTER.env" > /dev/null && printf '%s' "$RUNS_ROOT")/$RUN_NAME
mkdir -p "$OUT"
exec bash "$PRACTICE" "$RUN_NAME" "$REPEATS" 27 0 >> "$OUT/slot$k.out" 2>&1
