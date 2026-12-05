#!/bin/bash
# One practice run on one GPU of agent B's held GPU pair (run by lab/jobs/b200_holder.sbatch): b200_slot.sh SLOT SPEC.
# SPEC holds KEY=value lines after its first line: RUN_NAME, LAB_ROOT, MODEL, REPEATS. LOOP_PROFILE (the held pair's
# cluster profile) comes from the holder's environment.
set -euo pipefail
k=$1; spec=$2
left=$(squeue -h -j "$SLURM_JOB_ID" -o %L 2>/dev/null || echo 12:00:00)   # [D-]HH:MM:SS or MM:SS
secs=$(python3 -I -c 'import sys; t = sys.argv[1]; d, _, hms = t.rpartition("-"); p = [int(x) for x in hms.split(":")]
p = [0] * (3 - len(p)) + p; print(int(d or 0) * 86400 + p[0] * 3600 + p[1] * 60 + p[2])' "$left")
[ "$secs" -gt 4500 ] || { echo "holder job ends in $left: refusing the run (exit 75), the helper re-offers it"; exit 75; }
while IFS='=' read -r key val; do
  case $key in RUN_NAME|LAB_ROOT|MODEL|REPEATS) printf -v "$key" '%s' "$val" ;; esac
done < <(tail -n +2 "$spec")
export CUDA_VISIBLE_DEVICES=$(cut -d, -f$((k + 1)) <<< "$HOLDER_CVD") GPUS_OVERRIDE=1 PORT_OFFSET=$((k * 5000))
export STEP_GPUS=$(tr ',' '\n' <<< "$HOLDER_CVD" | wc -l) STEP_CVD=$k   # the server's step: both GPUs, uses number k
export CLUSTER=${LOOP_PROFILE:?set LOOP_PROFILE in the holder job environment} LAB_ROOT MODEL
# Each run gets its own cache folder on the node (yfinance keeps SQLite caches there): with the shared one in the NFS
# home, runs in this job failed price lookups with "OperationalError: locking protocol" (2026-11-16, 148 in 81 tries).
export XDG_CACHE_HOME=/tmp/fh-cache-$SLURM_JOB_ID-$k
rm -rf "$XDG_CACHE_HOME"; mkdir -p "$XDG_CACHE_HOME"
PRIVATE=${LAB_PRIVATE_ENV:-$HOME/.config/finance-autoresearch/private.env}
if [ -f "$PRIVATE" ]; then set -a; source "$PRIVATE"; set +a; fi   # FH_SEC_USER_AGENT
OUT=$(source "$LAB_ROOT/lab/clusters/$CLUSTER.env" > /dev/null && printf '%s' "$RUNS_ROOT")/$RUN_NAME
mkdir -p "$OUT"
exec bash "$LAB_ROOT/lab/jobs/practice.sbatch" "$RUN_NAME" "$REPEATS" 27 0 > "$OUT/slot$k.out" 2>&1
