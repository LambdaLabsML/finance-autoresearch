#!/bin/bash
# One chunk as an ordinary queued Slurm job (protocol v2 after 2026-11-22: no reserved GPUs).
# Submitted by submit_chunks.sh with RUN_NAME, LAB_ROOT, BENCH_LABEL, QUESTIONS_FILE and the loop's settings
# (LOOP_PROFILE, LOOP_V2_STATE) in the environment.
set -euo pipefail
export CLUSTER=${LOOP_PROFILE:?} MODEL=${RUN_MODEL:-qwen3.5-9b} BENCHMARK=$BENCH_LABEL QUESTIONS_FILE   # RUN_MODEL: operator runs of other models
export XDG_CACHE_HOME=/tmp/fh-cache-$SLURM_JOB_ID   # a fresh price-library cache per run, as on the held slots
rm -rf "$XDG_CACHE_HOME"; mkdir -p "$XDG_CACHE_HOME"
PRIVATE=${LAB_PRIVATE_ENV:-$HOME/.config/finance-autoresearch/private.env}
if [ -f "$PRIVATE" ]; then set -a; source "$PRIVATE"; set +a; fi   # FH_SEC_USER_AGENT
# A shared sec.gov cache and a polite rate limit (the bar's tools/research/sec_http.py; 2026-11-23). 4 per second per
# node: the nodes may share one public address, and sec.gov allows about 10 per second. The cache folder is the
# profile's SEC_CACHE_DIR; without one, each run fetches for itself.
SEC_CACHE=$(source "$LAB_ROOT/lab/clusters/$CLUSTER.env" > /dev/null && printf '%s' "${SEC_CACHE_DIR:-}")
[ -n "$SEC_CACHE" ] && export FH_SEC_CACHE_DIR=$SEC_CACHE
export FH_SEC_MAX_RPS=4
# Loop jobs start faster (2026-11-23): a fixed fast one-question check (LOOP_GATE_QUESTION, one {"id", "question"}
# line, when it exists), no version-printing container, and the slowest questions first when an order exists for this
# question file (build_order.py; same tries, same folders, same grading).
export LOOP_FAST_START=1
GATE=${LOOP_GATE_QUESTION:-${LOOP_V2_STATE:?}/gate_question.jsonl}
[ -s "$GATE" ] && export GATE_QUESTIONS_JSONL=$GATE
# Most question files have no order (quick checks, operator runs): then keep the file's own order. Under pipefail a
# missing file must not end the job (it did, silently, from 2026-11-23 21:26 to the fix the next day).
ORDER_FILE="${LOOP_ORDER_DIR:-$LOOP_V2_STATE/order}/$(printf %s "$(readlink -f "${QUESTIONS_FILE:-}")" | sha1sum | cut -c1-16).txt"
ORDER=""; [ -s "$ORDER_FILE" ] && ORDER=$(tr -d '\n' < "$ORDER_FILE")
exec bash "${V2_DIR:?set by submit_chunks.sh}/job.sbatch" "$RUN_NAME" 1 27 "${ORDER:-0}"   # sbatch runs a copy of this file, so not $0
