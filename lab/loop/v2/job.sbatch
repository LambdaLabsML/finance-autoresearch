#!/bin/bash
# One practice run: FinanceHarness from this checkout's harness/ answers Vals AI's Finance Agent v2 public questions
# with an open model served by vLLM on this job's GPU. Submit it with lab.sh, which reads the cluster's settings
# (lab/clusters/<cluster>.env) and the model's (lab/models/<model>.env):
#
#   ./lab.sh submit <cluster> <run-name> [repeats] [concurrency] [questions]
#
# Writes $RUNS_ROOT/<run-name>/<model>/: one folder per try (with per-call timing), vllm.log, versions.txt,
# gpu_time.txt, gpu.csv (NVML every second: memory and GPU performance counters of this job's GPU or MIG slice) and
# memory.csv (every second: the server's KV-cache use and the vLLM processes' ordinary memory). Grading runs here only where the judge's key is (GRADE_IN_JOB=1); elsewhere
# it runs afterwards with `lab.sh grade` (after `lab.sh fetch` for a remote cluster).
#
# BENCHMARK (default finance-agent-v2) picks the questions: finance-agent-v2 (Vals' 27 public questions, graded with
# NeMo Gym) or secondary-<half> (one half of a development benchmark: the question file QUESTIONS_FILE, one
# {"id", "question"} per line, graded afterwards by that benchmark's own grader, see benches.sh). Each benchmark runs in
# its own job, so per-task numbers are never mixed.
# Optional environment: MAX_NUM_SEQS (default 32, as in the Vals'-agent runs), GPU_MEM_UTIL (default 0.90),
# VLLM_EXTRA_ARGS (extra vllm serve flags, e.g. for benchmarks), GATED=1 (skip the one-question check).
#SBATCH --job-name=lab-practice
set -euxo pipefail
date; hostname
STARTED=$(date +%s)
: "${CLUSTER:?set by lab.sh}" "${LAB_ROOT:?set by lab.sh}" "${MODEL:?set by lab.sh}"
RUN_NAME=$1 REPEATS=$2 CONC=$3 QUESTIONS=$4
source "$LAB_ROOT/lab/clusters/$CLUSTER.env"
source "$LAB_ROOT/lab/models/$MODEL.env"
SNAPSHOT=$HF_CACHE/hub/models--${MODEL_REPO//\//--}/snapshots/$MODEL_REVISION
[ -f "$SNAPSHOT/config.json" ] || { echo "no $MODEL_REPO@$MODEL_REVISION under $HF_CACHE; download it there first" >&2; exit 2; }
if [ "$VLLM_MODE" = venv ]; then
  # Remote profiles: environments on this node's local disk, the harness's keyed by commit (built once per node and
  # commit), vLLM's from the freeze file lab/setup/vllm_env.sh wrote on the shared drive.
  [ -x "$VLLM_VENV/bin/vllm" ] || "$LAB_ROOT/lab/setup/vllm_local_env.sh" "$LOCAL_ROOT" "$REMOTE_ROOT/envs/vllm-0.30.0.freeze.txt" "$UV"
  FH_ENV=$LOCAL_ROOT/fh-envs/$(git -C "$LAB_ROOT" rev-parse --short=12 HEAD)
  (cd "$LAB_ROOT/harness" && UV_CACHE_DIR=$LOCAL_ROOT/uv-cache UV_PROJECT_ENVIRONMENT=$FH_ENV "$UV" sync --frozen --quiet)
  FH_PYTHON=$FH_ENV/bin/python
  export UV_CACHE_DIR=$LOCAL_ROOT/uv-cache
else
  FH_PYTHON=$LAB_ROOT/harness/.venv/bin/python
fi
[ -x "$FH_PYTHON" ] || { echo "no harness environment at $FH_PYTHON; run lab.sh env $CLUSTER" >&2; exit 2; }
RUNNER=$LAB_ROOT/lab/runner
BENCHMARK=${BENCHMARK:-finance-agent-v2}
case $BENCHMARK in
  finance-agent-v2) unset QUESTIONS_JSONL ;;
  secondary-*) export QUESTIONS_JSONL=${QUESTIONS_FILE:?set QUESTIONS_FILE}
    [ -f "$QUESTIONS_JSONL" ] || { echo "no $QUESTIONS_JSONL" >&2; exit 2; } ;;
  *) echo "unknown BENCHMARK $BENCHMARK" >&2; exit 2 ;;
esac
RUN=$RUNS_ROOT/$RUN_NAME/$MODEL_NAME
mkdir -p "$RUN"
GPUS=${GPUS_OVERRIDE:-${SLURM_GPUS_ON_NODE:-1}}   # GPUS_OVERRIDE: one GPU of a held allocation (agent B)
# Several jobs can share a node, so ports come from the job ID: vLLM 40000-49999, the grader 50000-59999.
PORT=$((40000 + (SLURM_JOB_ID + ${PORT_OFFSET:-0}) % 10000))   # PORT_OFFSET: a second run in the same job
export GRADE_PORT=$((50000 + (SLURM_JOB_ID + ${PORT_OFFSET:-0}) % 10000))

{ echo "harness-lab $(git -C "$LAB_ROOT" rev-parse HEAD)$(git -C "$LAB_ROOT" diff --quiet HEAD -- harness lab || echo ' (uncommitted changes)')"
  echo "benchmark $BENCHMARK"
  echo "cluster $CLUSTER, CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}, $(nvidia-smi -L | tr '\n' ';')"
  echo "model $MODEL_NAME $MODEL_REPO@$MODEL_REVISION"
  echo "vLLM via $VLLM_MODE, max-num-seqs ${MAX_NUM_SEQS:-32}, gpu-memory-utilization ${GPU_MEM_UTIL:-0.90}, extra: ${VLLM_EXTRA_ARGS:-none}"
  echo "$CONC tries at once, $REPEATS tries per question, questions ${QUESTIONS:-all}"; } > "$RUN/versions.txt"

# FinanceHarness's tools are remote, so stop at once if this node cannot reach them. sec.gov refuses tools that do
# not declare a contact (FH_SEC_USER_AGENT, passed in by lab.sh from a private file).
export FH_SEC_USER_AGENT=${FH_SEC_USER_AGENT:?set by lab.sh from its private settings}
# Search is checked through the harness's own library below: duckduckgo.com's home page can time out from a node
# whose searches still work.
for u in https://query1.finance.yahoo.com/v8/finance/chart/AAPL; do
  curl -s -o /dev/null -m 15 -w "%{http_code} $u\n" "$u" || { echo "no network route to $u" >&2; exit 6; }
done
SEC_UA=$("$FH_PYTHON" -I -c "from financeharness.tools.research import visit_fetch as v; print(v._SEC_USER_AGENT)")
[ "$(curl -s -o /dev/null -m 15 -A "$SEC_UA" -w '%{http_code}' 'https://www.sec.gov/Archives/edgar/data/320193/')" = 200 ] \
  || { echo "sec.gov refuses FinanceHarness's user agent from this node" >&2; exit 6; }
search_ok=0   # the search backend times out now and then (2026-11-14); retry before declaring the node broken
for attempt in 1 2 3 4; do
  "$FH_PYTHON" -I -c "from ddgs import DDGS; assert DDGS().text('SEC 10-K annual report', max_results=5)" && { search_ok=1; break; }
  echo "search check attempt $attempt failed; retrying in 30 s" >&2; sleep 30
done
[ "$search_ok" = 1 ] || { echo "FinanceHarness's search returns nothing from this node" >&2; exit 6; }

ARGS=(serve "$SNAPSHOT" --served-model-name "$MODEL_NAME" --host 127.0.0.1 --port "$PORT" --dtype bfloat16
  --tensor-parallel-size "$GPUS" --max-num-seqs "${MAX_NUM_SEQS:-32}" --gpu-memory-utilization "${GPU_MEM_UTIL:-0.90}"
  --enable-auto-tool-choice --tool-call-parser "$TOOL_PARSER" --reasoning-parser "$REASONING_PARSER"
  --default-chat-template-kwargs '{"enable_thinking": true}' --limit-mm-per-prompt '{"image":0,"video":0}')
read -r -a EXTRA <<< "${VLLM_EXTRA_ARGS:-}"  # split on spaces: no spaces inside one flag's value
ARGS+=("${EXTRA[@]}")
printf '%q ' vllm "${ARGS[@]}" > "$RUN/serve.cmd"  # the exact server command, for the record
if [ "$VLLM_MODE" = container ]; then
  # Under pyxis $HOME and the image are read-only, so caches go to the profile's CONTAINER_CACHE on the node.
  CACHE=${CONTAINER_CACHE:-/tmp/fa-cache-$(id -u)}; mkdir -p "$CACHE"/{home,triton,inductor,flashinfer,xdg}
  # STEP_GPUS/STEP_CVD (agent B's held job): the server's step sees the whole allocation and uses GPU STEP_CVD of it,
  # since Slurm, not CUDA_VISIBLE_DEVICES, picks which GPU a 1-GPU step gets.
  srun --overlap --gres=gpu:${STEP_GPUS:-$GPUS} --container-image="$VLLM_IMAGE" --container-mounts="$HF_CACHE:$HF_CACHE,$CACHE:/cache" \
    --no-container-mount-home bash -lc "${STEP_CVD:+export CUDA_VISIBLE_DEVICES=$STEP_CVD; }export HOME=/cache/home TRITON_CACHE_DIR=/cache/triton \
      TORCHINDUCTOR_CACHE_DIR=/cache/inductor FLASHINFER_WORKSPACE_DIR=/cache/flashinfer XDG_CACHE_HOME=/cache/xdg \
      HF_HUB_OFFLINE=1; nvidia-smi -L; $(cat "$RUN/serve.cmd")" > "$RUN/vllm.log" 2>&1 &
elif [ "$VLLM_MODE" = venv ]; then
  # Compile caches on this node's local disk; the environment's tools (FlashInfer's kernel builds need its ninja) on PATH.
  CACHE=$LOCAL_ROOT/cache/compile; mkdir -p "$CACHE"/{triton,inductor,flashinfer}
  ( export TRITON_CACHE_DIR=$CACHE/triton TORCHINDUCTOR_CACHE_DIR=$CACHE/inductor FLASHINFER_WORKSPACE_DIR=$CACHE/flashinfer \
      HF_HOME=$HF_CACHE HF_HUB_OFFLINE=1 PATH=$VLLM_VENV/bin:$PATH
    nvidia-smi -L
    exec "$VLLM_VENV/bin/vllm" "${ARGS[@]}"
  ) > "$RUN/vllm.log" 2>&1 &
else
  echo "VLLM_MODE must be container or venv, not $VLLM_MODE" >&2; exit 2
fi
SRV=$!
SAMPLER= GPU_SAMPLER=
stop_all() { for p in $SAMPLER $GPU_SAMPLER; do kill "$p" 2>/dev/null || true; done; kill "$SRV" 2>/dev/null || true; wait "$SRV" 2>/dev/null || true; }
trap stop_all EXIT
for i in $(seq 1 90); do
  curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && break
  kill -0 "$SRV" 2>/dev/null || { echo "vLLM exited"; tail -20 "$RUN/vllm.log"; exit 8; }
  [ "$i" -lt 90 ] || { echo "vLLM did not start in 15 minutes"; tail -20 "$RUN/vllm.log"; exit 8; }
  sleep 10
done
grep -m1 -o "vLLM API server version [^ ]*" "$RUN/vllm.log" >> "$RUN/versions.txt" || true
# The server's own torch and CUDA, which can differ between a container image and an ARM Python environment.
STACK='import torch, vllm; print(f"server stack: vllm {vllm.__version__}, torch {torch.__version__}, CUDA {torch.version.cuda}")'
if [ "$VLLM_MODE" = container ] && [ -n "${LOOP_FAST_START:-}" ]; then
  # Loop jobs (2026-11-23): no second container launch just to print versions (37 s, up to 4 min when many jobs
  # start together); the image and vLLM's version line identify the stack.
  echo "server stack: container $VLLM_IMAGE (vLLM version above)" >> "$RUN/versions.txt"
elif [ "$VLLM_MODE" = container ]; then
  srun --overlap --gres=gpu:0 --container-image="$VLLM_IMAGE" --no-container-mount-home python3 -I -c "$STACK" \
    >> "$RUN/versions.txt" 2>/dev/null || echo "server stack: not recorded" >> "$RUN/versions.txt"
else
  "$VLLM_VENV/bin/python" -I -c "$STACK" >> "$RUN/versions.txt" 2>/dev/null || echo "server stack: not recorded" >> "$RUN/versions.txt"
fi
echo "driver $(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)" >> "$RUN/versions.txt"
cat "$RUN/versions.txt"

# Every second: NVML's counters for this job's GPU or MIG slice (gpu.csv), and the server's KV-cache use and the
# ordinary memory (RSS) of the vLLM server and its engine process (memory.csv; venv mode only, since under pyxis the
# server is not a child of this job and sacct's MaxRSS covers it).
UV_CACHE_DIR=${UV_CACHE_DIR:-${REMOTE_ROOT:-$HOME}/cache/uv} "$UV" run -q --no-project --with nvidia-ml-py==13.615.71 \
  python -I "$LAB_ROOT/lab/bench/gpu_sampler.py" "$RUN/gpu.csv" 1 > "$RUN/gpu_sampler.log" 2>&1 &
GPU_SAMPLER=$!
( set +e +o pipefail  # a slow /metrics answer under load must not end the sampler (it did, 2026-11-11 B200 run)
  echo "time,kv_cache_used_fraction,vllm_rss_mib"
  while true; do
    kv=$(curl -s -m 5 "http://127.0.0.1:$PORT/metrics" | awk '/^vllm:(kv|gpu)_cache_usage_perc/ {print $NF; exit}')
    rss=NA
    [ "$VLLM_MODE" = venv ] && rss=$(ps -o rss= -p "$SRV" --ppid "$SRV" 2>/dev/null | awk '{s += $1} END {printf "%.0f", s / 1024}')
    echo "$(date +%s),${kv:-NA},${rss:-NA}"
    sleep 1
  done ) > "$RUN/memory.csv" 2>/dev/null &
SAMPLER=$!

export LOCAL_BASE_URL=http://127.0.0.1:$PORT/v1 FH_PYTHON VALS_QUESTIONS FA2_KEYS=${FA2_KEYS:-/dev/null}
if [ -z "${GATED:-}" ]; then
  GATE=$RUNS_ROOT/$RUN_NAME/gate-$MODEL_NAME; mkdir -p "$GATE"
  echo "=== $MODEL_NAME one-question check $(date -u +%FT%TZ)"
  # GATE_QUESTIONS_JSONL (loop jobs, 2026-11-23): check on one fixed, fast question instead of the run's first one (an
  # FDR first question took up to 27 min). It only checks that the harness and server work; it is not scored.
  QUESTIONS_JSONL=${GATE_QUESTIONS_JSONL:-${QUESTIONS_JSONL:-}} "$FH_PYTHON" -I "$RUNNER/run_financeharness.py" local "$MODEL_NAME" "$GATE" 1 1 1 >> "$GATE/runner.log" 2>&1 || true
  "$FH_PYTHON" -I - "$GATE" <<'PY' || { echo "$MODEL_NAME: stopping, the one-question check failed"; exit 7; }
import json, sys
from pathlib import Path
generation = json.loads((Path(sys.argv[1]) / "q00-r0" / "generation.json").read_text())
errors = generation.get("errors", [])
assert generation["status"] == "success" and generation["data"], f"no answer: {generation['status']} {errors[:2]}"
assert not any(e.startswith("page reader") for e in errors), errors[:2]
print(f"one-question check passed: {generation['rounds']} rounds, {generation['elapsed_s']:.0f} s, {len(errors)} recorded errors")
PY
fi
# The server's own counters before and after the run (prompt tokens, and how many of them the prefix cache served),
# so lab/loop/compute.py can count the prompt tokens the GPU actually computed for this run's tries alone.
metrics_snapshot() { curl -s -m 30 "http://127.0.0.1:$PORT/metrics" | grep -E '^vllm:(prompt_tokens|generation_tokens|prefix_cache_(queries|hits)|request_success)(_total)?[{ ]' > "$RUN/vllm_counters_$1.txt" || true; }
metrics_snapshot before
echo "=== $MODEL_NAME run $(date -u +%FT%TZ)"
"$FH_PYTHON" -I "$RUNNER/run_financeharness.py" local "$MODEL_NAME" "$RUN" "$REPEATS" "$CONC" "${QUESTIONS:-0}" \
  >> "$RUN/runner.log" 2>&1 || echo "$MODEL_NAME: runner ended with an error (see $RUN/runner.log)"
metrics_snapshot after
stop_all
trap - EXIT
echo "$MODEL_NAME job=$SLURM_JOB_ID gpus=$GPUS seconds=$(( $(date +%s) - STARTED )) cluster=$CLUSTER" >> "$RUN/gpu_time.txt"
if [ "$GRADE_IN_JOB" = 1 ] && [ "$BENCHMARK" = finance-agent-v2 ]; then
  # The job still holds the GPU while grading, so grading counts toward its GPU time.
  export PATH=$(dirname "$UV"):$PATH GYM_DIR FA2_KEYS
  JUDGE=${JUDGE:-openai} "$RUNNER/grade.sh" "$RUN" "$MODEL_NAME" "$REPEATS" || echo "$MODEL_NAME: grading failed (see $RUN/grade.log)"
fi
cat "$RUN/gpu_time.txt"
echo "=== done $(date -u +%FT%TZ)"
