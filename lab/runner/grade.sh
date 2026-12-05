#!/bin/bash
# Grade a Finance Agent v2 run with NVIDIA's grader (NeMo Gym's `gym eval reverify`).
# Usage: grade.sh RUN_DIR MODEL REPEATS [LIMIT]
# The judge is gpt-5-mini, the same model for every run, reached through OpenRouter (JUDGE=openrouter, the default,
# which graded every score before 2026-11-10) or through OpenAI's own API (JUDGE=openai). The route is written to
# RUN_DIR/judge.txt.
# Environment: GYM_DIR (NeMo Gym checkout with its .venv and the prepared dataset), VALS_QUESTIONS (Vals'
# data/public.csv), FA2_KEYS (KEY=VALUE file with OPENROUTER_API_KEY, SEC_API_KEY, TAVILY_API_KEY, TIINGO_API_KEY,
# and OPENAI_API_KEY for JUDGE=openai).
set -euxo pipefail
RUN=$(readlink -f "$1") MODEL=$2 REPEATS=$3 LIMIT=${4:-0}  # absolute: grading runs from GYM_DIR
HERE=$(dirname "$(readlink -f "$0")")
GYM=${GYM_DIR:?set GYM_DIR, a NeMo Gym checkout}
KEYS=${FA2_KEYS:?set FA2_KEYS, the key file}
: "${VALS_QUESTIONS:?set VALS_QUESTIONS, data/public.csv in a vals-ai/finance-agent-v2 checkout}"
JUDGE=${JUDGE:-openrouter}
case "$JUDGE" in
  openrouter) JUDGE_URL=https://openrouter.ai/api/v1 JUDGE_MODEL=openai/gpt-5-mini JUDGE_KEY=OPENROUTER_API_KEY ;;
  openai) JUDGE_URL=https://api.openai.com/v1 JUDGE_MODEL=gpt-5-mini JUDGE_KEY=OPENAI_API_KEY ;;
  *) echo "JUDGE must be openrouter or openai, not $JUDGE" >&2; exit 2 ;;
esac

getkey() { grep -E "^(export )?$1=" "$KEYS" | head -1 | cut -d= -f2- | sed -E "s/^['\"]//; s/['\"]$//"; }
{ set +x; } 2>/dev/null  # key values stay out of the trace
# The resources server checks its tool keys at startup even though grading uses none of them.
for name in OPENROUTER_API_KEY SEC_API_KEY TAVILY_API_KEY TIINGO_API_KEY $JUDGE_KEY; do
  value=$(getkey "$name" || true)  # a missing key is reported below, by name
  [ -n "$value" ] || { echo "$name is missing from $KEYS" >&2; exit 3; }
  export "$name=$value"
done
unset value
set -x
# Grading never calls the policy model; this address only satisfies the config.
export POLICY_BASE_URL=http://127.0.0.1:9/v1 POLICY_MODEL_NAME=unused

"$GYM/.venv/bin/python" -I "$HERE/to_gym.py" "$RUN" "$MODEL" "$REPEATS" "$LIMIT"
echo "$JUDGE $JUDGE_MODEL $JUDGE_URL" > "$RUN/judge.txt"
PORT=${GRADE_PORT:-$((21000 + RANDOM % 4000))}
cd "$GYM"
# reverify starts its servers as background processes and leaves them running when it exits, so it runs in its
# own process group and the whole group is stopped after.
setsid .venv/bin/gym eval reverify --benchmark finance_agent_v2 --model-type vllm_model \
  --inputs "$RUN/gym_inputs.jsonl" --rollouts "$RUN/gym_rollouts.jsonl" \
  --output "$RUN/graded.jsonl" --overwrite --concurrency 8 \
  "++head_server.port=$PORT" "++model_endpoint_readiness_timeout_seconds=0" \
  "++search_judge_model_base_url=$JUDGE_URL" "++search_judge_model_name=$JUDGE_MODEL" \
  "++search_judge_model_api_key=\${oc.env:$JUDGE_KEY}" > "$RUN/grade.log" 2>&1 &
GROUP=$!
trap 'kill -TERM -- -$GROUP 2>/dev/null || true' EXIT
wait $GROUP
echo "graded: $(wc -l < "$RUN/graded.jsonl") rows -> $RUN/graded.jsonl"
