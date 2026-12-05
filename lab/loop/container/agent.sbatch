#!/bin/bash
# The loop's agent A and the lab server, in a container on a CPU queue. Submit from the trusted checkout, with the loop
# settings file (lab/loop/settings.example.env) as the argument and the profile's CPU queue options:
#   sbatch --export=NONE $CPU_SBATCH_ARGS -o "$LOOP_ROOT/state/agent-%j.out" lab/loop/container/agent.sbatch /path/to/loop.env
# The container sees only: the agents' clone of this repository (/work/harness-lab), agent A's home (/work/home), the
# loop's visible folder (/visible, read-only), the scoring request drop (/requests), the pause flags (/control,
# read-only) and lab/loop/container of the trusted checkout (/trusted, read-only). Of all keys, only ANTHROPIC_API_KEY
# goes in. LAB_DASHBOARD_ENV is a KEY=value file with THE_LAB_USER, THE_LAB_PASSWORD and LAB_PORT for the lab server.
#SBATCH --cpus-per-task=8 --mem=32G --time=7-00:00:00 --job-name=lab-agent --no-requeue
set -euo pipefail
SETTINGS=${1:?the loop settings file}
set -a; source "$SETTINGS"; set +a
: "${LOOP_ROOT:?}" "${LOOP_TRUSTED:?}" "${LOOP_AGENT_CLONE:?}" "${LOOP_AGENT_HOME:?}" "${LAB_AGENT_IMAGE:?}" \
  "${ANTHROPIC_KEY_FILE:?}" "${LAB_DASHBOARD_ENV:?}"
TRUSTED=$LOOP_TRUSTED/lab/loop/container   # the pinned trusted checkout (sbatch runs a copy of this file)
LAB_AGENT_KEY=$(sed -n 's/^\(export \)\{0,1\}ANTHROPIC_API_KEY=//p' "$ANTHROPIC_KEY_FILE" | head -1 | tr -d "\"'")
[ -n "$LAB_AGENT_KEY" ] || { echo "no ANTHROPIC_API_KEY in the key file" >&2; exit 2; }
set -a; source "$LAB_DASHBOARD_ENV"; set +a   # THE_LAB_USER, THE_LAB_PASSWORD, LAB_PORT
export LAB_AGENT_KEY HOME=/work/home LAB_MODEL=${LAB_MODEL:-claude-opus-5-5} LAB_INTERVAL=${LAB_INTERVAL:-30m}
echo "lab-agent job $SLURM_JOB_ID on $(hostname), dashboard port $LAB_PORT, model $LAB_MODEL, wake-up every $LAB_INTERVAL"
srun --container-image="$LAB_AGENT_IMAGE" --no-container-mount-home --container-workdir=/work/harness-lab \
  --container-mounts=$LOOP_AGENT_CLONE:/work/harness-lab,$LOOP_AGENT_HOME:/work/home,$LOOP_ROOT/visible:/visible:ro,$LOOP_ROOT/requests:/requests,$LOOP_ROOT/control:/control:ro,$TRUSTED:/trusted:ro \
  --export=LAB_AGENT_KEY,HOME,THE_LAB_USER,THE_LAB_PASSWORD,LAB_PORT,LAB_MODEL,LAB_INTERVAL \
  bash /trusted/supervise.sh
