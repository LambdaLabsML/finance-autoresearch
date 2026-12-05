#!/bin/bash
# Agent B (since 2026-11-16): a second loop agent in its own container on a CPU queue. It joins agent A's lab server
# (same repository, its own worktree, role "b": .the_lab/PROMPT.b.md). Submit from the trusted checkout once agent A's
# job (lab-agent) runs, with the loop settings file as the argument:
#   sbatch --export=NONE $CPU_SBATCH_ARGS -o "$LOOP_ROOT_B/state/agent-b-%j.out" lab/loop/container/agent-b.sbatch /path/to/loop.env
# The container sees: the shared clone (/work/harness-lab), agent B's home (/work/home), the loop's visible folder
# (/visible, read-only, shared with agent A), the request drop (/requests, shared), agent B's own pause flags (/control,
# read-only, from LOOP_ROOT_B) and lab/loop/container of the trusted checkout. Protocol v1 scored agent B's changes on
# the held GPU pair (lab/jobs/b200_holder.sbatch); protocol v2 scores both agents' changes the same way.
#SBATCH --cpus-per-task=8 --mem=32G --time=7-00:00:00 --job-name=lab-agent-b --no-requeue
set -euo pipefail
SETTINGS=${1:?the loop settings file}
set -a; source "$SETTINGS"; set +a
: "${LOOP_ROOT:?}" "${LOOP_ROOT_B:?}" "${LOOP_TRUSTED:?}" "${LOOP_AGENT_CLONE:?}" "${LOOP_AGENT_HOME_B:?}" \
  "${LAB_AGENT_IMAGE:?}" "${ANTHROPIC_KEY_FILE:?}" "${LAB_DASHBOARD_ENV:?}"
TRUSTED=$LOOP_TRUSTED/lab/loop/container
LAB_AGENT_KEY=$(sed -n 's/^\(export \)\{0,1\}ANTHROPIC_API_KEY=//p' "$ANTHROPIC_KEY_FILE" | head -1 | tr -d "\"'")
[ -n "$LAB_AGENT_KEY" ] || { echo "no ANTHROPIC_API_KEY in the key file" >&2; exit 2; }
set -a; source "$LAB_DASHBOARD_ENV"; set +a   # THE_LAB_USER, THE_LAB_PASSWORD, LAB_PORT
A_NODE=$(squeue -h -u "$(id -un)" -n lab-agent -t RUNNING -o %N | head -1)
[ -n "$A_NODE" ] || { echo "agent A's container (job lab-agent) is not running; its lab server is needed" >&2; exit 2; }
export LAB_AGENT_KEY HOME=/work/home LAB_MODEL=${LAB_MODEL:-claude-opus-5-5} LAB_INTERVAL=${LAB_INTERVAL:-30m}
export LAB_URL=http://$A_NODE:$LAB_PORT/api/v1
echo "lab-agent-b job $SLURM_JOB_ID on $(hostname), lab server $LAB_URL, model $LAB_MODEL, wake-up every $LAB_INTERVAL"
srun --container-image="$LAB_AGENT_IMAGE" --no-container-mount-home --container-workdir=/work/harness-lab \
  --container-mounts=$LOOP_AGENT_CLONE:/work/harness-lab,$LOOP_AGENT_HOME_B:/work/home,$LOOP_ROOT/visible:/visible:ro,$LOOP_ROOT/requests:/requests,$LOOP_ROOT_B/control:/control:ro,$TRUSTED:/trusted:ro \
  --export=LAB_AGENT_KEY,HOME,THE_LAB_USER,THE_LAB_PASSWORD,LAB_URL,LAB_MODEL,LAB_INTERVAL \
  bash /trusted/supervise-b.sh
