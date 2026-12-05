#!/bin/bash
# Keep the loop's agents working (protocol v2): an agent whose session has been quiet for 30+ minutes is restarted
# (stop flag, then clear: its supervisor ends and restarts its loop), at most once every 45 minutes per agent, unless
# it is stopped or paused by its spend cap. A fresh session re-reads its instructions, /visible/v2/NOTICES.md and the
# lab's messages. Replaces the v1 idle watchdogs. Log: $LOOP_V2_STATE/wake.log
# Settings (environment): LOOP_ROOT and LOOP_ROOT_B (the agents' control/ folders), LOOP_AGENT_HOME and
# LOOP_AGENT_HOME_B (their homes, which hold their session logs), LOOP_V2_STATE. Job names as in container/agent*.sbatch.
LOG=${LOOP_V2_STATE:?}/wake.log
declare -A LAST=()
agent() {  # name control_dir home job_name
  local name=$1 ctl=$2 home=$3 job=$4 f t quiet out
  [ -f "$ctl/stop" ] || [ -f "$ctl/paused-$(date -u +%F)" ] && return
  squeue -h -u "$(id -un)" -n "$job" -t RUNNING | grep -q . || return
  f=$(ls -t "$home"/.claude/projects/*/*.jsonl 2>/dev/null | head -1); [ -n "$f" ] || return
  # The session's last timestamped entry, not the file time (the file is touched without new turns).
  t=$(tail -200 "$f" | python3 -I -c 'import json, sys, datetime as d
ts = [json.loads(l).get("timestamp") for l in sys.stdin if l.strip().startswith("{")]
ts = [x for x in ts if x]
print(int(d.datetime.fromisoformat(ts[-1].replace("Z", "+00:00")).timestamp()) if ts else 0)' 2>/dev/null)
  quiet=$(( $(date +%s) - ${t:-0} ))
  [ "$quiet" -lt 1800 ] && return
  [ $(( $(date +%s) - ${LAST[$name]:-0} )) -lt 2700 ] && return
  echo "$(date -u +%FT%TZ) agent $name quiet ${quiet}s: restarting its session" >> "$LOG"
  touch "$ctl/stop"; sleep 90; rm -f "$ctl/stop"; LAST[$name]=$(date +%s)
}
while :; do
  agent A "${LOOP_ROOT:?}/control" "${LOOP_AGENT_HOME:?}" lab-agent
  agent B "${LOOP_ROOT_B:?}/control" "${LOOP_AGENT_HOME_B:?}" lab-agent-b
  sleep 300
done
