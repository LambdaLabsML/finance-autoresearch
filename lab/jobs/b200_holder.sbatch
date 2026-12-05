#!/bin/bash
# Holds a pair of GPUs (two B200s in the study) and runs one practice run per GPU at a time: agent B's passes in
# protocol v1 (since 2026-11-16), and protocol v2's runs with LOOP_RUNNER=slots. The scoring helper writes
# SLOTS/<k>.go (first line: the slot script to run; the rest: KEY=value settings), this job moves it to <k>.busy, runs
# the slot script with the slot number, then writes <k>.exit. SLOTS/stop ends the job. Submit from the trusted checkout,
# with the loop's settings loaded (LOOP_TRUSTED, LOOP_PROFILE) and the profile's queue options:
#   sbatch --export=ALL,SLOTS=$LOOP_ROOT/slots $SLURM_QUEUE_ARGS --gres=gpu:2 --cpus-per-task=64 --mem=128G \
#     --time=12:00:00 --no-requeue -o "$LOOP_ROOT/slots/holder-%j.out" lab/jobs/b200_holder.sbatch
#SBATCH --job-name=lab-b-holder
set -u
SLOTS=${SLOTS:?set at submission}
: "${LOOP_TRUSTED:?}" "${LOOP_PROFILE:?}"
QUEUE_ARGS=$(source "$LOOP_TRUSTED/lab/clusters/$LOOP_PROFILE.env" > /dev/null && printf '%s' "$SLURM_QUEUE_ARGS")
mkdir -p "$SLOTS"
echo "job $SLURM_JOB_ID on $(hostname) from $(date -u +%FT%TZ), CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}" > "$SLOTS/holder.info"
export HOLDER_CVD=${CUDA_VISIBLE_DEVICES:-0,1}
# The partition caps a job at 12 hours: queue a successor that may start an hour before this one ends, and stop taking
# runs when less than 75 minutes remain (the slot script also refuses them then; the helper re-offers them).
END=$(date -d "$(squeue -h -j "$SLURM_JOB_ID" -o %e)" +%s 2>/dev/null || echo $(( $(date +%s) + 43200 )))
if [ ! -f "$SLOTS/stop" ] && [ ! -f "$SLOTS/no-successor" ]; then
  sbatch --export=ALL,SLOTS="$SLOTS" $QUEUE_ARGS --gres=gpu:2 --cpus-per-task=64 --mem=128G \
    --time=12:00:00 --no-requeue --begin="$(date -u -d @$((END - 3600)) +%FT%T)" -o "$SLOTS/holder-%j.out" \
    "$LOOP_TRUSTED/lab/jobs/b200_holder.sbatch" >> "$SLOTS/holder.info" 2>&1 || true
fi
while [ ! -f "$SLOTS/stop" ]; do
  for k in 0 1; do
    if [ -f "$SLOTS/$k.go" ] && [ ! -f "$SLOTS/$k.busy" ] && [ $(( END - $(date +%s) )) -gt 4500 ]; then
      mv "$SLOTS/$k.go" "$SLOTS/$k.busy"; rm -f "$SLOTS/$k.exit"
      ( bash "$(head -1 "$SLOTS/$k.busy")" "$k" "$SLOTS/$k.busy" > "$SLOTS/$k.log" 2>&1
        echo $? > "$SLOTS/$k.exit.tmp"; mv "$SLOTS/$k.exit.tmp" "$SLOTS/$k.exit"; rm -f "$SLOTS/$k.busy" ) &
    fi
  done
  date +%s > "$SLOTS/heartbeat"
  sleep 15
done
wait
