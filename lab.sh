#!/bin/bash
# Practice runs of the harness on a Slurm cluster, submitted from this machine. Settings per cluster are in
# lab/clusters/<cluster>.env (see example.env and example-remote.env) and per model in lab/models/<model>.env.
#
#   ./lab.sh init   <cluster>                       remote clusters, once: shared folders, bare repo, Vals' questions
#   ./lab.sh env    <cluster>                       local clusters: build harness/.venv in this checkout
#   ./lab.sh sync   <cluster>                       remote clusters: push this commit and check it out there (each job
#                                                   builds its environments on its node's local disk)
#   ./lab.sh submit <cluster> <run> [repeats] [concurrency] [questions]
#   ./lab.sh status <cluster>
#   ./lab.sh fetch  <cluster> <run>                 copy a remote run back to this machine (to FETCH_ROOT)
#   ./lab.sh rundir <cluster> <run>                 print where that run's results are on this machine
#   ./lab.sh grade  <run-dir> [repeats]             grade a Finance Agent v2 run here, where the judge's key is
#
# MODEL (default qwen3.5-9b), BENCHMARK (default finance-agent-v2), MAX_NUM_SEQS, GPU_MEM_UTIL, VLLM_EXTRA_ARGS, GATED
# and JUDGE are passed to the job. FH_SEC_USER_AGENT (the name and contact email sec.gov requires of automated tools)
# comes from the environment or from LAB_PRIVATE_ENV, a KEY=value file kept out of git. `grade` reads the grader's
# settings from the local profile GRADE_PROFILE (default: LOOP_PROFILE).
# A remote run uses the committed code only: commit first, then sync. Code reaches a remote cluster by git over ssh and
# results come back by rsync; no API key goes to the remote cluster.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && git rev-parse --show-toplevel)
MODEL=${MODEL:-qwen3.5-9b}
PASS=(MODEL BENCHMARK FH_SEC_USER_AGENT MAX_NUM_SEQS GPU_MEM_UTIL VLLM_EXTRA_ARGS GATED JUDGE GAPS)
# Private settings kept out of git: FH_SEC_USER_AGENT, the name and contact email sec.gov requires of automated tools.
PRIVATE=${LAB_PRIVATE_ENV:-$HOME/.config/finance-autoresearch/private.env}
if [ -f "$PRIVATE" ]; then set -a; source "$PRIVATE"; set +a; fi

die() { echo "lab.sh: $*" >&2; exit 2; }
# The graders start servers with uv, which keeps Pythons under $XDG_DATA_HOME/uv. Some shells set XDG_DATA_HOME to
# /tmp, where /tmp/uv may belong to another user; uv's default (~/.local/share) is used instead.
[ "${XDG_DATA_HOME:-}" = /tmp ] && unset XDG_DATA_HOME
load() {  # load a cluster's settings into this shell
  local f=$HERE/lab/clusters/$1.env
  [ -f "$f" ] || die "unknown cluster $1 (have: $(cd "$HERE/lab/clusters" && ls | sed 's/\.env$//' | tr '\n' ' '))"
  CLUSTER=$1; set -a; source "$f"; set +a
}
remote() { ssh -o BatchMode=yes "$SSH_HOST" "$@"; }
exports() {  # NAME=value words for the variables in PASS that are set, quoted for a remote shell
  local v out=""
  for v in "${PASS[@]}"; do [ -n "${!v:-}" ] && out+="$v=$(printf '%q' "${!v}") "; done
  printf '%s' "$out"
}
sha() { git -C "$HERE" rev-parse HEAD; }

cmd=${1:-}; shift || true
case $cmd in
  init)
    load "${1:?cluster}"
    [ "$CLUSTER_KIND" = remote ] || die "init is for remote profiles; a local cluster needs only ./lab.sh env $CLUSTER"
    remote "set -e; mkdir -p $REMOTE_ROOT/{checkouts,runs,data}
      [ -d $REMOTE_ROOT/harness-lab.git ] || git init -q --bare $REMOTE_ROOT/harness-lab.git
      if [ ! -d $REMOTE_ROOT/data/finance-agent-v2 ]; then
        git clone -q https://github.com/vals-ai/finance-agent-v2 $REMOTE_ROOT/data/finance-agent-v2
        git -C $REMOTE_ROOT/data/finance-agent-v2 checkout -q d1709a2
      fi
      echo ready: \$(ls $REMOTE_ROOT)"
    ;;
  env)
    load "${1:?cluster}"
    [ "$CLUSTER_KIND" = local ] || die "on a remote cluster, ./lab.sh sync $CLUSTER and each job build the environment"
    (cd "$HERE/harness" && "$UV" sync --frozen --quiet) && echo "harness environment: $HERE/harness/.venv"
    ;;
  sync)
    load "${1:?cluster}"
    [ "$CLUSTER_KIND" = remote ] || die "a local cluster runs this checkout directly"
    git -C "$HERE" diff --quiet HEAD -- || die "uncommitted changes: commit them first (a remote cluster runs committed code only)"
    S=$(sha)
    git -C "$HERE" push -q -f "$SSH_HOST:$REMOTE_ROOT/harness-lab.git" "HEAD:refs/heads/c-${S:0:12}"
    remote "set -e; D=$CHECKOUTS/${S:0:12}
      if [ ! -d \$D ]; then git -C $REMOTE_ROOT/harness-lab.git worktree add -q --detach \$D $S; fi
      echo synced: \$D"
    ;;
  submit)
    load "${1:?cluster}"; RUN=${2:?run name}; REPEATS=${3:-3}; CONC=${4:-27}; QUESTIONS=${5:-0}
    [[ $RUN =~ ^[A-Za-z0-9._-]+$ ]] || die "run names use letters, digits, dot, dash and underscore"
    [ -f "$HERE/lab/models/$MODEL.env" ] || die "unknown model $MODEL"
    [ -n "${FH_SEC_USER_AGENT:-}" ] || die "no FH_SEC_USER_AGENT (sec.gov refuses undeclared tools): set it in $PRIVATE"
    if [ "$CLUSTER_KIND" = local ]; then
      [ -x "$HERE/harness/.venv/bin/python" ] || die "no harness environment: ./lab.sh env $CLUSTER"
      mkdir -p "$RUNS_ROOT/$RUN"
      # SBATCH_EXTRA (optional) adds per-job options after the cluster's, e.g. --begin, --dependency, --time.
      CLUSTER=$CLUSTER LAB_ROOT=$HERE MODEL=$MODEL sbatch --export=ALL $SBATCH_ARGS ${SBATCH_EXTRA:-} -o "$RUNS_ROOT/$RUN/slurm-%j.out" \
        "$HERE/lab/jobs/practice.sbatch" "$RUN" "$REPEATS" "$CONC" "$QUESTIONS"
    else
      git -C "$HERE" diff --quiet HEAD -- || die "uncommitted changes: commit, then ./lab.sh sync $CLUSTER"
      S=$(sha); D=$CHECKOUTS/${S:0:12}
      remote "test -d $D/harness" || die "commit ${S:0:12} is not on $CLUSTER yet: ./lab.sh sync $CLUSTER"
      OUT=$(remote "set -e; mkdir -p $RUNS_ROOT/$RUN; cd $D
        $(exports) CLUSTER=$CLUSTER LAB_ROOT=$D MODEL=$MODEL sbatch --export=ALL $SBATCH_ARGS \
          -o $RUNS_ROOT/$RUN/slurm-%j.out lab/jobs/practice.sbatch $RUN $REPEATS $CONC $QUESTIONS")
      echo "$OUT"
    fi
    ;;
  status)
    load "${1:?cluster}"
    if [ "$CLUSTER_KIND" = local ]; then squeue -u "$USER" -o "%i %j %T %M %R"; else remote 'squeue -o "%i %u %j %T %M %R"'; fi
    ;;
  fetch)
    load "${1:?cluster}"; RUN=${2:?run name}
    [ "$CLUSTER_KIND" = remote ] || die "runs on a local cluster are already here: $RUNS_ROOT/$RUN"
    mkdir -p "${FETCH_ROOT:?no FETCH_ROOT in the $CLUSTER profile}/$RUN"
    rsync -a "$SSH_HOST:$RUNS_ROOT/$RUN/" "$FETCH_ROOT/$RUN/"
    echo "fetched to $FETCH_ROOT/$RUN"
    ;;
  rundir)
    load "${1:?cluster}"; RUN=${2:?run name}
    if [ "$CLUSTER_KIND" = local ]; then echo "$RUNS_ROOT/$RUN"; else echo "${FETCH_ROOT:?no FETCH_ROOT in the $CLUSTER profile}/$RUN"; fi
    ;;
  grade)
    DIR=${1:?run dir, e.g. the output of ./lab.sh rundir <cluster> <run>, plus /qwen3.5-9b}; REPEATS=${2:-3}
    load "${GRADE_PROFILE:-${LOOP_PROFILE:?set GRADE_PROFILE to the local profile that holds GYM_DIR, VALS_QUESTIONS and FA2_KEYS}}"
    source "$HERE/lab/models/$MODEL.env"
    export PATH=$(dirname "$UV"):$PATH GYM_DIR VALS_QUESTIONS FA2_KEYS
    JUDGE=${JUDGE:-openai} "$HERE/lab/runner/grade.sh" "$DIR" "$MODEL_NAME" "$REPEATS"
    ;;
  *) sed -n '2,20p' "$0"; exit 2 ;;
esac
