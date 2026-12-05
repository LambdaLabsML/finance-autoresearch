#!/bin/bash
# Build the loop agents' container image (Claude Code + the_lab.api, both pinned) as a CPU job.
#   lab/loop/container/build.sh OUT.sqsh PROFILE      PROFILE: a cluster profile with CPU_SBATCH_ARGS (lab/clusters/)
set -euo pipefail
OUT=${1:?output image path, e.g. /path/to/images/lab-agent-1.sqsh}
HERE=$(cd "$(dirname "$0")/../../.." && pwd)
CPU_ARGS=$(source "$HERE/lab/clusters/${2:?cluster profile name}.env" > /dev/null && printf '%s' "${CPU_SBATCH_ARGS:?no CPU_SBATCH_ARGS in that profile}")
srun $CPU_ARGS --cpus-per-task=8 --mem=16G --time=00:45:00 --job-name=lab-agent-build \
  --container-image=docker://node:22-bookworm --container-remap-root --container-writable --no-container-mount-home \
  --container-save="$OUT" bash -c '
set -euxo pipefail
apt-get update -qq && apt-get install -y -qq python3 python3-venv git curl procps >/dev/null
python3 -m venv /opt/lab
/opt/lab/bin/pip install -q "git+https://github.com/LambdaLabsML/the_lab.api@95012ce"
/opt/lab/bin/the-lab fetch-dashboard --tag main || echo "dashboard not fetched (API still works)"
npm install -g -s @anthropic-ai/claude-code@2.1.322
ln -sf /opt/lab/bin/the-lab /opt/lab/bin/the-lab-agent /usr/local/bin/
{ echo "built $(date -u +%FT%TZ)"; node --version; python3 --version; claude --version; /opt/lab/bin/pip show the-lab-api 2>/dev/null | head -2; } > /opt/lab/VERSIONS
cat /opt/lab/VERSIONS'
echo "image: $OUT"
