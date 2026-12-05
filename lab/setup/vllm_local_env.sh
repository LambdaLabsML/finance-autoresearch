#!/bin/bash
# Build the vLLM environment on this node's local disk (run by practice.sbatch in VLLM_MODE=venv when it is missing).
# A shared drive can serve big files (model weights) fast but small files slowly, and importing vLLM reads thousands
# of them, which stalled the server for over 8 minutes in our runs. Installs exactly the versions in the shared
# environment's freeze file (written by lab/setup/vllm_env.sh), so every node runs the same stack.
#   lab/setup/vllm_local_env.sh LOCAL_ROOT FREEZE_FILE UV
# PYTHON (default /usr/bin/python3.12) is the interpreter the environment is built on.
set -euxo pipefail
LOCAL=${1:?LOCAL_ROOT from the cluster profile} FREEZE=${2:?the shared vllm-0.30.0.freeze.txt} UV=${3:?path to uv}
mkdir -p $LOCAL/envs $LOCAL/uv-cache
export UV_CACHE_DIR=$LOCAL/uv-cache
ENV=$LOCAL/envs/vllm-0.30.0
if [ ! -x $ENV/bin/vllm ]; then
  "$UV" venv --python "${PYTHON:-/usr/bin/python3.12}" $ENV
  "$UV" pip install --python $ENV/bin/python -r "$FREEZE"
fi
$ENV/bin/python -I -c "import vllm, torch; print(f'{__import__(\"socket\").gethostname()}: vllm {vllm.__version__}, torch {torch.__version__}')"
