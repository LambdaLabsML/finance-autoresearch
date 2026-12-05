#!/bin/bash
# One-time setup of a remote cluster for VLLM_MODE=venv profiles (lab/clusters/example-remote.env): uv, vLLM 0.30.0
# from its wheel for this machine, and the 9B weights at the revision every run used. Run it on that cluster's login
# node, from a checkout, with the profile's REMOTE_ROOT; it writes only under that folder. No API keys are needed.
#   lab/setup/vllm_env.sh REMOTE_ROOT
# PYTHON (default /usr/bin/python3.12) is the interpreter the vLLM environment is built on.
set -euxo pipefail
ROOT=${1:?REMOTE_ROOT from the cluster profile}
PYTHON=${PYTHON:-/usr/bin/python3.12}
UV_VERSION=0.12.10                       # the uv version the study used
REVISION=c202236235762e1c871ad0ccb60c8ee5ba337b9a   # Qwen/Qwen3.5-9B, as in lab/models/qwen3.5-9b.env
mkdir -p $ROOT/{bin,envs,cache/uv,cache/hf,src,runs,data}
export UV_CACHE_DIR=$ROOT/cache/uv HF_HOME=$ROOT/cache/hf

cd $ROOT/bin
TARBALL=uv-$(uname -m)-unknown-linux-gnu.tar.gz
curl -fsSLO https://github.com/astral-sh/uv/releases/download/$UV_VERSION/$TARBALL
curl -fsSLO https://github.com/astral-sh/uv/releases/download/$UV_VERSION/$TARBALL.sha256
sha256sum -c $TARBALL.sha256
tar -xzf $TARBALL --strip-components=1
./uv --version

$ROOT/bin/uv venv --python "$PYTHON" $ROOT/envs/vllm-0.30.0
$ROOT/bin/uv pip install --python $ROOT/envs/vllm-0.30.0/bin/python vllm==0.30.0
# Each node's local copy (lab/setup/vllm_local_env.sh) installs exactly these versions.
$ROOT/bin/uv pip freeze --python $ROOT/envs/vllm-0.30.0/bin/python > $ROOT/envs/vllm-0.30.0.freeze.txt
$ROOT/envs/vllm-0.30.0/bin/python -I -c "import torch, vllm; print('vllm', vllm.__version__, 'torch', torch.__version__, 'cuda', torch.version.cuda, 'cuda available', torch.cuda.is_available())"

$ROOT/envs/vllm-0.30.0/bin/python -I -c "from huggingface_hub import snapshot_download; print(snapshot_download('Qwen/Qwen3.5-9B', revision='$REVISION', cache_dir='$HF_HOME/hub'))"
echo SETUP-DONE
