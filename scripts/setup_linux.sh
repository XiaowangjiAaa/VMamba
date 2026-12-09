#!/usr/bin/env bash
# Isolated Linux NVIDIA training environment; does not change system Python/CUDA.
set -euo pipefail
TASK_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ "${1:-}" == "--help" ]]; then
    cat <<'EOF'
Usage: bash scripts/setup_linux.sh [--check]
Default: install Python 3.10, CUDA Toolkit 12.1, GCC 11, PyTorch and MMDetection
in .server-env, then compile the local selective-scan CUDA extension.
--check: only check dependencies in the currently active Python environment.
Needs Linux x86_64, NVIDIA GPU+driver, network, curl, tar and bzip2.
Optional: VMAMBA_ENV_DIR=/absolute/path MAX_JOBS=4
EOF
    exit 0
fi
if [[ "${1:-}" == "--check" ]]; then
    exec python "${TASK_ROOT}/scripts/check_server_env.py"
fi
if [[ $# -ne 0 ]]; then
    echo "Unknown arguments; use --help" >&2
    exit 2
fi
[[ "$(uname -s)" == Linux && "$(uname -m)" == x86_64 ]] || {
    echo 'This pinned environment supports Linux x86_64 only.' >&2; exit 1;
}
for command in curl tar bzip2 nvidia-smi; do
    command -v "${command}" >/dev/null || {
        echo "Missing ${command}. Install curl tar bzip2 and an NVIDIA driver first." >&2; exit 1;
    }
done
nvidia-smi
export MAMBA_ROOT_PREFIX="${TASK_ROOT}/.mamba"
TASK_ENV="${VMAMBA_ENV_DIR:-${TASK_ROOT}/.server-env}"
[[ "${TASK_ENV}" == /* ]] || { echo 'VMAMBA_ENV_DIR must be absolute.' >&2; exit 1; }
TASK_MAMBA="${TASK_ROOT}/.bootstrap/bin/micromamba"
if [[ ! -x "${TASK_MAMBA}" ]]; then
    mkdir -p "${TASK_ROOT}/.bootstrap"
    curl --fail --location --retry 3 \
        https://micro.mamba.pm/api/micromamba/linux-64/latest \
        -o "${TASK_ROOT}/.bootstrap/micromamba.tar.bz2"
    tar -xjf "${TASK_ROOT}/.bootstrap/micromamba.tar.bz2" \
        -C "${TASK_ROOT}/.bootstrap" bin/micromamba
fi
# Reconcile existing environments too: cuda-toolkit alone has >= dependencies
# and previously allowed a CUDA 13 nvcc into the CUDA 12.1 metapackage.
TASK_MAMBA_ACTION=create
if [[ -f "${TASK_ENV}/conda-meta/history" ]]; then
    TASK_MAMBA_ACTION=install
fi
"${TASK_MAMBA}" "${TASK_MAMBA_ACTION}" -y -p "${TASK_ENV}" \
    --override-channels --strict-channel-priority \
    -c nvidia/label/cuda-12.1.1 -c conda-forge python=3.10 pip \
    'cuda-version=12.1' 'cuda-toolkit=12.1.1' 'cuda-compiler=12.1.1' \
    'cuda-nvcc=12.1.105' 'cuda-cudart=12.1.105' 'cuda-cudart-dev=12.1.105' \
    'cuda-cccl=12.1.109' gcc_linux-64=11 gxx_linux-64=11
export VMAMBA_ENV_DIR="${TASK_ENV}"
source "${TASK_ROOT}/scripts/activate_server.sh"
python -m pip install 'pip==24.3.1' 'setuptools==69.5.1' wheel
python -m pip install 'torch==2.1.0' 'torchvision==0.16.0' \
    --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r "${TASK_ROOT}/requirements-server.txt"
# Prebuilt CUDA operators: avoid accidentally compiling MMCV on the server.
python -m pip install --no-deps --only-binary=:all: 'mmcv==2.1.0' \
    -f https://download.openmmlab.com/mmcv/dist/cu121/torch2.1/index.html
python -c 'import torch; assert torch.cuda.is_available(), "CUDA driver/GPU is not accessible"'
python "${TASK_ROOT}/scripts/check_cuda_toolkit.py"
export MAX_JOBS="${MAX_JOBS:-4}"
python -m pip install --no-build-isolation --no-deps "${TASK_ROOT}/kernels/selective_scan"
python "${TASK_ROOT}/scripts/check_server_env.py"
printf '\nEnvironment ready. Next:\n  source scripts/activate_server.sh\n  python scripts/prepare_crack_assets.py --download-data\n  bash detection/tools/train_crack.sh\n'
