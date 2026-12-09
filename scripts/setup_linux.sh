#!/usr/bin/env bash
# Isolated Linux NVIDIA training environment; does not change system Python/CUDA.
set -euo pipefail
TASK_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ "${1:-}" == "--help" ]]; then
    cat <<'EOF'
Usage: bash scripts/setup_linux.sh [--check | --repair-cuda]
Default: install Python 3.10, GCC 11, PyTorch and MMDetection in .server-env.
Reuse system CUDA 12.1 or install a minimal 57 MB CUDA build toolkit separately.
--repair-cuda: reuse installed Python packages and only repair/build the CUDA op.
--check: only check dependencies in the currently active Python environment.
Needs Linux x86_64, NVIDIA GPU+driver, network, curl, tar and bzip2.
Optional: VMAMBA_ENV_DIR=/absolute/path MAX_JOBS=4
EOF
    exit 0
fi
if [[ "${1:-}" == "--check" ]]; then
    exec python "${TASK_ROOT}/scripts/check_server_env.py"
fi
TASK_REPAIR_CUDA=0
if [[ "${1:-}" == --repair-cuda && $# == 1 ]]; then
    TASK_REPAIR_CUDA=1
elif [[ $# -ne 0 ]]; then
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
# Do not reconcile a legacy cuda-toolkit metapackage: doing so pulls gigabytes
# of unrelated libraries and Nsight. Reuse this Python env and isolate nvcc.
if [[ ! -x "${TASK_ENV}/bin/python" ]]; then
    if [[ "${TASK_REPAIR_CUDA}" == 1 ]]; then
        echo 'Python environment missing. Run the installer without --repair-cuda.' >&2
        exit 1
    fi
    "${TASK_MAMBA}" create -y -p "${TASK_ENV}" --override-channels \
        -c conda-forge python=3.10 pip gcc_linux-64=11 gxx_linux-64=11
fi
export VMAMBA_ENV_DIR="${TASK_ENV}"
source "${TASK_ROOT}/scripts/activate_server.sh"
if [[ "${TASK_REPAIR_CUDA}" == 0 ]]; then
    python -m pip install 'pip==24.3.1' 'setuptools==69.5.1' wheel
    python -m pip install 'torch==2.1.0' 'torchvision==0.16.0' \
        --index-url https://download.pytorch.org/whl/cu121
    python -m pip install -r "${TASK_ROOT}/requirements-server.txt"
    # Prebuilt CUDA operators: avoid accidentally compiling MMCV on the server.
    python -m pip install --no-deps --only-binary=:all: 'mmcv==2.1.0' \
        -f https://download.openmmlab.com/mmcv/dist/cu121/torch2.1/index.html
fi
python -c 'import torch; assert torch.cuda.is_available(), "CUDA driver/GPU is not accessible"'
mkdir -p "${TASK_ROOT}/.bootstrap"
if ! python "${TASK_ROOT}/scripts/check_cuda_toolkit.py" > "${TASK_ROOT}/.bootstrap/cuda-preflight.log" 2>&1; then
    if [[ -n "${VMAMBA_CUDA_HOME:-}" ]]; then
        echo 'VMAMBA_CUDA_HOME is incompatible. Unset it or supply CUDA 12.1.' >&2
        exit 1
    fi
    echo 'No compatible CUDA toolkit found. Installing 5 build-only packages (~57 MB).'
    TASK_CUDA_ACTION=create
    if [[ -f "${TASK_ROOT}/.cuda-build/conda-meta/history" ]]; then
        TASK_CUDA_ACTION=install
    fi
    export MAMBA_DOWNLOAD_THREADS=2
    "${TASK_MAMBA}" "${TASK_CUDA_ACTION}" -y -p "${TASK_ROOT}/.cuda-build" \
        --file "${TASK_ROOT}/scripts/cuda-build-linux-64.lock"
    source "${TASK_ROOT}/scripts/activate_server.sh"
fi
python "${TASK_ROOT}/scripts/check_cuda_toolkit.py"
echo "Building selective scan with CUDA_HOME=${CUDA_HOME}, CXX=${CXX}"
export MAX_JOBS="${MAX_JOBS:-4}"
python -m pip install --no-build-isolation --no-deps "${TASK_ROOT}/kernels/selective_scan"
python "${TASK_ROOT}/scripts/check_server_env.py"
printf '\nEnvironment ready. Next:\n  source scripts/activate_server.sh\n  python scripts/prepare_crack_assets.py --download-data\n  bash detection/tools/train_crack.sh\n'
