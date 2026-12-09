#!/usr/bin/env bash
# Source this file in each new shell: source scripts/activate_server.sh
TASK_ACTIVATE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export MAMBA_ROOT_PREFIX="${TASK_ACTIVATE_ROOT}/.mamba"
export VMAMBA_ENV_DIR="${VMAMBA_ENV_DIR:-${TASK_ACTIVATE_ROOT}/.server-env}"
if [[ ! -x "${TASK_ACTIVATE_ROOT}/.bootstrap/bin/micromamba" || ! -x "${VMAMBA_ENV_DIR}/bin/python" ]]; then
    echo 'Run bash scripts/setup_linux.sh first.' >&2
    return 1 2>/dev/null || exit 1
fi
eval "$("${TASK_ACTIVATE_ROOT}/.bootstrap/bin/micromamba" shell hook --shell bash)"
micromamba activate "${VMAMBA_ENV_DIR}"
export CUDA_HOME="${VMAMBA_ENV_DIR}"
export PATH="${CUDA_HOME}/bin:${PATH}"
export LD_LIBRARY_PATH="${CUDA_HOME}/lib:${LD_LIBRARY_PATH:-}"
export CC="${VMAMBA_ENV_DIR}/bin/x86_64-conda-linux-gnu-cc"
export CXX="${VMAMBA_ENV_DIR}/bin/x86_64-conda-linux-gnu-c++"
export PYTHONPATH="${TASK_ACTIVATE_ROOT}/detection:${PYTHONPATH:-}"
