#!/usr/bin/env bash
# Source this file in each new shell: source scripts/activate_server.sh
TASK_ACTIVATE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export MAMBA_ROOT_PREFIX="${TASK_ACTIVATE_ROOT}/.mamba"
export VMAMBA_ENV_DIR="${VMAMBA_ENV_DIR:-${TASK_ACTIVATE_ROOT}/.server-env}"
if [[ ! -x "${TASK_ACTIVATE_ROOT}/.bootstrap/bin/micromamba" || ! -x "${VMAMBA_ENV_DIR}/bin/python" ]]; then
    echo 'Run bash scripts/setup_linux.sh first.' >&2
    return 1 2>/dev/null || exit 1
fi
# Conda compiler activation/deactivation hooks read unset variables such as
# ADDR2LINE. Temporarily relax nounset, then restore the caller's shell option.
TASK_ACTIVATE_NOUNSET=0
if [[ $- == *u* ]]; then
    TASK_ACTIVATE_NOUNSET=1
    set +u
fi
if TASK_ACTIVATE_HOOK="$("${TASK_ACTIVATE_ROOT}/.bootstrap/bin/micromamba" shell hook --shell bash)" \
    && eval "${TASK_ACTIVATE_HOOK}" \
    && micromamba activate "${VMAMBA_ENV_DIR}"; then
    TASK_ACTIVATE_STATUS=0
else
    TASK_ACTIVATE_STATUS=$?
fi
if [[ "${TASK_ACTIVATE_NOUNSET}" == 1 ]]; then
    set -u
fi
if [[ "${TASK_ACTIVATE_STATUS}" != 0 ]]; then
    echo 'Environment activation failed. Rerun bash scripts/setup_linux.sh.' >&2
    return "${TASK_ACTIVATE_STATUS}" 2>/dev/null || exit "${TASK_ACTIVATE_STATUS}"
fi
unset TASK_ACTIVATE_NOUNSET TASK_ACTIVATE_HOOK TASK_ACTIVATE_STATUS
# Keep the build toolkit separate from a previously partially installed env.
# A user-specified toolkit wins; otherwise prefer our minimal prefix or an
# existing system 12.1 toolkit. The installer verifies headers before compiling.
TASK_CUDA_SELECTED="${VMAMBA_CUDA_HOME:-}"
if [[ -z "${TASK_CUDA_SELECTED}" ]]; then
    for TASK_CUDA_CANDIDATE in "${TASK_ACTIVATE_ROOT}/.cuda-build" /usr/local/cuda-12.1 /usr/local/cuda-12 /usr/local/cuda "${VMAMBA_ENV_DIR}"; do
        if [[ -x "${TASK_CUDA_CANDIDATE}/bin/nvcc" ]] \
            && "${TASK_CUDA_CANDIDATE}/bin/nvcc" --version | grep -qE 'release 12\.1,'; then
            TASK_CUDA_SELECTED="${TASK_CUDA_CANDIDATE}"
            break
        fi
    done
fi
export CUDA_HOME="${TASK_CUDA_SELECTED:-${VMAMBA_ENV_DIR}}"
unset TASK_CUDA_SELECTED TASK_CUDA_CANDIDATE
export PATH="${CUDA_HOME}/bin:${PATH}"
export LD_LIBRARY_PATH="${CUDA_HOME}/lib:${VMAMBA_ENV_DIR}/lib:${LD_LIBRARY_PATH:-}"
export CC="${VMAMBA_ENV_DIR}/bin/x86_64-conda-linux-gnu-cc"
export CXX="${VMAMBA_ENV_DIR}/bin/x86_64-conda-linux-gnu-c++"
export PYTHONPATH="${TASK_ACTIVATE_ROOT}/detection:${PYTHONPATH:-}"
