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
export CUDA_HOME="${VMAMBA_ENV_DIR}"
export PATH="${CUDA_HOME}/bin:${PATH}"
export LD_LIBRARY_PATH="${CUDA_HOME}/lib:${LD_LIBRARY_PATH:-}"
export CC="${VMAMBA_ENV_DIR}/bin/x86_64-conda-linux-gnu-cc"
export CXX="${VMAMBA_ENV_DIR}/bin/x86_64-conda-linux-gnu-c++"
export PYTHONPATH="${TASK_ACTIVATE_ROOT}/detection:${PYTHONPATH:-}"
