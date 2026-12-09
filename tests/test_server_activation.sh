#!/usr/bin/env bash
# Regression: Conda compiler hooks must work under setup_linux.sh's set -u.
set -euo pipefail
task_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
task_fixture="$(mktemp -d)"
trap 'rm -rf -- "${task_fixture}"' EXIT
mkdir -p "${task_fixture}/scripts" "${task_fixture}/.bootstrap/bin" "${task_fixture}/.server-env/bin"
cp "${task_root}/scripts/activate_server.sh" "${task_fixture}/scripts/activate_server.sh"
touch "${task_fixture}/.server-env/bin/python"
chmod +x "${task_fixture}/.server-env/bin/python"
cat > "${task_fixture}/.bootstrap/bin/micromamba" <<'EOF'
#!/usr/bin/env bash
cat <<'HOOK'
micromamba() {
    : "$ADDR2LINE"
    return "${VMAMBA_TEST_STATUS:-0}"
}
HOOK
EOF
chmod +x "${task_fixture}/.bootstrap/bin/micromamba"
mkdir -p "${task_fixture}/.cuda-build/bin"
printf '#!/bin/sh\necho "Cuda compilation tools, release 12.1, V12.1.105"\n' > "${task_fixture}/.cuda-build/bin/nvcc"
printf '#!/bin/sh\necho "Cuda compilation tools, release 13.3, V13.3"\n' > "${task_fixture}/.server-env/bin/nvcc"
chmod +x "${task_fixture}/.cuda-build/bin/nvcc" "${task_fixture}/.server-env/bin/nvcc"
unset VMAMBA_ENV_DIR ADDR2LINE
bash -euo pipefail -c '
    export VMAMBA_CUDA_HOME="$1/.server-env"
    source "$1/scripts/activate_server.sh"
    [[ $- == *u* ]]
    [[ "$CUDA_HOME" == "$1/.server-env" ]]
' _ "${task_fixture}"
bash -eo pipefail -c '
    export VMAMBA_CUDA_HOME="$1/.server-env"
    source "$1/scripts/activate_server.sh"
    [[ $- != *u* ]]
' _ "${task_fixture}"
bash -euo pipefail -c '
    unset VMAMBA_CUDA_HOME
    source "$1/scripts/activate_server.sh"
    [[ "$CUDA_HOME" == "$1/.cuda-build" ]]
    [[ "$(command -v nvcc)" == "$1/.cuda-build/bin/nvcc" ]]
' _ "${task_fixture}"
VMAMBA_TEST_STATUS=7 bash -euo pipefail -c '
    if source "$1/scripts/activate_server.sh"; then exit 1; else status=$?; fi
    [[ "$status" == 7 && $- == *u* ]]
    [[ -z "${CUDA_HOME:-}" ]]
' _ "${task_fixture}"
echo 'PASS: shell option preservation, activation failure propagation, isolated CUDA 12.1 preference over legacy CUDA 13'
