"""Fail before compiling when nvcc or CUDA runtime headers do not match PyTorch."""
import os
from pathlib import Path
import re
import subprocess

import torch


def check_toolkit(cuda_home, torch_cuda):
    cuda_home = Path(cuda_home)
    nvcc = cuda_home / 'bin/nvcc'
    output = subprocess.check_output([str(nvcc), '--version'], text=True)
    match = re.search(r'release (\d+\.\d+)', output)
    if not match or match.group(1) != torch_cuda:
        raise RuntimeError(f'{nvcc} does not match PyTorch CUDA {torch_cuda}:\n{output}'
                           '\nRerun bash scripts/setup_linux.sh to repair the toolkit.')
    header = cuda_home / 'include/cuda_runtime_api.h'
    match = re.search(r'#define\s+CUDART_VERSION\s+(\d+)', header.read_text())
    major, minor = map(int, torch_cuda.split('.'))
    expected = major * 1000 + minor * 10
    if not match or int(match.group(1)) != expected:
        raise RuntimeError(f'{header} does not match CUDA {torch_cuda}; rerun the installer')
    print(f'PASS: nvcc and CUDA runtime headers match PyTorch CUDA {torch_cuda}')


if __name__ == '__main__':
    check_toolkit(os.environ['CUDA_HOME'], torch.version.cuda)
