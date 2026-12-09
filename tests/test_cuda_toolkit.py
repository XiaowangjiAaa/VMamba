"""Regression checks for mixed CUDA compiler/header versions in server installs."""
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from check_cuda_toolkit import check_toolkit


class ToolkitCompatibility(unittest.TestCase):
    def fixture(self, root, compiler='12.1', runtime=12010):
        (root / 'bin').mkdir()
        (root / 'include').mkdir()
        nvcc = root / 'bin/nvcc'
        nvcc.write_text(f'#!/bin/sh\necho "Cuda compilation tools, release {compiler}, V0"\n')
        nvcc.chmod(0o755)
        (root / 'include/cuda_runtime_api.h').write_text(f'#define CUDART_VERSION {runtime}\n')

    def test_matching_toolchain(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.fixture(root)
            check_toolkit(root, '12.1')

    def test_reject_cuda13_compiler(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.fixture(root, compiler='13.3')
            with self.assertRaisesRegex(RuntimeError, 'does not match PyTorch'):
                check_toolkit(root, '12.1')

    def test_reject_mixed_runtime_headers(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.fixture(root, runtime=13030)
            with self.assertRaisesRegex(RuntimeError, 'does not match CUDA'):
                check_toolkit(root, '12.1')


if __name__ == '__main__':
    unittest.main()
