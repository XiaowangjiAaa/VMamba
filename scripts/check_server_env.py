"""Check the pinned detection environment and execute compiled GPU operators."""
import importlib
from importlib.metadata import version
from pathlib import Path
import sys

import torch

for package, expected in {
    'torch': '2.1.0', 'torchvision': '0.16.0', 'mmcv': '2.1.0',
    'mmengine': '0.10.1', 'mmdet': '3.3.0', 'mmsegmentation': '1.2.2',
    'numpy': '1.24.4', 'timm': '0.4.12',
}.items():
    actual = version(package)
    print(f'{package}: {actual}')
    if actual.split('+')[0] != expected:
        raise RuntimeError(f'Expected {package}=={expected}; got {actual}')
if not torch.cuda.is_available():
    raise RuntimeError('CUDA unavailable: check the host driver and GPU allocation')
print(f'GPU: {torch.cuda.get_device_name(0)}; torch CUDA: {torch.version.cuda}')
if torch.version.cuda != '12.1':
    raise RuntimeError('Expected the PyTorch CUDA 12.1 build')
if torch.cuda.get_device_capability()[0] >= 10:
    raise RuntimeError('This PyTorch 2.1 stack predates this GPU; use an Ampere/Ada/Hopper server')
from mmcv.ops import nms
boxes = torch.tensor([[0., 0., 10., 10.], [1., 1., 11., 11.]], device='cuda')
nms(boxes, torch.tensor([0.9, 0.8], device='cuda'), 0.5)
scan_module = importlib.import_module('selective_scan_cuda_oflex')
print(f'oflex extension: {scan_module.__file__}')
root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / 'detection'))
import model  # noqa: E402,F401
from mmengine.config import Config
cfg = Config.fromfile(str(root / 'detection/configs/crack/mask_rcnn_vmamba_t_crack.py'))
print(f'Training config: batch/GPU={cfg.train_dataloader.batch_size}, '
      f'accumulation={cfg.optim_wrapper.accumulative_counts}, '
      f'epochs={cfg.train_cfg.max_epochs}, lr={cfg.optim_wrapper.optimizer.lr}')
from models.csms6s import selective_scan_fn
u = torch.randn(1, 8, 16, device='cuda', requires_grad=True)
delta = torch.randn_like(u)
a = -torch.rand(8, 2, device='cuda')
b = torch.randn(1, 4, 2, 16, device='cuda')
c = torch.randn_like(b)
selective_scan_fn(u, delta, a, b, c, backend='oflex').sum().backward()
torch.cuda.synchronize()
assert torch.isfinite(u.grad).all()
print('PASS: MMCV CUDA NMS, local VMamba import, oflex CUDA forward/backward')
