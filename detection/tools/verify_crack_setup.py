"""Validate COCO masks and checkpoint compatibility; optionally run one GPU step."""
import argparse
import logging
from pathlib import Path
import sys

import torch
from mmengine.config import Config
from mmengine.logging import MMLogger
from mmengine.runner.checkpoint import load_state_dict
from mmdet.registry import DATASETS, MODELS
from mmdet.utils import register_all_modules
from pycocotools.coco import COCO

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'detection'))
import model  # noqa: E402,F401; registers the local VMamba backbone


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke', action='store_true', help='Run a real AMP GPU optimizer step')
    args = parser.parse_args()
    MMLogger.get_instance('crack_verify', log_level=logging.ERROR)
    register_all_modules()
    print(f'Python: {sys.executable}; torch: {torch.__version__}; CUDA: {torch.cuda.is_available()}')
    cfg = Config.fromfile(str(ROOT / 'detection/configs/crack/mask_rcnn_vmamba_t_crack.py'))
    for split in ('train', 'val', 'test'):
        coco = COCO(str(ROOT / f'crack-seg/annotations/instances_{split}.json'))
        for annotation in coco.anns.values():
            mask = coco.annToMask(annotation)
            if not mask.any():
                raise ValueError(f'{split}: empty rasterized instance {annotation["id"]}')
        print(f'{split}: all {len(coco.anns)} instance masks rasterize successfully')
    network = MODELS.build(cfg.model)
    network.init_weights()
    state = torch.load(cfg.load_from, map_location='cpu', weights_only=True)['state_dict']
    # The backbone loader migrates the original checkpoint's old layer names.
    # strict=True permits only the six deliberately removed prediction tensors.
    current = network.state_dict()
    heads = ('roi_head.bbox_head.fc_cls.', 'roi_head.bbox_head.fc_reg.',
             'roi_head.mask_head.conv_logits.')
    for key, value in current.items():
        if key.startswith(heads):
            state[key] = value
    load_state_dict(network, state, strict=True)
    print('PASS: all pretrained parameters match; only the six prediction tensors are new')
    for split in ('train', 'val', 'test'):
        dataset = DATASETS.build(cfg[f'{split}_dataloader'].dataset)
        sample = dataset[0]
        assert sample['data_samples'].gt_instances.masks is not None
        print(f'{split}: dataset={len(dataset)}, first image shape={tuple(sample["inputs"].shape)}')
    if args.smoke:
        if not torch.cuda.is_available():
            raise RuntimeError('--smoke requires CUDA')
        from mmengine.optim import build_optim_wrapper
        network.cuda().train()
        # One optimizer update on one sample; server batch 16 needs a larger GPU.
        smoke_optim = dict(cfg.optim_wrapper)
        smoke_optim['accumulative_counts'] = 1
        optimizer = build_optim_wrapper(network, smoke_optim)
        dataset = DATASETS.build(cfg.train_dataloader.dataset)
        sample = dataset[0]
        batch = dict(inputs=[sample['inputs']], data_samples=[sample['data_samples']])
        torch.cuda.reset_peak_memory_stats()
        losses = network.train_step(batch, optimizer)
        for key, value in losses.items():
            value = torch.as_tensor(value)
            if not torch.isfinite(value).all():
                raise RuntimeError(f'Non-finite loss: {key}={value}')
        print('PASS: CUDA AMP forward, backward and optimizer step',
              {key: float(value) for key, value in losses.items()})
        print(f'Peak allocated GPU memory: {torch.cuda.max_memory_allocated()/1024**3:.2f} GiB')


if __name__ == '__main__':
    main()
