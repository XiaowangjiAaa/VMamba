"""Keep COCO features; discard only the class-dependent prediction layers."""
import argparse
from pathlib import Path

import torch


def main():
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path,
                        default=root / 'checkpoints/vmamba_t_mask_rcnn_coco.pth')
    parser.add_argument('--output', type=Path,
                        default=root / 'checkpoints/vmamba_t_mask_rcnn_crack_init.pth')
    args = parser.parse_args()
    checkpoint = torch.load(args.source, map_location='cpu', weights_only=True)
    state = checkpoint['state_dict']
    # Fail rather than silently apply a different VMamba version's weights.
    depths = tuple(max(int(k.split('.')[4]) for k in state
                       if k.startswith(f'backbone.layers.{stage}.blocks.')) + 1
                   for stage in range(4))
    if depths != (2, 2, 9, 2):
        raise ValueError(f'Expected original VMamba-T depths (2,2,9,2), got {depths}')
    prefix = 'backbone.layers.0.blocks.0.'
    a_key = next(k for k in state if k.startswith(prefix) and k.endswith('A_logs'))
    if tuple(state[a_key].shape) != (768, 16):
        raise ValueError(f'Unexpected state-space shape: {a_key}: {state[a_key].shape}')
    heads = ('roi_head.bbox_head.fc_cls.', 'roi_head.bbox_head.fc_reg.',
             'roi_head.mask_head.conv_logits.')
    removed = [k for k in state if k.startswith(heads)]
    if len(removed) != 6:
        raise ValueError(f'Expected 6 prediction tensors, got {removed}')
    filtered = {k: v for k, v in state.items() if k not in removed}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # No optimizer/scheduler state: this checkpoint starts a fresh fine-tune.
    torch.save(dict(state_dict=filtered), args.output)
    print(f'Original VMamba-T confirmed: depths={depths}; {a_key}={tuple(state[a_key].shape)}')
    print('Removed class-specific tensors:\n  ' + '\n  '.join(removed))
    print(f'Saved {len(filtered)} tensors -> {args.output}')


if __name__ == '__main__':
    main()
