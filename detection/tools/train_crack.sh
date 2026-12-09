#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PYTHONPATH="${TASK_ROOT}/detection:${PYTHONPATH:-}"
cd "${TASK_ROOT}"
for split in train val test; do
    if [[ ! -f "crack-seg/annotations/instances_${split}.json" ]]; then
        python detection/tools/convert_crack_to_coco.py
        break
    fi
done
if [[ ! -f checkpoints/vmamba_t_mask_rcnn_crack_init.pth ]]; then
    python detection/tools/prepare_crack_checkpoint.py
fi
exec python detection/tools/train.py \
    detection/configs/crack/mask_rcnn_vmamba_t_crack.py \
    --work-dir work_dirs/vmamba_t_crack "$@"
