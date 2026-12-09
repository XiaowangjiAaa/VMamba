# The local COCO checkpoint is the original VMamba-T (2, 2, 9, 2),
# NOT vssm1/VMambav2-T (2, 2, 8, 2).
_base_ = ['../vssm/mask_rcnn_vssm_fpn_coco_tiny.py']

# MMEngine substitutes fileDirname before parsing; paths work from any cwd.
data_root = '{{fileDirname}}/../../../crack-seg/'
metainfo = dict(classes=('crack',), palette=[(255, 80, 80)])

model = dict(
    # Current source rejects the old default v2/core backend. v03 uses the
    # equivalent four-direction scan with the supported oflex CUDA kernel.
    backbone=dict(pretrained=None, init_cfg=None, forward_type='v03',
                  use_checkpoint=True),
    roi_head=dict(bbox_head=dict(num_classes=1), mask_head=dict(num_classes=1)))

train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', with_bbox=True, with_mask=True),
    dict(type='Resize', scale=(640, 640), keep_ratio=True),
    dict(type='RandomFlip', prob=0.5),
    dict(type='PackDetInputs')]
test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='Resize', scale=(640, 640), keep_ratio=True),
    dict(type='LoadAnnotations', with_bbox=True, with_mask=True),
    dict(type='PackDetInputs', meta_keys=(
        'img_id', 'img_path', 'ori_shape', 'img_shape', 'scale_factor'))]

train_dataloader = dict(
    batch_size=16, num_workers=4,
    dataset=dict(data_root=data_root, metainfo=metainfo,
                 ann_file='annotations/instances_train.json',
                 data_prefix=dict(img='images/train/'),
                 filter_cfg=dict(filter_empty_gt=False, min_size=1),
                 pipeline=train_pipeline))
val_dataloader = dict(
    num_workers=2,
    dataset=dict(data_root=data_root, metainfo=metainfo,
                 ann_file='annotations/instances_val.json',
                 data_prefix=dict(img='images/val/'), pipeline=test_pipeline))
test_dataloader = dict(
    num_workers=2,
    dataset=dict(data_root=data_root, metainfo=metainfo,
                 ann_file='annotations/instances_test.json',
                 data_prefix=dict(img='images/test/'), pipeline=test_pipeline))
val_evaluator = dict(ann_file=data_root + 'annotations/instances_val.json',
                     metric=['bbox', 'segm'])
test_evaluator = dict(ann_file=data_root + 'annotations/instances_test.json',
                      metric=['bbox', 'segm'])

max_epochs = 100
train_cfg = dict(max_epochs=max_epochs, val_interval=1)
param_scheduler = [
    dict(type='LinearLR', start_factor=0.001, by_epoch=False, begin=0, end=500),
    dict(type='MultiStepLR', by_epoch=True, begin=0, end=max_epochs,
         milestones=[70, 90], gamma=0.1)]

# Batch size is per GPU. One GPU uses an effective batch of 16, no accumulation.
optim_wrapper = dict(type='AmpOptimWrapper', loss_scale='dynamic',
                     accumulative_counts=1, optimizer=dict(lr=0.0001))
auto_scale_lr = dict(enable=False, base_batch_size=16)
default_hooks = dict(checkpoint=dict(
    interval=1, max_keep_ckpts=3, save_best='coco/segm_mAP', rule='greater'))
load_from = '{{fileDirname}}/../../../checkpoints/vmamba_t_mask_rcnn_crack_init.pth'
resume = False
