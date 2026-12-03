"""Train or sample an original Wan checkpoint. See docs/en/models/wan.md."""

_base_ = ['../_base_/default_runtime.py']

custom_imports = dict(
    imports=[
        'hftrainer.models.wan.family',
        'hftrainer.trainers.wan.family',
        'hftrainer.pipelines.wan.family',
        'hftrainer.datasets.text_to_video.wan_media',
    ],
    allow_failed_imports=False,
)
# Local original-format snapshot, or download only the selected pinned weights.
model = dict(
    type='WanFamilyBundle',
    release=__import__('os').environ.get('WAN_RELEASE', 'Wan2.1-VACE-1.3B'),
    checkpoint_dir=__import__('os').environ.get('WAN_CHECKPOINT'),
    relighting=__import__('os').environ.get('WAN_RELIGHTING') == '1',
)
trainer = dict(type='WanFamilyTrainer')
pipeline = dict(type='WanFamilyPipeline')
inference = dict(task='wan_video')
train_dataloader = dict(
    type='WanManifestDataset',
    manifest=__import__('os').environ.get('WAN_MANIFEST', 'data/wan/train.jsonl'),
    batch_size=1,
    num_workers=0,
    shuffle=True,
)
optimizer = dict(type='Adafactor', lr=1e-5)
lr_scheduler = None
train_cfg = dict(by_epoch=False, max_iters=1000)
accelerator = dict(mixed_precision='bf16', gradient_accumulation_steps=1, find_unused_parameters=True)
work_dir = 'work_dirs/wan/' + model['release']
