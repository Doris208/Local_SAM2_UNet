# Shared engineering defaults. Both students use the same successful-update budget.
seed = 2026
device = 'cuda'
precision = 'bf16'
deterministic = False
cudnn_benchmark = False
runner = {'max_iters': 15000, 'max_consecutive_skips': 100}
data = {'train_batch_size': 4, 'val_batch_size': 1, 'num_workers': 4, 'pin_memory': True, 'drop_last': False}
optimizer = {'type': 'AdamW', 'lr': 0.0006, 'weight_decay': 0.01, 'betas': [0.9, 0.999]}
lr_scheduler = {'type': 'CosineAnnealingLR', 'eta_min': 1e-7}
loss = {'type': 'CrossEntropyLoss', 'head_weights': [1.0, 0.4, 0.4]}
selection = 'target_val/global_tile_mIoU/strict_max'
evaluation = {'interval': 500, 'save_best': 'val_tile_mIoU', 'inference_mode': 'whole',
              'tile_fusion': True, 'crop_size': [512, 512], 'stride': [512, 512]}
checkpoint = {'interval': 500}
logging = {'interval': 10, 'vis_num_samples': 4}
