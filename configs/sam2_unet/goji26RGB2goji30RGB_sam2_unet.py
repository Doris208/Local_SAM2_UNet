# C4   ZN_26 RGB → HN_30 RGB
_base_ = ['../_base_/datasets/uda_goji.py']

task_id = 'C4'
name = 'goji26RGB2goji30RGB_sam2_unet'
name_dataset = 'goji26RGB2goji30RGB'

data = {
    'train': {
        'source': {'domain': 'ZN_26', 'view': 'rgb'},
        'target': {'domain': 'HN_30', 'view': 'rgb'},
    },
}
