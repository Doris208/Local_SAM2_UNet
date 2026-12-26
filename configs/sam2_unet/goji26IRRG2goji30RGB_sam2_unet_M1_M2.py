# C3   ZN_26 IRRG → HN_30 RGB
_base_ = ['../_base_/datasets/uda_goji.py']

task_id = 'C3'
name = 'goji26IRRG2goji30RGB_sam2_unet_M1_M2'
name_dataset = 'goji26IRRG2goji30RGB'

data = {
    'train': {
        'source': {'domain': 'ZN_26', 'view': 'irrg'},
        'target': {'domain': 'HN_30', 'view': 'rgb'},
    },
}

modules = {'M1': True, 'M2': True}
