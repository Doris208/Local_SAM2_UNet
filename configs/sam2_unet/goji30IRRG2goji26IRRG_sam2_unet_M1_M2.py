# C1   HN_30 IRRG → ZN_26 IRRG
_base_ = ['../_base_/datasets/uda_goji.py']

task_id = 'C1'
name = 'goji30IRRG2goji26IRRG_sam2_unet_M1_M2'
name_dataset = 'goji30IRRG2goji26IRRG'

data = {
    'train': {
        'source': {'domain': 'HN_30', 'view': 'irrg'},
        'target': {'domain': 'ZN_26', 'view': 'irrg'},
    },
}

modules = {'M1': True, 'M2': True}
