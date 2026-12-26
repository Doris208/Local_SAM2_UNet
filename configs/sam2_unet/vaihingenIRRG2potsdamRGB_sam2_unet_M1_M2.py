# A3   vaihingen IRRG → potsdam RGB
_base_ = ['../_base_/datasets/uda_isprs.py']

task_id = 'A3'
name = 'vaihingenIRRG2potsdamRGB_sam2_unet_M1_M2'
name_dataset = 'vaihingenIRRG2potsdamRGB'

data = {
    'train': {
        'source': {'domain': 'vaihingen', 'view': 'irrg'},
        'target': {'domain': 'potsdam', 'view': 'rgb'},
    },
}

modules = {'M1': True, 'M2': True}
