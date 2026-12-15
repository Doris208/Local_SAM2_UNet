# A4   potsdam RGB → vaihingen IRRG
_base_ = ['../_base_/datasets/uda_isprs.py']

task_id = 'A4'
name = 'potsdamRGB2vaihingenIRRG_sam2_unet'
name_dataset = 'potsdamRGB2vaihingenIRRG'

data = {
    'train': {
        'source': {'domain': 'potsdam', 'view': 'rgb'},
        'target': {'domain': 'vaihingen', 'view': 'irrg'},
    },
}
