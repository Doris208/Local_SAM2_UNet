# A1   vaihingen IRRG → potsdam IRRG
_base_ = ['../_base_/datasets/uda_isprs.py']

task_id = 'A1'
name = 'vaihingenIRRG2potsdamIRRG_sam2_unet_M1_M2'
name_dataset = 'vaihingenIRRG2potsdamIRRG'

data = {
    'train': {
        'source': {'domain': 'vaihingen', 'view': 'irrg'},
        'target': {'domain': 'potsdam', 'view': 'irrg'},
    },
}

modules = {'M1': True, 'M2': True}
