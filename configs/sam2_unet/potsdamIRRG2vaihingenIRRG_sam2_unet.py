# A2   potsdam IRRG → vaihingen IRRG
_base_ = ['../_base_/datasets/uda_isprs.py']

task_id = 'A2'
name = 'potsdamIRRG2vaihingenIRRG_sam2_unet'
name_dataset = 'potsdamIRRG2vaihingenIRRG'

data = {
    'train': {
        'source': {'domain': 'potsdam', 'view': 'irrg'},
        'target': {'domain': 'vaihingen', 'view': 'irrg'},
    },
}
