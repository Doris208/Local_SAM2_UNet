# Source supervision comes from the selected prepared view.
exp = 'goji_uda'
group = 'ngmseg'
datasets_root = '/root/shared-nvme/datasets'
domains = {
    'ZN_26': {'dataset': 'ngmseg', 'root': 'mydataset/processed/26', 'views': ['irrg', 'rgb']},
    'HN_30': {'dataset': 'ngmseg', 'root': 'mydataset/processed/30', 'views': ['irrg', 'rgb']},
}

target_geometry = {'spatial_mode': 'native'}
target_photometric = {'prob': 0.25, 'brightness_limit': 0.1, 'contrast_limit': 0.1}
normalization = {
    'pixel_scale': 255.0,
    'mean': [0.485, 0.456, 0.406],
    'std': [0.229, 0.224, 0.225],
}
