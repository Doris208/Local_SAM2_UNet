# Source supervision comes from the selected prepared view.
exp = 'isprs_uda'
group = 'isprs'
datasets_root = '/root/shared-nvme/datasets'
domains = {
    'vaihingen': {'dataset': 'vaihingen', 'root': 'vaihingen/processed', 'views': ['irrg']},
    'potsdam': {'dataset': 'potsdam', 'root': 'potsdam/processed', 'views': ['irrg', 'rgb']},
}

target_geometry = {'spatial_mode': 'random_crop', 'crop_size': [512, 512]}
normalization = {
    'pixel_scale': 255.0,
    'mean': [0.485, 0.456, 0.406],
    'std': [0.229, 0.224, 0.225],
}
