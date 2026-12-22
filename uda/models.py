"""Trusted model identities. Planning never imports a tensor library."""

from hashlib import sha256
import json

from uda.config import DINO, DINO_NAME, HIERA, PROJECT, require


MODEL_FILES = {HIERA: 'configs/models/sam2_unet_hiera_large.json',
               DINO: f'configs/models/{DINO_NAME}.json'}
DINO_FILES = ('DINOv2UNet.py', 'uda/models.py', MODEL_FILES[DINO], 'third_party/dinov2/LICENSE',
              'third_party/dinov2/__init__.py', 'third_party/dinov2/models/vision_transformer.py',
              *(f'third_party/dinov2/layers/{name}.py' for name in
                ('attention', 'block', 'drop_path', 'layer_scale', 'mlp', 'patch_embed')))


def model_config(backbone):
    return json.loads((PROJECT / MODEL_FILES[backbone]).read_text(encoding='utf-8'))


def definition(backbone, source):
    spec = model_config(backbone)
    weights = spec.pop('pretrained_checkpoint')
    spec['num_classes_source'] = f"{source['domain']}/{source['view']}:num_classes"
    if backbone == DINO:
        require(spec['backbone'] == DINO and spec['model_name'] == 'DINOv2UNet', 'Wrong DINOv2 model config')
        spec['implementation_sha256'] = {
            name: sha256((PROJECT/name).read_bytes()).hexdigest() for name in (*DINO_FILES, 'SAM2UNet.py')}
    return spec, weights


def identify(model, source, requested=None):
    backbone = DINO if model.get('backbone') == DINO else HIERA
    require(requested in (None, backbone), f'Expected {requested}, checkpoint records {backbone}')
    require(model == definition(backbone, source)[0], f'Unrecognized or changed {backbone} model identity')
    return backbone


def build_student(model, source, num_classes, checkpoint_path=None):
    if identify(model, source) == DINO:
        from DINOv2UNet import DINOv2UNet
        return DINOv2UNet(checkpoint_path=checkpoint_path, num_classes=num_classes, config=model)
    from SAM2UNet import SAM2UNet
    return SAM2UNet(checkpoint_path=checkpoint_path, num_classes=num_classes)
