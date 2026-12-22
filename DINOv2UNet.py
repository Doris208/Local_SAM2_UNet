"""DINOv2 ViT-L/14 with the SAM2-UNet adapters, four RFBs and three logits heads."""

from collections.abc import Mapping

import torch
from torch import nn
from torch.nn import functional as F

from SAM2UNet import Adapter, RFB_modified, Up
from third_party.dinov2.models.vision_transformer import vit_large
from uda.config import DINO, require
from uda.extensions import feature_levels
from uda.models import model_config


def _load_backbone(encoder, path):
    state = torch.load(path, map_location='cpu', weights_only=True)
    expected = encoder.state_dict()
    require(isinstance(state, Mapping) and state.keys() == expected.keys(),
            f'{path}: expected raw DINOv2-L/14 state_dict without registers, prefixes or extra keys')
    for key, value in expected.items():
        tensor = state[key]
        require(isinstance(tensor, torch.Tensor) and tensor.shape == value.shape and tensor.is_floating_point(),
                f'{path}: invalid DINOv2-L/14 tensor {key}, expected {tuple(value.shape)}')
    encoder.load_state_dict(state, strict=True)


def _axis_weights(length, padded, stride, device):
    # Sample the 1-D basis at original-image pixel centers. Applying the two
    # axes separately avoids atomic CUDA grid_sample backward on feature maps.
    n = (length + stride - 1) // stride
    patches = padded // 14
    centers = torch.arange(n, dtype=torch.float32, device=device) + 0.5
    x = 2 * centers * length / (n * padded) - 1
    grid = torch.stack((x, torch.zeros_like(x)), -1).view(1, 1, n, 2)
    basis = torch.eye(patches, dtype=torch.float32, device=device).view(1, patches, 1, patches)
    return F.grid_sample(basis, grid, mode='bilinear', padding_mode='border', align_corners=False)[0, :, 0]


def _align(feature, size, padded, stride):
    with torch.autocast(device_type=feature.device.type, enabled=False):
        wy, wx = (_axis_weights(n, p, stride, feature.device) for n, p in zip(size, padded))
        return (wy.T @ feature.float() @ wx).to(feature.dtype)


class DINOv2UNet(nn.Module):
    def __init__(self, checkpoint_path=None, num_classes=5, *, config=None):
        super().__init__()
        if config is None:
            config = model_config(DINO)
        require(num_classes == 5, 'DINOv2 comparison requires five classes')
        self.num_classes = num_classes
        options = dict(config['encoder'])
        fixed = {key: options.pop(key) for key in ('embed_dim', 'depth', 'num_heads')}
        require(fixed == dict(embed_dim=1024, depth=24, num_heads=16)
                and options == dict(img_size=518, patch_size=14, init_values=1.0, ffn_layer='mlp',
                                    block_chunks=0, num_register_tokens=0, interpolate_antialias=False,
                                    interpolate_offset=0.1), 'Expected plain DINOv2 ViT-L/14 hub parameters')
        self.encoder = vit_large(**options)
        require(len(self.encoder.blocks) == 24 and self.encoder.num_heads == 16
                and self.encoder.register_tokens is None and not self.encoder.chunked_blocks
                and self.encoder.patch_embed.proj.weight.shape == (1024, 3, 14, 14)
                and self.encoder.pos_embed.shape == (1, 1370, 1024), 'Unexpected DINOv2-L/14 layout')
        if checkpoint_path is not None:
            _load_backbone(self.encoder, checkpoint_path)
        self.encoder.requires_grad_(False).eval()
        self.encoder.blocks = nn.ModuleList(Adapter(block) for block in self.encoder.blocks)
        self.indices = config['feature_blocks']
        self.strides = config['strides']
        channels = [144, 288, 576, 1152]
        require(self.indices == [4, 11, 17, 23] and self.strides == [4, 8, 16, 32]
                and config['projection'] == dict(kernel=1, bias=False, channels=channels),
                'Unexpected DINOv2 pyramid specification')
        self.projections = nn.ModuleList(nn.Conv2d(1024, c, 1, bias=False) for c in channels)
        self.rfb1, self.rfb2, self.rfb3, self.rfb4 = (RFB_modified(c, 64) for c in channels)
        self.up1, self.up2, self.up3, self.up4 = (Up(128, 64) for _ in range(4))
        self.side1 = nn.Conv2d(64, num_classes, kernel_size=1)
        self.side2 = nn.Conv2d(64, num_classes, kernel_size=1)
        self.head = nn.Conv2d(64, num_classes, kernel_size=1)

    def train(self, mode=True):
        super().train(mode)
        if mode:
            self.encoder.eval()
            for wrapper in self.encoder.blocks:
                wrapper.training = True
                wrapper.prompt_learn.train()
        return self

    def forward(self, x, *, feature_hook=None, role='student'):
        require(x.ndim == 4 and x.shape[1] == 3 and min(x.shape) > 0 and x.is_floating_point(),
                'Expected floating-point BCHW input with three channels')
        input_size = h, w = x.shape[-2:]
        x = F.pad(x, (0, -w % 14, 0, -h % 14))
        padded = hp, wp = x.shape[-2:]
        features = self.encoder.get_intermediate_layers(
            x, n=self.indices, reshape=True, norm=True, return_class_token=False)
        require(len(features) == 4 and all(f.shape == (len(x), 1024, hp // 14, wp // 14) for f in features),
                'DINOv2 patch grids differ from the padded input')
        levels = tuple(_align(proj(f), input_size, padded, s)
                       for f, proj, s in zip(features, self.projections, self.strides))
        for level, c, s in zip(levels, (144, 288, 576, 1152), self.strides):
            require(level.shape == (len(x), c, (h + s - 1) // s, (w + s - 1) // s),
                    f'Unexpected DINOv2 feature shape at stride {s}: {tuple(level.shape)}')
        x1, x2, x3, x4 = feature_levels(levels, feature_hook, role, self.training)
        x1, x2, x3, x4 = self.rfb1(x1), self.rfb2(x2), self.rfb3(x3), self.rfb4(x4)
        x = self.up1(x4, x3)
        out1 = F.interpolate(self.side1(x), size=input_size, mode='bilinear', align_corners=False)
        x = self.up2(x, x2)
        out2 = F.interpolate(self.side2(x), size=input_size, mode='bilinear', align_corners=False)
        x = self.up3(x, x1)
        out = F.interpolate(self.head(x), size=input_size, mode='bilinear', align_corners=False)
        return out, out1, out2
