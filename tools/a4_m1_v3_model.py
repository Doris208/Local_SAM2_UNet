"""A4 M1 V3. Tensor operators can be tested without importing SAM2 or Hydra."""
from functools import lru_cache
import math

import torch
from torch import nn
import torch.nn.functional as F

from uda.config import require
from uda.mecm import seed_for


def geometry(image, valid, origin):
    require(image.ndim == 4 and image.shape[1] == 3 and image.is_floating_point()
            and len(image) and all(n > 0 and ((n+3)//4) % 8 == 0 for n in image.shape[-2:]),
            'Invalid Hiera BCHW image or stride-four grid')
    if valid is None:
        valid = torch.ones_like(image[:, 0], dtype=torch.bool)
    for mask in (valid, origin):
        if mask is not None:
            require(mask.dtype == torch.bool and mask.device == image.device
                    and mask.shape == image[:, 0].shape, 'Expected aligned BHW bool mask')
    return (valid,) if origin is None else (valid & origin, valid & ~origin)


def directional(image, groups, options):
    """One pair contributes to both endpoints. Test the entire segment before reduction."""
    image = image.float()
    h, w = image.shape[-2:]
    channels = []
    for radius in options['radii']:
        for dy, dx in options['directions_yx']:
            y, x = dy*radius, dx*radius
            left, right = max(0, -x), max(0, x)
            if h <= y or w <= abs(x):
                channels.append(torch.zeros_like(image[:, 0]))
                continue

            def at(tensor, k):
                return tensor[..., k*dy:h-y+k*dy, left+k*dx:w-right+k*dx]

            legal = None
            for mask in groups:
                inside = at(mask, 0)
                for k in range(1, radius+1):
                    inside = inside & at(mask, k)
                legal = inside if legal is None else legal | inside
            diff = (at(image, 0)-at(image, radius)).abs().mean(1).masked_fill(~legal, 0.)

            def both(t):
                return F.pad(t, (left, right, 0, y)) + F.pad(t, (right, left, y, 0))

            channels.append(both(diff) / both(legal.float()).clamp_min(1))
    return torch.stack(channels, dim=1)


def pool_prior(edges, groups, stride):
    h, w = edges.shape[-2:]
    pad = (0, -w % stride, 0, -h % stride)
    edges = F.pad(edges.float(), pad)
    pure = tuple(F.avg_pool2d(F.pad(m[:, None].float(), pad), stride).eq(1).permute(0, 2, 3, 1)
                 for m in groups)
    active = pure[0] if len(pure) == 1 else pure[0] | pure[1]
    values = torch.cat((F.avg_pool2d(edges, stride), F.max_pool2d(edges, stride)), 1).permute(0, 2, 3, 1)
    return values.masked_fill(~active, 0.), pure, active


def make_priors(image, valid, origin, options):
    groups = geometry(image, valid, origin)
    with torch.autocast(image.device.type, enabled=False):
        edges = directional(image, groups, options)
        return [pool_prior(edges, groups, s) for s in options['strides']]


def local_mean(z, groups, kernel=3):
    def box(tensor):
        return F.avg_pool2d(tensor.permute(0, 3, 1, 2), kernel, 1, kernel//2,
                            divisor_override=1).permute(0, 2, 3, 1)

    with torch.autocast(z.device.type, enabled=False):
        return sum((box(z.float().masked_fill(~mask, 0.)) / box(mask.float()).clamp_min(1))*mask
                   for mask in groups)


class Region(nn.Module):
    def __init__(self, channels, d, tokens, eps):
        super().__init__()
        self.u = nn.Linear(2*d, d)
        self.query = nn.Parameter(torch.empty(tokens, d))
        nn.init.xavier_uniform_(self.query)
        self.ln_u = nn.LayerNorm(d, eps)
        self.ln_t = nn.LayerNorm(d, eps)
        self.ln_r = nn.LayerNorm(d, eps)
        self.k1 = nn.Linear(d, d, bias=False)
        self.v1 = nn.Linear(d, d, bias=False)
        self.q2 = nn.Linear(d, d, bias=False)
        self.k2 = nn.Linear(d, d, bias=False)
        self.v2_proj = nn.Linear(d, d, bias=False)
        self.wr = nn.Linear(d, channels, bias=False)

    def forward(self, zp, groups, probe):
        # Dense [B,16,HW] attention with separate source pools. No indexed writes.
        u = self.ln_u(self.u(zp.flatten(1, 2)))
        key, value, q = self.k1(u), self.v1(u), self.q2(u)
        scale = math.sqrt(key.shape[-1])
        result = 0.
        for mask in groups:
            valid = mask.flatten(1, 2)
            with torch.autocast(zp.device.type, enabled=False):
                keep = valid.transpose(1, 2)
                logits = (self.query.float() @ key.float().transpose(1, 2))/scale
                logits = logits.masked_fill(~keep, -torch.inf)
                logits = torch.where(keep.any(-1, keepdim=True), logits, 0.)
                a = logits.softmax(-1).masked_fill(~keep, 0.)
                tokens = a @ value.float().masked_fill(~valid, 0.)
            t = self.ln_t(tokens)
            k2, v2 = self.k2(t), self.v2_proj(t)
            with torch.autocast(zp.device.type, enabled=False):
                b = ((q.float() @ k2.float().transpose(1, 2))/scale).softmax(-1)
                r = b @ v2.float()
            result = result + self.wr(self.ln_r(r)).masked_fill(~valid, 0.)
            if probe is not None:
                probe.setdefault('regions', []).append((a, tokens, b, valid))
        return result.reshape(*zp.shape[:3], -1)


class Stage(nn.Module):
    def __init__(self, opts, index):
        super().__init__()
        c, d = opts['channels'][index], opts['hidden_dim']
        eps, n = opts['layer_norm_eps'], opts['tokens'][index]
        self.channels = c
        self.paths = ('keep', 'detail', 'region') if n else ('keep', 'detail')
        self.kernel = opts['local_kernel']
        self.z = nn.Sequential(nn.LayerNorm(c, eps), nn.Linear(c, d))
        self.prior = nn.Sequential(nn.Linear(opts['prior_dim'], d), nn.GELU())
        self.detail = nn.Sequential(nn.Linear(2*d, d), nn.GELU(), nn.Linear(d, d), nn.LayerNorm(d, eps))
        self.value = nn.Linear(d, c, bias=False)
        if n:
            self.region = Region(c, d, n, eps)
        self.gate = nn.Linear(2*d, len(self.paths))
        nn.init.normal_(self.gate.weight, std=opts['gate_init_std'])
        nn.init.zeros_(self.gate.bias)
        self.limit = opts['alpha_max']
        init = opts['alpha_init'][index]
        self.a = nn.Parameter(torch.tensor(math.log(init/(self.limit-init)), dtype=torch.float32))

    def remove_detail(self):
        # Keep the freshly initialized V3 logits in Keep, Region order.
        gate = nn.Linear(self.gate.in_features, 2)
        with torch.no_grad():
            gate.weight.copy_(self.gate.weight[[0, 2]])
            gate.bias.copy_(self.gate.bias[[0, 2]])
        self.gate = gate
        self.paths = ('keep', 'region')
        del self.detail, self.value, self.kernel

    def forward(self, x, prior, *, zero=False, monitor=None, probe=None):
        values, groups, active = prior
        require(x.shape[:3] == values.shape[:3] and x.shape[-1] == self.channels,
                'Hiera and structural grid differ')
        z = self.z(x)
        p = self.prior(values).masked_fill(~active, 0.)
        local = None
        if 'detail' in self.paths:
            mean = local_mean(z, groups, self.kernel)
            detail = self.detail(torch.cat((p, z.float()-mean), -1))
            local = self.value(detail)
            if probe is not None:
                probe.update(mean=mean, detail=detail)
        zp = torch.cat((z, p), -1)
        gate = self.gate(zp).float().softmax(-1)
        alpha = self.limit*self.a.sigmoid()
        if 'region' in self.paths:
            index = self.paths.index('region')
            regional = gate[..., index:index+1]*self.region(zp, groups, probe)
            update = regional if local is None else gate[..., 1:2]*local + regional
        else:
            update = gate[..., 1:2]*local
        y = x if zero else torch.where(active, x + (alpha*update).to(x.dtype), x)
        if probe is not None:
            probe.update(p=p, gate=gate, alpha=alpha, active=active)
        if monitor is not None:
            with torch.no_grad():
                weights = dict(zip(self.paths, (gate*active).sum((0, 1, 2)).unbind()))
                absent = gate.new_zeros(())
                monitor.append(torch.stack(((y.float()-x.float()).norm(dim=-1).sum(),
                                            (x.float().norm(dim=-1)*active[..., 0]).sum(),
                                            weights['keep'], active.sum(), weights.get('detail', absent),
                                            gate.new_tensor(active.numel()), weights.get('region', absent),
                                            alpha.detach())).detach())
        return y


def align(logits, size):
    return F.interpolate(logits, size=size, mode='bilinear', align_corners=False)


@lru_cache(maxsize=1)
def network_type():
    from SAM2UNet import SAM2UNet
    from uda.structure import Prediction

    class A4M1V3(SAM2UNet):
        def __init__(self, checkpoint_path, num_classes, spec):
            super().__init__(checkpoint_path, num_classes)
            self.after_blocks = tuple(spec['after_blocks'])
            self.options = spec['options']
            self.variant_version = spec['variant_version']
            enc = self.encoder
            require(num_classes == 5 and len(enc.blocks) == 48 and self.after_blocks == (1, 7, 43)
                    and tuple(enc.stage_ends) == (*self.after_blocks, 47)
                    and tuple(enc.q_pool_blocks) == (2, 8, 44)
                    and [enc.blocks[i].block.dim_out for i in enc.stage_ends] == [144, 288, 576, 1152],
                    'Expected Hiera Large and three V3 writebacks')
            with torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(seed_for(spec['module_seed'], 0, 'M1'))
                opts = self.options['M1']
                # Finish all V3 draws before replacing gates so shared parameters match across versions.
                self.dynamic = nn.ModuleList(Stage(opts, i) for i in range(3))
                for i, stage in enumerate(self.dynamic):
                    paths = tuple(opts['stage_paths'][i]) if 'stage_paths' in opts else stage.paths
                    if paths == ('keep', 'region'):
                        stage.remove_detail()
                    require(stage.paths == paths and stage.gate.out_features == opts['gate_paths'][i],
                            'Inconsistent M1 gate paths')

        def forward(self, x, *, valid=None, role='student', mix_source=None, feature_hook=None,
                    details=False, evidence=False, zero=False, monitor=False, probe=None):
            require(not evidence and role in ('student', 'teacher'), 'A4 M1 V3 has no M2 evidence')
            if mix_source is not None:
                require(self.training and role == 'student' and valid is not None, 'Expected strong Student')
            size = x.shape[-2:]
            priors = make_priors(x, valid, mix_source, self.options['M1'])
            enc = self.encoder
            x = enc.patch_embed(x)
            x = x + enc._get_pos_embed(x.shape[1:3])
            levels, stats = [], [] if monitor else None
            for i, wrapper in enumerate(enc.blocks):
                x = wrapper(x)
                if i in self.after_blocks:
                    j = self.after_blocks.index(i)
                    x = self.dynamic[j](x, priors[j], zero=zero, monitor=stats,
                                        probe=probe.setdefault(i, {}) if probe is not None else None)
                if i in enc.stage_ends:
                    levels.append(x.permute(0, 3, 1, 2))
            levels = tuple(levels)
            if feature_hook is not None:
                from uda.extensions import feature_levels
                levels = feature_levels(levels, feature_hook, role, self.training)
            x1, x2, x3, x4 = (getattr(self, f'rfb{i}')(level) for i, level in enumerate(levels, 1))
            x = self.up1(x4, x3)
            side1 = align(self.side1(x), size)
            x = self.up2(x, x2)
            side2 = align(self.side2(x), size)
            heads = align(self.head(self.up3(x, x1)), size), side1, side2
            return Prediction(heads, levels=levels, statistics=stats) if details else heads

    return A4M1V3


def mixed_backward(original, student, prepared, cfg, scaler, src_loss, heads, trace):
    require(isinstance(student, network_type()) and prepared.weights is None and student.training
            and cfg['model']['variant_version'] == student.variant_version, 'Wrong V3 mixed Student')
    calls = 0

    def inject(module, args, kwargs):
        nonlocal calls
        require(calls == 0 and args[0] is prepared.image and kwargs['valid'] is prepared.valid
                and 'mix_source' not in kwargs, 'Unexpected strong forward')
        calls += 1
        return args, dict(kwargs, mix_source=prepared.classes)

    handle = student.register_forward_pre_hook(inject, with_kwargs=True)
    try:
        stats = original(student, prepared, cfg, scaler, src_loss, heads, trace)
    finally:
        handle.remove()
    require(calls == 1, 'Missing mixed Student forward')
    return stats
