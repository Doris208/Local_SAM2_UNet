"""Single-pass Hiera transitions. All spatial operators below use BCHW, Hiera uses BHWC."""
from dataclasses import dataclass
import math

import torch
from torch import nn
import torch.nn.functional as F

from SAM2UNet import SAM2UNet
from uda.config import require
from uda.mecm import seed_for


OFFSETS = ((0, 1), (1, -1), (1, 0), (1, 1), (0, -1), (-1, 1), (-1, 0), (-1, -1))


@dataclass
class Affinity:
    weights: torch.Tensor   # B,8,H,W in OFFSETS order, before row normalization
    valid: torch.Tensor     # valid directed edges
    cells: torch.Tensor     # geometrically complete cells

    def detached(self):
        return Affinity(self.weights.detach(), self.valid.detach(), self.cells.detach())


@dataclass
class Prediction:
    heads: tuple
    affinity_s1: Affinity = None
    evidence: torch.Tensor = None
    levels: tuple = None
    statistics: list = None


def finite(x, name):
    if not torch.isfinite(x).all():
        raise FloatingPointError('Non-finite ' + name)
    return x


def pair(x, dy, dx):
    h, w = x.shape[-2:]
    return x[..., max(0, -dy):h-max(0, dy), max(0, -dx):w-max(0, dx)]


def extend(x, dy, dx):
    return F.pad(x, (max(0, -dx), max(0, dx), max(0, -dy), max(0, dy)))


def neighbor(x, dy, dx):
    return extend(pair(x, -dy, -dx), dy, dx)


def footprint(mask, size):
    h, w = size
    # PatchEmbed rounds up at stride four. Implicit right/bottom padding is invalid.
    ph, pw = 4*h-mask.shape[-2], 4*w-mask.shape[-1]
    require(0 <= ph < 4 and 0 <= pw < 4 and mask.dtype == torch.bool, 'Invalid S1 footprint')
    return F.avg_pool2d(F.pad(mask[:, None].float(), (0, pw, 0, ph)), 4).eq(1)


def reference(f1, mask):
    valid = footprint(mask, f1.shape[-2:])
    f = f1.float() * valid
    local = F.avg_pool2d(f, 3, 1, 1, divisor_override=1)
    count = F.avg_pool2d(valid.float(), 3, 1, 1, divisor_override=1)
    return (f - local / count.clamp_min(1)) * valid, f, valid


def unit(x, eps):
    norm = x.float().norm(dim=1, keepdim=True)
    return x.float() / norm.clamp_min(eps), norm >= eps


def descriptor(ref, scale, eps):
    b, f, valid = ref
    if scale > 1:
        area = F.avg_pool2d(valid.float(), scale)
        b, f = (F.avg_pool2d(x, scale) / area.clamp_min(eps) for x in (b, f))
        valid = area.eq(1)
    b, bg = unit(b, eps)
    f, fg = unit(f, eps)
    u, _ = unit(torch.cat((b*bg, f*fg), 1), eps)
    return b * valid, u, (bg | fg) & valid, valid


def affinity(u, good, cells, relation, learned=None):
    # Evaluate each undirected edge once. Slice views avoid eight replicated U tensors.
    weights, masks = [None]*8, [None]*8
    with torch.autocast('cuda', enabled=False):
        for k, (dy, dx) in enumerate(OFFSETS[:4]):
            def endpoints(x):
                return pair(x, dy, dx), pair(x, -dy, -dx)

            def distance(x):
                a, b = endpoints(x)
                return 1 - (a*b).sum(1, keepdim=True).clamp(-1, 1)

            left, right = endpoints(good)
            edge = left & right
            d = distance(u)
            if learned is not None:
                p, z, reliable, linear = learned
                a, b = endpoints(p.float())
                gate = linear((a-b).abs()).sigmoid()
                lz, rz = endpoints(reliable)
                d = torch.where(lz & rz, (1-gate)*d + gate*distance(z), d)
            a = (-d/relation['tau']).exp() * edge
            for j, sign in ((k, 1), (k+4, -1)):
                weights[j] = extend(a, sign*dy, sign*dx)
                masks[j] = extend(edge, sign*dy, sign*dx)
    return Affinity(finite(torch.cat(weights, 1), 'affinity'), torch.cat(masks, 1), cells)


def raw_affinity(f1, valid, relation):
    with torch.autocast('cuda', enabled=False):
        _, u, good, cells = descriptor(reference(f1, valid), 1, relation['eps'])
        return affinity(u, good, cells, relation)


def aggregate(x, graph):
    return sum(neighbor(x, *offset) * graph.weights[:, k:k+1] for k, offset in enumerate(OFFSETS))


class DynamicPrompt(nn.Module):
    def __init__(self, channels, options):
        super().__init__()
        cfg = options['M1']
        width = cfg['width']

        def project(c):
            return nn.Sequential(nn.Conv2d(c, width, 1, bias=False), nn.GroupNorm(cfg['groups'], width), nn.GELU())

        self.shallow = project(144)
        self.current = project(channels)
        self.local = nn.Sequential(nn.Conv2d(32, 32, 3, padding=1, groups=32), nn.Conv2d(32, 32, 1))
        self.edge = nn.Conv2d(32, 1, 1)
        nn.init.zeros_(self.edge.bias)
        self.channel = nn.Linear(96, 32)
        self.value = nn.Linear(32, 32, bias=False)
        nn.init.eye_(self.value.weight)
        self.strength = nn.Parameter(torch.tensor(math.log(cfg['lambda_init']/(1-cfg['lambda_init']))))
        self.relation = options['relation']

    def forward(self, x, h, ref, scale, *, zero, monitor, probe):
        eps = self.relation['eps']
        with torch.autocast('cuda', enabled=False):
            b, u, good, cells = descriptor(ref, scale, eps)
            p = torch.cat((self.shallow(b), self.current(x.permute(0, 3, 1, 2).float()*cells)), 1)*cells
            z, reliable = unit(finite(self.local(p), 'learned descriptor'), eps)
            graph = affinity(u, good, cells, self.relation, (p, z, reliable, self.edge))
            if probe is not None:
                probe['aggregate_input'] = graph
            mass = graph.weights.sum(1, keepdim=True)
            hidden = h.float().permute(0, 3, 1, 2)
            delta = sum((neighbor(hidden, *offset)-hidden)*graph.weights[:, k:k+1]
                        for k, offset in enumerate(OFFSETS)) / mass.clamp_min(eps)
            delta = delta.permute(0, 2, 3, 1)
            rho = (mass/self.relation['mass_scale']).clamp_max(1).permute(0, 2, 3, 1)
            gate = self.channel(torch.cat((h.float(), p.permute(0, 2, 3, 1), delta.abs()), -1)).sigmoid()
            strength = self.strength.sigmoid()
            correction = strength*rho*gate*self.value(delta)
            if monitor is not None:
                active = mass.gt(0)
                kernel = graph.weights / mass.clamp_min(eps)
                monitor.append(torch.stack(((correction.square().sum(-1).sqrt()*active[:, 0]).sum(),
                                            (hidden.norm(dim=1)*active[:, 0]).sum(),
                                            (gate.mean(-1)*active[:, 0]).sum(), active.sum(),
                                            graph.valid.sum(), cells.sum()*8,
                                            kernel.square().sum(), strength)))
        return (h if zero else h + correction.to(h.dtype)), graph


class StructuralSAM2UNet(SAM2UNet):
    def __init__(self, checkpoint_path, num_classes, spec):
        super().__init__(checkpoint_path, num_classes)
        enc = self.encoder
        self.transitions = tuple(enc.q_pool_blocks)
        require(num_classes == 5 and tuple(enc.stage_ends) == (1, 7, 43, 47)
                and tuple(i+1 for i in enc.stage_ends[:-1]) == self.transitions == (2, 8, 44)
                and all(enc.blocks[i].block.attn.qkv.in_features == c
                        and enc.blocks[i].block.dim_out == 2*c and enc.blocks[i].block.pool is not None
                        for i, c in zip(self.transitions, (144, 288, 576))), 'Expected Hiera Large transitions')
        self.options = spec['options']
        # Only new CPU layers consume this generator. The pretrained model has already been constructed.
        for name in ('M1', 'M2'):
            if name not in self.options:
                continue
            with torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(seed_for(spec['module_seed'], 0, name))
                if name == 'M1':
                    self.dynamic = nn.ModuleList(DynamicPrompt(c, self.options) for c in (144, 288, 576))
                else:
                    self.evidence_head = nn.Conv2d(self.head.in_channels, num_classes, 1)
        params = list(self.named_parameters(remove_duplicate=False))
        require(len(params) == len({p.untyped_storage().data_ptr() for _, p in params}),
                'Duplicate parameter registration or storage')

    def encode(self, image, valid, zero, monitor, probe):
        enc = self.encoder
        x = enc.patch_embed(image)
        x = x + enc._get_pos_embed(x.shape[1:3])
        levels, graph = [], None
        for i, wrapper in enumerate(enc.blocks):
            if i in self.transitions:
                s = self.transitions.index(i)
                if not s:
                    ref = reference(levels[0], valid)
                down, act, up, post = wrapper.prompt_learn
                h = act(down(x))
                adapted, edges = self.dynamic[s](x, h, ref, 2**s, zero=zero, monitor=monitor,
                                                  probe=probe if not s else None)
                if not s:
                    graph = edges
                before = x + post(up(adapted))
                if probe is not None and 'inputs' in probe:
                    probe['inputs'].append((before, x + post(up(h))))
                x = wrapper.block(before)
            else:
                x = wrapper(x)
            if i in enc.stage_ends:
                levels.append(x.permute(0, 3, 1, 2))
        return tuple(levels), graph

    def forward(self, x, *, role='student', feature_hook=None, valid=None, details=False,
                evidence=False, zero=False, probe=None, monitor=False):
        size = x.shape[-2:]
        require(x.ndim == 4 and x.shape[1] == 3 and x.is_floating_point() and min(size) > 0
                and all(not ((n+3)//4) % 8 for n in size), 'Invalid Hiera input')
        if valid is None:
            valid = x.new_ones((len(x), *size), dtype=torch.bool)
        require(valid.shape == (len(x), *size) and valid.dtype == torch.bool, 'Bad geometry')
        stats = [] if monitor else None
        if hasattr(self, 'dynamic'):
            levels, graph = self.encode(x, valid, zero, stats, probe)
        else:
            levels, graph = tuple(self.encoder(x)), None
            if role == 'teacher' and details:
                graph = raw_affinity(levels[0], valid, self.options['relation'])
        if feature_hook is not None:
            from uda.extensions import feature_levels
            levels = feature_levels(levels, feature_hook, role, self.training)

        def align(logits):
            return F.interpolate(logits, size=size, mode='bilinear', align_corners=False)

        x1, x2, x3, x4 = (getattr(self, f'rfb{i}')(level) for i, level in enumerate(levels, 1))
        x = self.up1(x4, x3)
        side1 = align(self.side1(x))
        x = self.up2(x, x2)
        side2 = align(self.side2(x))
        decoder = self.up3(x, x1)
        heads = align(self.head(decoder)), side1, side2
        if not details:
            return heads
        e = None
        if evidence:
            z = align(self.evidence_head(decoder.detach()))
            with torch.autocast('cuda', enabled=False):
                e = F.softplus(finite(z.float(), 'evidence logits'))
        return Prediction(heads, graph.detached() if graph is not None and role == 'teacher' else graph,
                          e, levels, stats)


def source_footprint(meta, image):
    """Reapply the recorded crop, flips and rotation to geometry only, never to GT."""
    aug = meta.get('augmentation')
    if aug is None or not aug['pad_bottom_right'].any():
        return None
    masks = []
    for i, (h, w) in enumerate(aug['scaled_shape'].tolist()):
        x, y, r, b = meta['crop_bbox'][i].tolist()
        keep = (torch.arange(y, b)[:, None] < h) & (torch.arange(x, r)[None] < w)
        for axis, name in enumerate(('vertical_flip', 'horizontal_flip')):
            if meta[name][i]:
                keep = keep.flip(axis)
        masks.append(torch.rot90(keep, int(aug['rotation_degrees'][i])//90))
    return torch.stack(masks).to(image.device)
