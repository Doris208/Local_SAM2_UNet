"""Only imported by the A4 M1 V2 CUDA process. Reuse the original prompt parameters."""
import torch
from torch import nn
import torch.nn.functional as F

from uda.config import require
from uda.structure import (OFFSETS, StructuralSAM2UNet, affinity, descriptor, finite,
                           footprint, neighbor, unit)


def scale_reference(f1, valid, origin, scale, eps):
    """Return (difference, features, complete cells) and optional pure-source cells."""
    size = f1.shape[-2:]
    masks = (valid,) if origin is None else (valid & origin, valid & ~origin)
    fine = [footprint(m, size) for m in masks]
    covered = fine[0] if origin is None else fine[0] | fine[1]
    f = f1.float() * covered
    pure = fine
    if scale > 1:
        area = F.avg_pool2d(covered.float(), scale)
        f = F.avg_pool2d(f, scale) / area.clamp_min(eps)
        pure = [F.avg_pool2d(m.float(), scale).eq(1) for m in fine]
    cells = pure[0] if origin is None else pure[0] | pure[1]

    def local_sum(x):
        return F.avg_pool2d(x, 3, 1, 1, divisor_override=1)

    diff = sum((f - local_sum(f*m) / local_sum(m.float()).clamp_min(1))*m for m in pure)
    return (diff, f*cells, cells), pure[0] if origin is not None else None


def local_projection(local, p, cells, src):
    if src is None:
        return local(p)
    tgt = cells & ~src
    return local(p*src)*src + local(p*tgt)*tgt


def filter_edges(graph, src, audit):
    if src is None:
        return
    same = torch.cat([neighbor(src, *offset) == src for offset in OFFSETS], 1)
    original = graph.valid
    graph.valid = original & same
    graph.weights = graph.weights.masked_fill(~graph.valid, 0.)
    if audit is not None:
        cross = original & ~same
        retained = int(((graph.valid | graph.weights.ne(0)) & cross).sum())
        require(not retained, 'Cross-source M1 edge survived')
        audit.append(dict(pure_fraction=float(graph.cells.float().mean()),
                          rejected_cross_edges=int(cross.sum()), retained_cross_edges=retained,
                          no_neighbor_fraction=float((~graph.valid.any(1)).float().mean())))


def adapt(prompt, x, h, f1, valid, origin, scale, zero=False, monitor=None, audit=None):
    """Same FP32 distance fusion, channel gate and residual as DynamicPrompt."""
    eps = prompt.relation['eps']
    with torch.autocast('cuda', enabled=False):
        ref, src = scale_reference(f1, valid, origin, scale, eps)
        b, u, good, cells = descriptor(ref, 1, eps)
        p = torch.cat((prompt.shallow(b), prompt.current(x.permute(0, 3, 1, 2).float()*cells)), 1)*cells
        z, reliable = unit(finite(local_projection(prompt.local, p, cells, src), 'V2 local'), eps)
        graph = affinity(u, good, cells, prompt.relation, (p, z, reliable, prompt.edge))
        filter_edges(graph, src, audit)
        mass = graph.weights.sum(1, keepdim=True)
        hidden = h.float().permute(0, 3, 1, 2)
        delta = sum((neighbor(hidden, *offset)-hidden)*graph.weights[:, k:k+1]
                    for k, offset in enumerate(OFFSETS)) / mass.clamp_min(eps)
        delta = delta.permute(0, 2, 3, 1)
        rho = (mass/prompt.relation['mass_scale']).clamp_max(1).permute(0, 2, 3, 1)
        gate = prompt.channel(torch.cat((h.float(), p.permute(0, 2, 3, 1), delta.abs()), -1)).sigmoid()
        strength = prompt.strength.sigmoid()
        correction = strength*rho*gate*prompt.value(delta)
        if monitor is not None:
            active = mass[:, 0].gt(0)
            kernel = graph.weights / mass.clamp_min(eps)
            monitor.append(torch.stack(((correction.norm(dim=-1)*active).sum(),
                                        (hidden.norm(dim=1)*active).sum(),
                                        (gate.mean(-1)*active).sum(), active.sum(),
                                        graph.valid.sum(), cells.sum()*8,
                                        kernel.square().sum(), strength)))
    return (h if zero else h + correction.to(h.dtype)), graph


class A4M1V2(StructuralSAM2UNet):
    def __init__(self, checkpoint_path, num_classes, spec):
        # The parent constructs all three prompts in the original isolated RNG stream.
        super().__init__(checkpoint_path, num_classes, spec)
        self.active_blocks = tuple(spec['active_blocks'])
        self.dynamic = nn.ModuleList(self.dynamic[self.transitions.index(i)] for i in self.active_blocks)

    def forward(self, x, *, mix_source=None, mix_audit=None, valid=None, role='student',
                probe=None, **kwargs):
        require(not kwargs.get('evidence'), 'V2 has no evidence head')
        if mix_source is not None:
            require(self.training and role == 'student' and valid is not None
                    and mix_source.dtype == torch.bool and mix_source.shape == valid.shape
                    and mix_source.device == valid.device == x.device, 'Expected aligned strong Student origin')
        # The inherited decoder passes this per-call context straight to encode.
        return super().forward(x, valid=valid, role=role, probe=(mix_source, mix_audit, probe), **kwargs)

    def encode(self, image, valid, zero, monitor, probe):
        origin, audit, debug = probe
        enc = self.encoder
        x = enc.patch_embed(image)
        x = x + enc._get_pos_embed(x.shape[1:3])
        levels, graph = [], None
        for block, wrapper in enumerate(enc.blocks):
            if block in self.active_blocks:
                s = self.transitions.index(block)
                layer = self.dynamic[self.active_blocks.index(block)]
                down, act, up, post = wrapper.prompt_learn
                h = act(down(x))
                adapted, edges = adapt(layer, x, h, levels[0], valid, origin, 2**s, zero, monitor, audit)
                if audit is not None:
                    audit[-1]['block'] = block
                if s == 0:
                    graph = edges
                if debug is not None:
                    debug.setdefault('mapping', []).append((block, x.shape[-1], 2**s, tuple(x.shape[1:3])))
                x = wrapper.block(x + post(up(adapted)))
            else:
                if block in self.transitions and monitor is not None:
                    monitor.append(x.new_zeros(8, dtype=torch.float32))
                x = wrapper(x)
            if block in enc.stage_ends:
                levels.append(x.permute(0, 3, 1, 2))
        return tuple(levels), graph


def mixed_backward(original, student, prepared, cfg, scaler, src_loss, heads, trace):
    """Inject the already filtered mask for exactly the original mixed forward."""
    audit = [] if cfg['run_purpose'] == 'smoke' else None
    require(isinstance(student, A4M1V2) and student.active_blocks == tuple(cfg['model']['active_blocks'])
            and prepared.weights is None, 'Expected A4 V2 Student and original M1 batch weights')
    if audit is not None:
        snapshot = [x.clone() for x in (prepared.classes, prepared.valid, prepared.labels)]

    def inject(module, args, kwargs):
        require(args[0] is prepared.image and kwargs['valid'] is prepared.valid,
                'Strong Student input changed after ClassMix filtering')
        return args, dict(kwargs, mix_source=prepared.classes, mix_audit=audit)

    handle = student.register_forward_pre_hook(inject, with_kwargs=True)
    try:
        stats = original(student, prepared, cfg, scaler, src_loss, heads, trace)
    finally:
        handle.remove()
    if audit is not None:
        require([r['block'] for r in audit] == list(student.active_blocks)
                and len(trace['mixed_indices']) == len(prepared.image)
                and all(torch.equal(a, b) for a, b in zip(snapshot, (prepared.classes, prepared.valid, prepared.labels)))
                and stats['mix_valid_pixels'] == int(prepared.valid.sum())
                and trace['batch_q'] == prepared.batch_q, 'Mixed supervision changed')
        trace['v2_mix'] = audit
        print('A4 V2 strong Student:', audit, flush=True)
    return stats
