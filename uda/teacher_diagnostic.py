"""Read-only Target Val diagnosis. First native coverage, fixed eval BN, no selection writes."""
from collections import defaultdict
from itertools import groupby
from pathlib import Path

import numpy as np
import torch

from datasets.rs_dataset import read_raster
from uda import checkpoint as ck, diagnostics, evaluation, protocol as pr, runtime
from uda.ablation_protocol import ROOT, pair_rates
from uda.config import FORMAL_ITERS, load_config, require
from uda.reliability import cells, reliability
from uda.structure import OFFSETS, finite, neighbor, raw_affinity
from uda.variants import build_student, options
from utils.logging_utils import format_log_value, write_json
from utils.metrics import MulticlassConfusion


def ratio(a, b):
    return float(a/b) if b else None


def boundary(gt):
    band = np.zeros_like(gt, dtype=bool)
    for view, out in ((gt, band), (gt.T, band.T)):
        a, b = view[1:], view[:-1]
        diff = (a != b) & (a != 255) & (b != 255)
        out[1:] |= diff
        out[:-1] |= diff
    return band


class Coverage:
    def __init__(self):
        self.matrix = np.zeros((5, 5), dtype=np.int64)
        self.band = np.zeros_like(self.matrix)

    def add(self, ids, mask, band):
        self.matrix += np.bincount(ids[mask], minlength=25).reshape(5, 5)
        self.band += np.bincount(ids[mask & band], minlength=25).reshape(5, 5)

    def row(self, name, full, cfg):
        m = MulticlassConfusion.from_counts(self.matrix.tolist())
        b = MulticlassConfusion.from_counts(self.band.tolist())
        n = int(self.matrix.sum())
        return dict(selection=name, pixels=n, coverage=ratio(n, full.matrix.sum()),
                    errors=int(n-self.matrix.trace()), error_rate=ratio(n-self.matrix.trace(), n),
                    pair_rates=pair_rates(self.matrix.tolist(), cfg['group']), mIoU=m['mIoU'],
                    IoU=[v['iou'] for v in m['per_class']], boundary_mIoU=b['mIoU'],
                    boundary_retention=ratio(self.band.sum(), full.band.sum()), proxy=cfg['classes'][4],
                    proxy_retention=ratio(self.matrix[4].sum(), full.matrix[4].sum()),
                    proxy_IoU=m['per_class'][4]['iou'], confusion=self.matrix.tolist())


def affinity_counts(gt, first, raw, shared, stats):
    # Pure valid GT cells only. Compare identical directed edges, also at contact cells.
    target = torch.as_tensor(gt.copy(), device=raw.weights.device).long()[None]
    valid = target.ne(255)
    onehot = torch.nn.functional.one_hot(target.masked_fill(~valid, 0), 5).permute(0, 3, 1, 2)
    share, label = cells(onehot, valid, raw.cells.shape[-2:]).max(1, keepdim=True)
    pure = share.eq(1) & raw.cells
    fresh = torch.as_tensor(first.copy(), device=target.device)[None, None, ::4, ::4]
    edges = torch.cat([pure & neighbor(pure, *d) for d in OFFSETS], 1) & raw.valid
    same = torch.cat([label.eq(neighbor(label, *d)) for d in OFFSETS], 1)
    contact = (edges & ~same).any(1, keepdim=True)
    if shared is not None:
        require(torch.equal(shared.valid, raw.valid), 'Unequal edge support')
    for scope, selected in [('all', edges & fresh), ('contact', edges & fresh & contact)]:
        for kind, mask in [('same', selected & same), ('different', selected & ~same)]:
            for source, graph in [('a0', raw), ('a', shared)]:
                if graph is None:
                    continue
                values = graph.weights[mask]
                row = stats[scope+'_'+kind+'_'+source]
                row[0] += values.double().sum().item()
                row[1] += values.numel()


def infer(model, image, cfg):
    weak = image.unsqueeze(0).cuda()
    valid = torch.ones_like(weak[:, 0], dtype=torch.bool)
    flags = cfg.get('modules', {})
    with runtime.autocast(cfg['precision']):
        if flags:
            pred = model(weak, role='teacher', valid=valid, details=True, evidence=flags['M2'])
            heads, f1 = pred.heads, pred.levels[0]
        else:
            levels = []
            def observe(features, context):
                levels.append(features[0])
            heads = model(weak, role='teacher', feature_hook=observe)
            f1 = levels[0]
    p = finite(heads[0].float(), 'diagnostic logits').softmax(1)
    conf, y = p.max(1)
    scores = {'confidence': conf}
    opts = cfg['uda'].get('options') or options('M2')
    shared = pred.affinity_s1 if flags.get('M1') else None
    raw = pred.affinity_s1 if cfg['ablation'] == 'M2' else raw_affinity(f1, valid, opts['relation'])
    if flags.get('M2'):
        maps = reliability(p, y, pred.evidence, pred.affinity_s1, valid, opts)
        scores.update(E=maps['E'], ED=maps['E']*maps['D'], R=maps['R'], r=maps['r'])
        if shared is not None:
            scores['R_raw'] = reliability(p, y, pred.evidence, raw, valid, opts)['R']
    return y[0].byte().cpu().numpy(), {k: v[0].cpu().numpy() for k, v in scores.items()}, raw, shared


def tile_stats(ds, stems, model, cfg, counts, affinity, weighted):
    shape = ds.patch_metadata[stems[0]]['tile_shape']
    gt = np.empty(shape, dtype=np.uint8)
    y = np.empty_like(gt)
    seen = np.zeros(shape, dtype=bool)
    scores = {}
    for stem in stems:
        rec = ds.patch_metadata[stem]
        x1, y1, x2, y2 = rec['window']
        win = np.s_[y1:y2, x1:x2]
        image = read_raster(ds.images[stem], 'RGB', rec['patch_shape'])
        sample = ds.transform(image, None, ds.images[stem])
        prediction, values, raw, shared = infer(model, sample['image'], cfg)
        # GT first enters the computation here, after all scores for this window are final.
        label = ds.mapped_label(stem, image.shape[:2])
        fresh = ~seen[win]
        require(np.array_equal(gt[win][~fresh], label[~fresh]), f'{stem}: inconsistent GT overlap')
        affinity_counts(label, fresh, raw, shared, affinity)
        gt[win] = label
        y[win][fresh] = prediction[fresh]
        for k, v in values.items():
            if k not in scores:
                scores[k] = np.empty(shape, dtype=np.float32)
            scores[k][win][fresh] = v[fresh]
        seen[win] = True
    require(seen.all(), 'Incomplete original tile coverage')
    valid = gt != 255
    band = boundary(gt)
    ids = (gt*5 + y).astype(np.uint8)
    counts['all'].add(ids, valid, band)
    counts['conf>=0.968'].add(ids, valid & (scores['confidence'] >= cfg['uda']['pseudo_threshold']), band)
    if 'r' in scores:
        weight = scores.pop('r')
        weighted[0] += weight[valid & (y != gt)].sum(dtype=np.float64)
        weighted[1] += weight[valid].sum(dtype=np.float64)
    index = np.flatnonzero(valid)
    for k, v in scores.items():
        order = index[np.argsort(-v.ravel()[index], kind='stable')]
        for pct in (80, 95):
            retained = np.zeros(shape, dtype=bool)
            retained.ravel()[order[:len(order)*pct//100]] = True
            counts[f'{k}@{pct}'].add(ids, retained, band)
        del order


@torch.inference_mode()
def analyze(job, proxy):
    root, expected = Path(job['run_dir']), job['settings']
    rows, state, cfg, identity, _ = diagnostics.history(root)
    task = load_config(job['config'])
    require(state['status'] == 'completed' and state['progress']['iter'] == FORMAL_ITERS
            and cfg['run_purpose'] == 'train' and cfg['mode'] == 'uda'
            and all(cfg[k] == expected[k] for k in ('config', 'experiment_id', 'model', 'recipe_sha256', 'seed')),
            'Expected matching completed 15K UDA')
    diagnostics.aggregate(rows, cfg, identity)
    chosen = diagnostics.selection(rows, state['best'], identity['selection_identity'])
    if proxy:
        path = pr.best_path(root, state['best'])
        require(ck.file_digest(path) == state['best_sha256'] == chosen['best_sha256'], 'Wrong student digest')
        best = ck.load_file(path, 'best', 'uda')
        pr.check_best(best, cfg, task)
        require(best['best'] == state['best'] and best['source_identity'] == identity['source']
                and best['adaptation_identity'] == identity['adaptation'], 'Student identity mismatch')
        model = evaluation.student_from_best(best, 'cuda')
        role, step = 'best_student_proxy', best['best']['iter']
        del best
    else:
        path = pr.child(root, 'latest.pth')
        latest = ck.load_file(path, 'latest', 'uda')
        ck.validate_latest(latest, cfg, identity, resume=False)
        require(latest['progress'] == state['progress'] and latest['run_id'] == state['run_id']
                and latest['mix_totals'] == rows[-2]['mix_totals'], 'Uncommitted EMA')
        model = build_student(cfg['model'], cfg['source'], 5)
        ck.check_parameters(model.state_dict(), latest['teacher_state_dict'])
        model.load_state_dict(latest['teacher_state_dict'], strict=True)
        model = model.cuda().requires_grad_(False).eval()
        role, step = 'latest_ema', latest['progress']['teacher_updates']
        del latest
    ds_cfg, ds = evaluation.selected_data(task, cfg, 'target_val')
    counts, affinities, weighted = defaultdict(Coverage), defaultdict(lambda: [0., 0]), [0., 0.]
    def tile(stem):
        return ds.patch_metadata[stem]['tile_id']
    for name, group in groupby(sorted(ds.stems, key=lambda s: (tile(s), s)), key=tile):
        print('Target Val', role, name, flush=True)
        tile_stats(ds, list(group), model, cfg, counts, affinities, weighted)
    require(evaluation.selection_identity(task, cfg, ds_cfg, ds) == identity['selection_identity'],
            'Target Val inventory differs from training')
    full = counts['all']
    records = [v.row(k, full, cfg) for k, v in counts.items()]
    result = dict(experiment_id=cfg['experiment_id'], recipe_sha256=cfg['recipe_sha256'],
                  selection_sha256=identity['selection_identity']['sha256'], classes=cfg['classes'],
                  role=role, step=step, checkpoint=str(path), sha256=ck.file_digest(path),
                  BN='fixed_eval', batch_size=1, precision=cfg['precision'], split='target_val',
                  structure_source=cfg.get('structure_source'), rule='first stem coverage, per-tile stable raster ranking',
                  affinity={k: dict(mean=ratio(*v), count=v[1]) for k, v in affinities.items()},
                  weighted_error=ratio(*weighted), uniform_error=records[0]['error_rate'], weight_sum=weighted[1])
    out = pr.safe_output(pr.fresh_dir(ROOT/'teacher', cfg['experiment_id']+'_'+role), root, cfg['datasets_root'])
    out.mkdir(parents=True, exist_ok=False)
    pr.table(out/'coverage.csv', records)
    write_json(out/'summary.json', result)
    print(out, format_log_value(records[1]), format_log_value(result))
