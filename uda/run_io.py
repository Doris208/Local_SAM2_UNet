"""Training artifacts. The event stream is authoritative, the validation CSV is a projection."""

import csv
from datetime import datetime, timedelta
import re

from uda import checkpoint as ck, mecm
from uda.config import SELECTION, require
from uda.train_config import UDA_VERSION, INCOMPATIBLE
from uda.protocol import SCORES, SOURCE_FIELDS, metrics, read
from utils.logging_utils import atomic_file, csv_row, format_log_value, remember_validation


GROUP_SCORES = ('Goji_IoU', 'Veg_mIoU', 'NonVeg_mIoU')
CLASS_SCORES = ('IoU', 'F1', 'Precision', 'Recall')
MIX_PANELS = ('source', 'source_gt', 'target_weak', 'teacher_pseudo', 'C_1_source', 'mix',
              'strong_mix_input', 'full_Ym', 'student_prediction')
MIX_COLUMNS = ('batch_q_mean', 'positive_target_updates', 'effective_target_pixels',
               'effective_target_fraction', 'loss_mix_target')


def new_logs():
    prefix = datetime.now().strftime('%Y%m%d_%H%M%S')
    return dict(layout='flat', log=prefix+'.log', events=prefix+'.log.json')


def logs(state):
    if 'layout' not in state:
        return 'logs/train.log', 'logs/events.jsonl'
    require(state['layout'] == 'flat' and re.fullmatch(r'\d{8}_\d{6}\.log', state['log'])
            and state['events'] == state['log']+'.json', 'Invalid training log metadata')
    return state['log'], state['events']


def snapshot(cfg, identity, **details):
    # Keep recipe values, source inventory and target inventory once each.
    source = {k: v for k, v in identity['source'].items() if k not in SOURCE_FIELDS}
    if 'source' in details:
        # Both views of the label/loader policy come from the same source dataset config.
        source['input'] = dict(source['input'])
        for obj, key in ((source, 'protocol'), (source['input'], 'policy')):
            values = obj.pop(key)
            require(all(details['source'][k] == v for k, v in values.items()), 'Source snapshot differs')
            obj[key+'_keys'] = list(values)
    stream = {k: v for k, v in identity['stream'].items() if k not in ('source', 'target')}
    compact = dict(identity, source=source, stream=stream)
    if 'adaptation' in identity:
        compact['adaptation'] = {k: v for k, v in identity['adaptation'].items() if k != 'recipe'}
    return dict(effective_config=cfg, resume_identity=compact, **details)


def configuration(root, state, *names, reader=read):
    if 'layout' not in state:
        return {name: reader(root/'configs'/(name+'.json')) for name in names}
    data = reader(root/'config.json')
    cfg, identity = data['effective_config'], data['resume_identity']
    identity['source'].update({k: cfg[k] for k in SOURCE_FIELDS})
    if 'source' in data:
        for obj, key in ((identity['source'], 'protocol'), (identity['source']['input'], 'policy')):
            obj[key] = {k: data['source'][k] for k in obj.pop(key+'_keys')}
    identity['stream']['source'] = identity['source']['input']
    data['source_identity'] = identity['source']
    if 'selection_identity' in identity:
        data['selection_identity'] = identity['selection_identity']
    if cfg['mode'] == 'uda':
        require(cfg.get('uda', {}).get('version') == UDA_VERSION, INCOMPATIBLE)
        adaptation = data['adaptation_identity'] = identity['adaptation']
        adaptation['recipe'] = cfg['uda']
        identity['stream']['target'] = adaptation['target']
    return {name: data[name] for name in names}


def committed_vals(rows, *, mode=None, legacy=False):
    kind = 'source_val' if legacy else 'target_val'
    pending, saved = {}, {}
    for row in rows:
        if row['event'] not in (kind, 'checkpoint'):
            continue
        step = row['iter']
        key = row['run_id'], step
        if row['event'] == kind:
            require(key not in pending and step not in saved, 'Duplicate validation')
            pending[key] = row
        elif row['event'] == 'checkpoint' and key in pending:
            val = pending.pop(key)
            require(row['latest'] == dict(iter=step, path='latest.pth') and row['best'] == val['best'],
                    'Inconsistent validation commit')
            if (mode or val.get('mode')) == 'uda':
                require(val.get('uda_version') == row.get('uda_version') == UDA_VERSION
                        and row.get('checkpoint_version') == ck.VERSIONS['uda'], INCOMPATIBLE)
                require(all(type(e.get(k)) is int and e[k] == step for e in (val, row)
                            for k in ('teacher_updates', 'mix_updates'))
                        and row['mixed_target_pixels'] == val['mixed_target_pixels'] == row['mix_totals']['mix_tgt_pixels']
                        and row['mix_totals']['updates'] == step > 0,
                        'Invalid Mix contribution at validation commit')
                totals = mecm.summarize(row['mix_totals'], row.get('ablation', 'baseline'))
                val = dict(val, mix_cumulative={k: totals[k] for k in MIX_COLUMNS})
            if not legacy:
                require(ck.valid_digest(row['best_sha256']) and val['eval_split'] == kind
                        and row['selection_sha256'] == val['selection_sha256'] == val['best']['selection_sha256'],
                        'Invalid Target Val checkpoint evidence')
                val = dict(val, best_sha256=row['best_sha256'])
            saved[step] = val
    return [saved[i] for i in sorted(saved)]


def pct(x):
    return '' if x is None else format_log_value(100.0*x)


def class_rows(m, cfg):
    classes, rows = cfg['classes'], m['per_class']
    require(len(classes) == len(rows) == 5 and len(set(classes)) == 5
            and all(type(r.get('class_id')) is int and r['class_id'] == i for i, r in enumerate(rows)),
            'Invalid validation class order')
    return zip(classes, rows)


def grouped_scores(m, cfg):
    if cfg['group'] != 'ngmseg':
        return {}
    grouped = metrics(m['confusion_matrix'], cfg['classes'], cfg['group'], allow_empty=True)
    return {k: grouped[k] for k in GROUP_SCORES}


def compact_row(event, cfg):
    m, best = event['metrics'], event['best']
    if cfg['selection'] == SELECTION:
        require(event['event'] == 'target_val', 'Expected Target Val history')
        row = dict(iter=event['iter'], mIoU_pct=pct(m['mIoU']), best_mIoU_pct=pct(best['score']),
                   best_iter=best['iter'], is_best=int(event['improved']))
        row.update({f'IoU_{name}_pct': pct(r['iou']) for name, r in class_rows(m, cfg)})
        row.update({k+'_pct': pct(m[k]) for k in SCORES[1:]})
        row.update(eval_split=event['eval_split'], domain=event['domain'], view=event['view'], mode=cfg['mode'],
                   direction=cfg['name_dataset'], seed=cfg['seed'], run_id=event['run_id'], tiles=event['val_tiles'],
                   patches=event['val_samples'], valid_pixels=m['valid_pixels'])
        row.update({k+'_pct': pct(v) for k, v in grouped_scores(m, cfg).items()})
        if 'experiment_id' in cfg:
            row.update(experiment_id=cfg['experiment_id'], max_iters=cfg['runner']['max_iters'])
        if cfg['mode'] == 'uda':
            row.update({'cumulative_'+k: v for k, v in event['mix_cumulative'].items()})
        return row
    # Historical source-only selection logs retain their original projection.
    row = dict(iter=event['iter'])
    row.update({k+'_pct': pct(m[k]) for k in SCORES})
    row.update({f'IoU_{name}_pct': pct(r['iou']) for name, r in class_rows(m, cfg)})
    row.update({k+'_pct': pct(v) for k, v in grouped_scores(m, cfg).items()})
    row.update(is_best=int(event['improved']), best_iter=best['iter'], best_mIoU_pct=pct(best['score']))
    return row


def text_table(headers, rows, *, labels=False):
    lines = [list(headers), *rows]
    widths = [max(map(len, col)) for col in zip(*lines)]
    return '\n'.join('  '.join(cell.ljust(w) if labels and i == 0 else cell.rjust(w)
                               for i, (cell, w) in enumerate(zip(line, widths))) for line in lines)


def history_table(records, cfg):
    rows = [compact_row(r, cfg) for r in records]
    if cfg['selection'] == SELECTION:
        rows = [{k: v for k, v in row.items() if k.endswith('_pct') or k in ('iter', 'best_iter', 'is_best')}
                for row in rows]
    headers = [k.removesuffix('_pct').removeprefix('IoU_') for k in rows[0]]
    values = [[str(v) if v != '' else 'N/A' for v in r.values()] for r in rows]
    label = 'Target Val' if cfg['selection'] == SELECTION else 'Legacy Source Val'
    return label+' history (%, class columns show IoU)\n'+text_table(headers, values)


def tree_errors(metrics, classes):
    if 'tree' not in classes:
        return {}
    row = metrics['confusion_matrix'][classes.index('tree')]
    total = sum(row)
    return {name: row[classes.index(name)] / total if total else None
            for name in ('low_vegetation', 'impervious_surface', 'building') if name in classes}


def validation_block(event, cfg):
    """Render committed student metrics without inferring current file availability."""
    m, best = event['metrics'], event['best']

    def display(value):
        return pct(value) or 'N/A'

    target = cfg['selection'] == SELECTION
    spec = cfg['target' if target else 'source']
    label = 'Target Val' if target else 'Legacy Source Val'
    domain = spec['domain'].capitalize() if cfg['group'] == 'isprs' else spec['domain']
    rows = [[name, *(display(r[k.lower()]) for k in CLASS_SCORES), str(r['support_pixels'])]
            for name, r in class_rows(m, cfg)]
    lines = [f"Iter(val) [{event['iter']}/{cfg['runner']['max_iters']}] | {label} | {domain} "
             f"{spec['view'].upper()} | Student | {cfg['task_id']} {cfg['mode']}",
             'per class results (%)', text_table(('Class', *CLASS_SCORES, 'Support'), rows, labels=True),
             '', 'Summary (%)', text_table(SCORES, [[display(m[k]) for k in SCORES]])]
    lines.append('Confusion (GT rows, prediction columns) ' + str(m['confusion_matrix']))
    errors = tree_errors(m, cfg['classes'])
    if errors:
        lines.append('Tree errors (%)  ' + '  '.join(f'{k} {display(v)}' for k, v in errors.items()))
    grouped = grouped_scores(m, cfg)
    if grouped:
        lines.append('  '.join(f'{k} {display(v)}' for k, v in grouped.items()))
    details = [('val_patch_loss', 'Val patch loss {}'), ('val_tiles', '{} tiles'),
               ('val_samples', '{} patches'), ('val_time_s', '{} s')]
    info = [fmt.format(format_log_value(event[k], k)) for k, fmt in details if event.get(k) is not None]
    if info:
        lines.append('  |  '.join(info))
    status = 'New best' if event['improved'] else 'Best retained'
    lines.append(f"Best mIoU {display(best['score'])}% @ {best['iter']}  |  {status}  |  "
                 f"{best['path']} from {best['run_id']}")
    return '\n'.join(lines)


def val_row(event, cfg):
    classes = cfg['classes']
    m, best = event['metrics'], event['best']
    row = dict(iter=event['iter'])
    row.update({k+'_pct': pct(m[k]) for k in SCORES})
    row.update(is_best=int(event['improved']), best_iter=best['iter'], best_mIoU_pct=pct(best['score']))
    for name, scores in zip(classes, m['per_class']):
        for label in CLASS_SCORES:
            row[f'{label}_{name}_pct'] = pct(scores[label.lower()])
        row['Support_'+name] = scores['support_pixels']
    if cfg['group'] == 'ngmseg':
        grouped = metrics(m['confusion_matrix'], classes, cfg['group'], allow_empty=True)
        for key in GROUP_SCORES:
            row[key+'_pct'] = pct(grouped[key])
            row[key+'_classes'] = '|'.join(grouped['included_classes'][key])
    for field in ('val_patch_loss', 'val_patch_loss_main', 'val_patch_loss_aux1', 'val_patch_loss_aux2',
                  'val_tiles', 'val_samples'):
        row[field] = event.get(field)
    row.update(valid_pixels=m['valid_pixels'], val_time_s=event.get('val_time_s'),
               mix_updates=event.get('mix_updates'),
               mode=cfg['mode'], seed=cfg['seed'], direction=cfg['name_dataset'],
               run_id=event['run_id'], timestamp=event['timestamp'])
    if 'experiment_id' in cfg:
        row.update(experiment_id=cfg['experiment_id'], max_iters=cfg['runner']['max_iters'])
    if cfg['selection'] == SELECTION:
        row.update(eval_split=event['eval_split'], domain=event['domain'], view=event['view'])
        if cfg['mode'] == 'uda':
            row.update({'cumulative_'+k: v for k, v in event['mix_cumulative'].items()})
    return row


def write_history(path, records, cfg, *, compact=False):
    if not records:
        return
    last = records[-1]
    remember_validation(pct(last['metrics']['mIoU']), pct(last['best']['score']))
    project = compact_row if compact else val_row
    rows = [project(r, cfg) for r in records]
    with atomic_file(path, 'w') as stream:
        stream.write('\ufeff')
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(csv_row(row) for row in rows)


def window_line(source, target=None):
    n, step, limit = source['window_updates'], source['iter'], source['max_iters']
    seconds = source.get('seconds')
    speed = format_log_value(seconds/n)+'s' if seconds else 'N/A'
    eta = str(timedelta(seconds=round(seconds*(limit-step)/n))) if seconds else 'N/A'
    mem = source.get('peak_allocated_mib')
    memory = f'{mem:.0f}MiB' if mem is not None else 'N/A'
    line = f"Iter [{step}/{limit}]  lr {source['lr']:.4e}  next_lr {source['next_lr']:.4e}  eta {eta}  time {speed}  memory {memory}"
    if target is None:
        return line+'  loss '+format_log_value(source.get('mean_step_source'))
    require(n == target['updates'], 'Source and Mix windows differ')

    def field(name, key):
        return f'  {name} ' + format_log_value(target[key], key)

    return (line + field('loss', 'loss_total') + field('loss_src', 'loss_src') + field('loss_mix', 'loss_mix')
            + field('q_mean', 'q_mean') + field('batch_q_mean', 'batch_q_mean')
            + f"  positive_target_updates {target['positive_target_updates']}/{n}"
            + field('effective_target_fraction', 'effective_target_fraction')
            + field('target_batch', 'target_batch_mean') + field('BN_batch', 'teacher_batch_mean')
            + field('valid', 'target_valid_fraction') + field('confidence', 'confidence_mean')
            + field('loss_mix_source', 'loss_mix_source') + field('loss_mix_target', 'loss_mix_target')
            + '  teacher_decay ' + format_log_value(source['teacher_decay']))


def score_line(m):
    return '  '.join(k+' '+(pct(m[k])+'%' if m[k] is not None else 'N/A') for k in SCORES)
