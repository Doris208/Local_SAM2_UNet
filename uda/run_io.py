"""Training artifacts. The event stream is authoritative, the validation CSV is a projection."""

import csv
from datetime import datetime, timedelta
import re

from uda.config import require
from uda.protocol import SCORES, SOURCE_FIELDS, metrics, read
from utils.logging_utils import atomic_file, format_log_value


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
    if cfg['mode'] == 'ema':
        adaptation = data['adaptation_identity'] = identity['adaptation']
        adaptation['recipe'] = cfg['ema']
        identity['stream']['target'] = adaptation['target']
    return {name: data[name] for name in names}


def committed_vals(rows):
    pending, saved = {}, {}
    for row in rows:
        if row['event'] not in ('source_val', 'checkpoint'):
            continue
        step = row['iter']
        key = row['run_id'], step
        if row['event'] == 'source_val':
            pending[key] = row
        elif row['event'] == 'checkpoint' and key in pending:
            val = pending.pop(key)
            require(row['latest'] == dict(iter=step, path='latest.pth') and row['best'] == val['best']
                    and row.get('target_updates') == val.get('target_updates'), 'Inconsistent validation commit')
            saved[step] = val
    return [saved[i] for i in sorted(saved)]


def pct(x, digits=8):
    return '' if x is None else f'{100*x:.{digits}f}'


def val_row(event, cfg):
    classes = cfg['classes']
    m, best = event['metrics'], event['best']
    row = dict(iter=event['iter'])
    row.update({k+'_pct': pct(m[k]) for k in SCORES})
    row.update(is_best=int(event['improved']), best_iter=best['iter'], best_mIoU_pct=pct(best['score']))
    for name, scores in zip(classes, m['per_class']):
        for label in ('IoU', 'F1', 'Precision', 'Recall'):
            row[f'{label}_{name}_pct'] = pct(scores[label.lower()])
        row['Support_'+name] = scores['support_pixels']
    if cfg['group'] == 'ngmseg':
        grouped = metrics(m['confusion_matrix'], classes, cfg['group'], allow_empty=True)
        for key in ('Goji_IoU', 'Veg_mIoU', 'NonVeg_mIoU'):
            row[key+'_pct'] = pct(grouped[key])
            row[key+'_classes'] = '|'.join(grouped['included_classes'][key])
    for field in ('val_patch_loss', 'val_patch_loss_main', 'val_patch_loss_aux1', 'val_patch_loss_aux2',
                  'val_tiles', 'val_samples'):
        row[field] = event.get(field)
    row.update(valid_pixels=m['valid_pixels'], val_time_s=event.get('val_time_s'),
               target_updates=event.get('target_updates') if cfg['mode'] == 'ema' else None,
               mode=cfg['mode'], seed=cfg['seed'], direction=cfg['name_dataset'],
               run_id=event['run_id'], timestamp=event['timestamp'])
    return row


def write_history(path, records, cfg):
    if not records:
        return
    rows = [val_row(r, cfg) for r in records]
    with atomic_file(path, 'w') as stream:
        stream.write('\ufeff')
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def window_line(source, target=None):
    n, step, limit = source['window_updates'], source['iter'], source['max_iters']
    seconds = source.get('seconds')
    speed = f'{seconds/n:.3f}s' if seconds else 'N/A'
    eta = str(timedelta(seconds=round(seconds*(limit-step)/n))) if seconds else 'N/A'
    mem = source.get('peak_allocated_mib')
    memory = f'{mem:.0f}MiB' if mem is not None else 'N/A'
    line = f"Iter [{step}/{limit}]  lr {source['lr']:.4e}  eta {eta}  time {speed}  memory {memory}"
    if target is None:
        return line+'  loss '+format_log_value(source.get('mean_step_source'))
    require(n == target['updates'], 'Source and target windows differ')
    src, total = target['source_sum'], target['total_sum']
    keep = pct(target['n_keep']/target['n_valid'], 2)+'%' if target['n_valid'] else 'N/A (0 valid)'
    line += f'  loss {total/n:.4f}  loss_src {src/n:.4f}  loss_tgt {(total-src)/n:.4f}  keep {keep}'
    return line if target['target_updates'] else line+'  no target contribution'


def score_line(m):
    return '  '.join(k+' '+(pct(m[k], 2)+'%' if m[k] is not None else 'N/A') for k in SCORES[:4])
