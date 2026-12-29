"""Read committed Target Val curves only. Never discover or rank run directories."""
import argparse
import csv
import math
from pathlib import Path
from statistics import mean
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.logging_utils import format_log_value
from uda import checkpoint as ck, diagnostics, run_io
from uda.config import CLASSES, FORMAL_ITERS, list_configs, require
from uda.protocol import LOCK_VERSION, digest, metrics, read
from uda.schedule import check_rates, schedule_for
from uda.train_config import UDA_VERSION, parser, resolve


POINTS = (500, 1500, 2000, 2500, 3000, 5000, 10000, 15000)
MID = tuple(range(3000, 5001, 500))


def matches_pct(value, text):
    # Older compact exports used two decimals.
    return text in (run_io.pct(value), f'{100*value:.2f}')


def csv_rows(root):
    with (root/'val_history.csv').open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    require(rows and all(r['eval_split'] == 'target_val' for r in rows), 'Expected Target Val CSV')
    return rows


def one(values, field):
    unique = set(values)
    require(len(unique) == 1 and None not in unique, f'Missing or inconsistent {field}')
    return unique.pop()


def audit_old_lock(path, old):
    # Integrity and provenance only. Never return this manifest to the evaluator.
    lock = read(path)
    protocol_id = lock.pop('protocol_id')
    require(path.name == 'protocol.lock.json' and lock['status'] == 'locked'
            and 0 < lock['version'] < LOCK_VERSION and digest(lock) == protocol_id
            and read(path.with_name('protocol.sha256.json')) == {'sha256': ck.file_digest(path)}
            and lock['matrix']['protocol'] == old['version'], 'Historical lock or version mismatch')
    run, = (r for r in lock['runs'].values() if r['final_run_id'] == old['owner'])
    require(run['mode'] == 'uda' and run['seed'] == old['seed']
            and run['selection_identity']['sha256'] == old['selection']
            and run['selection_identity']['direction'] == old['direction']
            and run['source_identity']['runner']['max_iters'] == old['budget']
            and run['best']['iter'] == old['best'] and run['best']['score'] == old['points'][old['best']][0],
            'Historical run differs from supplied lock')
    print('旧锁摘要和所选运行身份一致，仅供历史核对。')


def archived(path, *, current_log=False):
    rows = diagnostics.log_rows(path)
    require(rows, f'No complete events in {path}')
    start = rows[0]
    require(start['event'] == 'start' and start['mode'] == 'uda' and start['run_purpose'] == 'train'
            and (start['uda_version'] == UDA_VERSION) == current_log, 'Wrong UDA log version or run type')
    for key in ('run_id', 'direction', 'task_id', 'mode', 'experiment_id', 'uda_version', 'run_purpose'):
        one((r[key] for r in rows), key)
    task, = (t for t in list_configs() if t['task_id'] == start['task_id'])
    require(task['name_dataset'] == start['direction'], 'Wrong historical direction')
    history = csv_rows(path.parent)
    seed = int(one((r['seed'] for r in history), 'seed'))
    require(all(r['run_id'] == start['run_id'] and r['mode'] == 'uda' and r['direction'] == start['direction']
                and int(r['max_iters']) == start['max_iters'] and r['experiment_id'] == start['experiment_id']
                for r in history) and start.get('seed', seed) == seed, 'Historical CSV ownership mismatch')
    versions = one((r['checkpoint_version'] for r in rows if r['event'] == 'checkpoint'), 'checkpoint version')
    if current_log:
        _, expected = resolve(parser().parse_args([task['config'], '--mode', 'uda', '--seed', str(seed)]))
        require(start['max_iters'] == FORMAL_ITERS and start['experiment_id'] == expected['experiment_id']
                and start['next_lr'] == expected['initial_update_lr']
                and all(r['recipe_sha256'] == expected['recipe_sha256'] and r['ablation'] == 'baseline'
                        and r['seed'] == seed for r in rows), 'Unexpected recipe in transferred log')
        for row in rows:
            if row['event'] in ('mix_train', 'source_train', 'target_val', 'checkpoint'):
                check_rates(row, expected)
        vals = run_io.committed_vals(rows, mode='uda')
        require(len(vals) == len(history) and all(v['iter'] == int(r['iter'])
                and matches_pct(v[ck.METRIC], r['mIoU_pct']) for v, r in zip(vals, history)),
                'Transferred CSV differs from committed events')
        return summarize(rows, vals, task, seed, start['max_iters'], start['uda_version'])
    if start['uda_version'] == 'uda-classmix-weighted-v1':
        require(versions == 4, 'Unexpected weighted UDA checkpoint')
    commits = {}
    vals = []
    for row in rows:
        k = row['iter']
        if row['event'] == 'target_val':
            require(k not in commits, 'Duplicate validation')
            commits[k] = row
        if row['event'] == 'checkpoint' and k in commits:
            v = commits.pop(k)
            require(row['best'] == v['best'] and row['selection_sha256'] == v['selection_sha256']
                    and row['latest'] == dict(iter=k, path='latest.pth') and ck.valid_digest(row['best_sha256'])
                    and row['teacher_updates'] == row['mix_updates'] == k, 'Invalid historical commit')
            vals.append(v)
    require(len(vals) == len(history) and all(v['iter'] == int(r['iter'])
            and matches_pct(v[ck.METRIC], r['mIoU_pct']) for v, r in zip(vals, history)),
            'CSV differs from historical validation commits')
    return summarize(rows, vals, task, seed, start['max_iters'], start['uda_version'])


def source_csv(root, cfg, state):
    rows = csv_rows(root)
    require(state['status'] == 'completed' and not state['parent']
            and all(r['run_id'] == state['run_id'] and r['mode'] == 'source_only'
                    and r['direction'] == cfg['name_dataset'] and int(r['seed']) == cfg['seed'] for r in rows),
            'Expected one completed historical Source Only run')
    counts = {}
    log = root/run_io.logs(state)[0]
    if log.is_file():
        for line in log.read_text(encoding='utf-8').splitlines():
            parts = line.split()
            if parts and parts[0] in cfg['classes'] and len(parts) == 6 and parts[-1].isdigit():
                counts.setdefault(parts[0], set()).add(int(parts[-1]))
    support = tuple(one(counts[c], c) for c in cfg['classes']) if set(counts) == set(cfg['classes']) else None
    best = state['best']
    require(int(rows[-1]['best_iter']) == best['iter'] and best['student']
            and best['selection_sha256'] == state['selection_sha256'], 'SO best differs')
    points = {}
    for r in rows:
        k = int(r['iter'])
        score = float(r['mIoU_pct'])/100
        if k == best['iter']:
            require(matches_pct(best['score'], r['mIoU_pct']), 'SO score differs')
            score = best['score']
        tree = r.get('IoU_tree_pct')
        points[k] = (score, float(tree)/100 if tree else None)
    require([int(r['iter']) for r in rows] == list(range(500, cfg['runner']['max_iters']+1, 500)),
            'Incomplete SO validation curve')
    print('SO 缺原始事件，最佳 mIoU 取自 run_state，其他曲线使用 CSV 显示精度。')
    return dict(points=points, best=best['iter'], owner=state['run_id'], version='source_only/CSV',
                schedule=cfg['lr_scheduler'],
                direction=cfg['name_dataset'], seed=cfg['seed'], budget=cfg['runner']['max_iters'],
                selection=state['selection_sha256'], support=support, windows={},
                tiles=one((int(r['tiles']) for r in rows), 'tiles'),
                pixels=one((int(r['valid_pixels']) for r in rows), 'valid pixels'))


def current(root, mode):
    state = read(root/'run_state.json')
    cfg = read(root/'config.json')['effective_config']
    require(cfg['mode'] == mode and cfg.get('run_purpose', 'train') == 'train', 'Wrong run or smoke input')
    if mode == 'source_only' and not (root/run_io.logs(state)[1]).is_file():
        return source_csv(root, cfg, state)
    rows, _, cfg, identity, _ = diagnostics.history(root, snapshot_notes=[])
    vals = run_io.committed_vals(rows, mode=mode)
    require(vals, 'No committed Target Val yet')
    diagnostics.selection(rows, vals[-1]['best'], identity['selection_identity'])
    if mode == 'uda':
        diagnostics.aggregate(rows, cfg, identity)
    result = summarize(rows, vals, cfg, cfg['seed'], cfg['runner']['max_iters'],
                       cfg.get('uda', {}).get('version', 'source_only'))
    logged = [r for r in rows if r['event'] == 'source_train']
    for row in logged:
        check_rates(row, cfg)
    result.update(identity=identity, schedule=cfg['lr_scheduler'], complete=state['status'] == 'completed' and
                  [r['iter'] for r in logged] == list(range(10, result['budget']+1, 10)))
    return result


def summarize(rows, vals, task, seed, budget, version):
    classes = CLASSES[task['group']]
    points, windows = {}, {}
    require(vals and [v['iter'] for v in vals] == list(range(500, vals[-1]['iter']+1, 500))
            and vals[-1]['iter'] <= budget, 'Incomplete or repeated validation points')
    best = None
    supports = []
    for v in vals:
        k = v['iter']
        m = metrics(v['metrics']['confusion_matrix'], classes, task['group'])
        require(v['eval_split'] == 'target_val' and v[ck.METRIC] == m['mIoU']
                and v['val_tile_valid_pixels'] == m['valid_pixels'], 'Wrong global student metrics')
        supports.append(tuple(c['support_pixels'] for c in m['per_class']))
        tree = m['per_class'][classes.index('tree')]['iou'] if 'tree' in classes else None
        points[k] = (m['mIoU'], tree)
        if best is None or points[k][0] > points[best][0]:
            best = k
        require(v['best']['iter'] == best and v['best']['student'] and v['best']['score'] == points[best][0]
                and v['best']['selection_sha256'] == v['selection_sha256'], 'Invalid strict best')
    for r in rows:
        if r['event'] == 'mix_train' and r['iter'] <= max(points):
            w = r['window']
            require(r['iter'] == (len(windows)+1)*10 and w['updates'] == 10, 'Missing or duplicate mix window')
            windows[r['iter']] = w
    if version != 'source_only':
        require(len(windows)*10 == max(points), 'Incomplete mix history')
    return dict(points=points, best=best, owner=rows[-1]['run_id'], version=version,
                direction=task['name_dataset'], seed=seed, budget=budget, windows=windows,
                selection=one((v['selection_sha256'] for v in vals), 'selection'),
                tiles=one((v['val_tiles'] for v in vals), 'tiles'), support=one(supports, 'support'),
                pixels=one((v['val_tile_valid_pixels'] for v in vals), 'valid pixels'))


def scores(run):
    p = run['points']
    values = {str(k): p[k] for k in POINTS if k in p}
    values['best'] = p[run['best']]
    for label, steps in (('3K–5K', MID), ('last5', list(p)[-5:])):
        if len(steps) == 5 and all(k in p for k in steps):
            values[label] = tuple(mean(col) if None not in col else None for col in zip(*(p[k] for k in steps)))
    return values


def show(run):
    print('\n{direction}  {version}  seed={seed}  budget={budget}  run_id={owner}'.format(**run))
    print('selection={selection}  tiles={tiles}  valid={pixels}  GT support={support}'.format(**run))
    print(f"best@{run['best']}  last@{max(run['points'])}  mIoU / Tree IoU (%)")
    for label, pair in scores(run).items():
        print(f'{label:>8}', ' / '.join('N/A' if v is None else run_io.pct(v) for v in pair))
    windows = run['windows']
    if not windows:
        return
    def share(lo, hi):
        part = [w for k, w in windows.items() if lo < k <= hi]
        total = math.fsum(w['total_sum'] for w in part)
        return run_io.pct(math.fsum(w['target_loss_sum'] for w in part)/total)+'%' if total else 'N/A'
    print('目标 CE 占总损失比例（同期 / 累计），不能代表梯度占比或伪标签准确率')
    last = max(run['points'])
    for k in sorted({last, *POINTS}):
        if k <= last:
            print(f'{k-499}–{k}', share(k-500, k), '/', share(0, k))
    if last >= 5000:
        print('3001–5000', share(3000, 5000), '/ 累计', share(0, 5000))
        for k, (_, tree) in run['points'].items():
            if k >= 5000:
                if tree is not None and tree <= .01:
                    print(f'预警 @{k} Tree IoU ≤ 1%')
                if not any(w['effective_target_pixels'] for n, w in windows.items() if k-500 < n <= k):
                    print(f'预警 @{k} 最近 500 步目标有效监督为零')


def main():
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    runs = cli.add_mutually_exclusive_group()
    runs.add_argument('--run-log', type=Path, help='transferred single new UDA .log.json beside val_history.csv')
    cli.add_argument('--history-lock', type=Path, help='optional historical protocol.lock.json for --history-log')
    runs.add_argument('--run-dir', type=Path, help='exact new UDA run with config and event chain')
    cli.add_argument('--history-log', type=Path, help='exact historical UDA .log.json beside val_history.csv')
    cli.add_argument('--source-dir', type=Path, action='append', default=[])
    args = cli.parse_args()
    require(args.run_dir or args.run_log or args.history_log, 'Supply a UDA run or an explicit historical log')
    new = current(args.run_dir, 'uda') if args.run_dir else None
    if args.run_log:
        new = archived(args.run_log, current_log=True)
    old = None
    if args.history_log:
        try:
            old = archived(args.history_log)
        except FileNotFoundError as exc:
            if not new or args.history_lock:
                raise
            print(f'缺少历史 UDA 文件 {exc.filename}，跳过新旧差值。', file=sys.stderr)
    if args.history_lock:
        require(old, '--history-lock needs --history-log')
        audit_old_lock(args.history_lock, old)
    anchor = new or old
    for run in (new, old):
        if run:
            show(run)
    fields = ('direction', 'seed', 'selection', 'tiles', 'pixels', 'support')
    if new and old:
        require(all(new[k] == old[k] for k in fields + ('budget',)) and new['budget'] == FORMAL_ITERS,
                'Different validation identity, seed or budget')
        print('新版减历史 UDA，mIoU / Tree IoU（百分点）。目标批 BN 和预热同时变化，只能解释整体差异。')
        prior = scores(old)
        for key, pair in scores(new).items():
            if key in prior and (key not in ('best', 'last5') or max(new['points']) == max(old['points'])):
                print(key, ' / '.join('N/A' if None in (x, y) else format_log_value(100*(x-y), signed=True) for x, y in zip(pair, prior[key])))
    matched = False
    for root in args.source_dir:
        try:
            source = current(root, 'source_only')
        except FileNotFoundError as exc:
            print(f'缺少 Source Only 文件 {exc.filename}，跳过该参照。', file=sys.stderr)
            continue
        show(source)
        require(all(source[k] == anchor[k] for k in fields if k != 'support' or source[k] is not None),
                'Source Only direction, seed or validation identity differs')
        src = source.get('identity', {}).get('source', {})
        if source['budget'] != FORMAL_ITERS or source['schedule'] != schedule_for(FORMAL_ITERS, True):
            print('训练日程不匹配，只作整体方案参照')
        elif not src:
            print('缺少 LR 轨迹，无法严格配对')
        elif new and source.get('complete') and new.get('complete') and src == new['identity']['source'] and (
                source['identity']['selection_identity'] == new['identity']['selection_identity']):
            matched = True
            print('同日程 SO 的预算、日志 LR、初始化和验证身份一致。正式登记仍需完整协议锁。')
        else:
            print('训练完整性、初始化或身份未匹配，仅作参照')
    if not matched:
        print('未严格配对同预热 SO。')


if __name__ == '__main__':
    main()
