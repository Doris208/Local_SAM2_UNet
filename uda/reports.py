"""No inference here. Compare only audited results from one locked protocol."""

from pathlib import Path
from statistics import stdev
from uuid import uuid4

from uda import checkpoint as ck
from uda.comparison import SPECTRAL
from uda.config import CLASSES, HIERA, MODES, load_config, plan, require
from uda.evaluation import verify_result
from uda.protocol import (SCORES, check_matrix, child, fresh_dir, key, load_lock, mean, read, result_dir, table, write_text)
from utils.logging_utils import atomic_file, format_log_value, timestamp, write_json


def figure(width=10, height=6):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    fig = Figure(figsize=(width, height), constrained_layout=True)
    FigureCanvasAgg(fig)
    return fig


def save(fig, path):
    with atomic_file(path, 'wb') as stream:
        fig.savefig(stream, format='png', dpi=160)
    fig.clear()


def diagnostic_plots(out, curves, matrix):
    for name, series in curves.items():
        tr, val, target = (series[k] for k in ('source_train', 'target_val', 'mix_train'))
        if not tr:
            continue
        fig = figure(12, 9)
        loss, score, coverage, classes = fig.subplots(2, 2).flat
        for field in ('loss', 'loss_main', 'loss_aux1', 'loss_aux2'):
            loss.plot([e['iter'] for e in tr], [e[field] for e in tr], label=field)
        score.plot([e['iter'] for e in val], [100*e[ck.METRIC] for e in val], 'o-')
        if target:
            x, windows = zip(*[(e['iter'], e['window']) for e in target])
            for field in ('loss_src', 'loss_mix', 'loss_mix_target', 'loss_total'):
                loss.plot(x, [w[field] for w in windows], label=field)
            for field in ('q_mean', 'batch_q_mean', 'effective_target_fraction'):
                coverage.plot(x, [w[field] for w in windows], label=field)
            coverage.plot(x, [w['positive_target_updates']/w['updates'] for w in windows], label='positive step fraction')
            coverage.legend(fontsize=8)
            for i, label in enumerate(matrix['training'][name]['settings']['classes']):
                classes.plot(x, [w['effective_tgt_hist'][i]/w['mix_tgt_pixels'] for w in windows], label=label)
            classes.legend(fontsize=8)
        else:
            coverage.set_visible(False)
            classes.set_visible(False)
        loss.legend(fontsize=8)
        for ax, title in zip((loss, score, coverage, classes),
                             ('Loss', 'Target Val tile mIoU (%)', 'Target reliability', 'Weighted pixels / mixed target pixels')):
            ax.set(xlabel='Successful step', title=title)
        fig.suptitle(matrix['training'][name]['settings']['experiment_id'])
        save(fig, out/(name.replace('/', '_')+'.png'))


def delta(a, b):
    return 100*(a-b) if a is not None and b is not None else None


def stats(values):
    values = [v for v in values if v is not None]
    return dict(n=len(values), mean=mean(values), sample_std=stdev(values) if len(values) > 1 else None)


def differences(new, old, *, spectral=None, pending=None):
    require(new['group'] == old['group'] and new['seed'] == old['seed'] and
            new['protocol_id'] == old['protocol_id'], 'Mixed group, seed or protocol')
    a, b = new['data_identity'], old['data_identity']
    if spectral == 'target':
        require(a['view'] != b['view'] and all(a[k] == b[k] for k in a if k not in ('input_sha256', 'view')),
                'Target spectra have different GT, mapping or geography')
    else:
        require(a == b and new['files_sha256'] == old['files_sha256'], 'Incomparable target inputs')
    if spectral:
        require(new['mode'] == old['mode'] and (new['eval_task_id'], old['eval_task_id'], spectral) in SPECTRAL,
                'Wrong spectral comparison')
    else:
        require(new['eval_task_id'] == old['eval_task_id'] and (new['mode'], old['mode']) == ('uda', 'source_only'),
                'Wrong adaptation pair')
    row = dict(group=new['group'], task=new['eval_task_id'], seed=new['seed'], reference=old['eval_task_id'],
               mode=new['mode'] if spectral else 'uda-source_only', changed=spectral or 'method',
               protocol_id=new['protocol_id'], spatial_sha256=a['spatial_sha256'])
    if spectral:
        if pending:
            return dict(row, status='not_verified', reason=pending['reason'])
        row['status'] = 'verified'
    x, y = new['metrics'], old['metrics']
    row.update({k+'_pp': delta(x[k], y[k]) for k in (*SCORES, 'Goji_IoU', 'Veg_mIoU', 'NonVeg_mIoU') if k in x})
    row.update({c+'_IoU_pp': delta(v['iou'], w['iou']) for c, v, w in zip(a['classes'], x['per_class'], y['per_class'])})
    if not spectral:
        d = row['mIoU_pp']
        row['transfer'] = 'negative' if d < 0 else 'positive' if d > 0 else 'tie'
    return row


def collect(root, lock):
    records, missing, paths, evidence = {}, [], {}, {}
    m = lock['matrix']
    for name in m['evaluations']:
        tid, mode, seed = name.split('/')
        task = load_config(m['training'][name]['config'])
        info = plan(task, mode, int(seed[5:]), warm_source=True, backbone=m.get('backbone', HIERA))
        path = result_dir(root, info, matrix=m)
        if m.get('result_layout') == 'run_preds':
            require(path == child(lock['runs'][name]['run_dir'], 'preds'), f'{name}: invalid result path')
        else:
            path = child(root, path.relative_to(root))
        if not (path/'run_state.json').exists() or read(path/'run_state.json')['status'] != 'completed':
            missing.append(name)
            continue
        records[name] = verify_result(path, lock, name)
        paths[name] = path
        evidence[name] = ck.file_digest(path/'run_state.json')
    return records, missing, paths, evidence


def pair_all(records, seeds, not_verified=()):
    gains, spectra = [], []
    inputs = {}
    for name, r in records.items():
        identity = (r['data_identity'], r['files_sha256'])
        require(inputs.setdefault(r['eval_task_id'], identity) == identity,
                f'{name}: Test inputs differ across methods or seeds')
        if r['mode'] != 'uda':
            continue
        base = key(r['eval_task_id'], 'source_only', r['seed'])
        if base in records:
            gains.append(differences(r, records[base]))
    for new, old, role in SPECTRAL:
        for seed in seeds:
            for mode in MODES:
                a, b = key(new, mode, seed), key(old, mode, seed)
                if a in records and b in records:
                    pending = next((r for r in not_verified if r['task'] == new and r['seed'] == seed), None)
                    spectra.append(differences(records[a], records[b], spectral=role, pending=pending))
    return gains, spectra


def rows_for(records):
    overall, per_class, resources = [], [], []
    for name, r in records.items():
        m = r['metrics']
        ctx = dict(group=r['group'], task=r['eval_task_id'], mode=r['mode'], seed=r['seed'],
                   experiment_id=r['experiment_id'], max_iters=r['max_iters'],
                   train_task_id=r['train_task_id'], direction=r['direction'], target_view=r['target']['view'],
                   best_iter=r['best']['iter'], target_val_best_mIoU=r['best']['score'], target_test_mIoU=m['mIoU'], best_run_id=r['best']['run_id'],
                   valid_pixels=m['valid_pixels'], tiles=r['tile_count'], patches=r['patch_count'],
                   protocol_id=r['protocol_id'], sha256=r['sha256'], selection_sha256=r['selection_sha256'])
        class_iou = {'target_test_IoU_'+c: v['iou'] for c, v in zip(r['data_identity']['classes'], m['per_class'])}
        overall.append(dict(ctx, **class_iou, **{k: m[k] for k in (*SCORES[1:], 'Goji_IoU', 'Veg_mIoU', 'NonVeg_mIoU') if k in m}))
        resources.append(dict(ctx, **r['resources']))
        for label, values in zip(r['data_identity']['classes'], m['per_class']):
            per_class.append(dict(ctx, class_name=label, **values))
    return overall, per_class, resources


def compare_images(out, records, paths, gains):
    if not gains:
        return
    from PIL import Image, ImageDraw
    from uda.exports import panel, save_image
    from utils.confusion_plot import save_confusion_matrix

    for g in gains:
        tid, seed = g['task'], g['seed']
        a, b = (key(tid, mode, seed) for mode in MODES)
        if any(records[name].get('color_patches_only', False) for name in (a, b)):
            continue
        identity = records[a]['data_identity']
        legend = Image.new('RGB', (240, 130), 'white')
        draw = ImageDraw.Draw(legend)
        for i, (label, color) in enumerate(zip(identity['classes'], identity['palette'])):
            draw.rectangle((5, 5+i*25, 25, 25+i*25), fill=tuple(color), outline='black')
            draw.text((35, 7+i*25), label, fill='black')
        folder_root = out/'comparisons'/tid/f'seed_{seed}'
        save_image(folder_root/'legend.png', legend)
        for name in (a, b):
            r = records[name]
            title = (f"{r['direction']} / {r['mode']} / seed {seed}\n"
                     f"trained on {r['train_task_id']} / target Test / GT row (%)")
            save_confusion_matrix(folder_root/(r['mode']+'_confusion.png'), identity['classes'],
                                  r['metrics']['confusion_matrix'], title=title)
        for tile in records[a]['tiles']:
            tile_id = tile['tile_id']
            images = []
            for name, folder in ((a, 'input'), (a, 'gt'), (a, 'prediction'), (b, 'prediction')):
                with Image.open(paths[name]/'previews'/folder/(tile_id+'.png')) as im:
                    images.append(im.convert('RGB'))
            view = 'IRRG false color' if records[a]['target']['view'] == 'irrg' else 'RGB true color'
            panel(folder_root/(tile_id+'.png'), images,
                  [view, 'GT', 'Source Only ('+records[a]['train_task_id']+')', 'UDA ('+tid+')'],
                  f"{records[a]['direction']} seed {seed} tile {tile_id} | matched pixel grid")


def gain_plot(path, group, rows):
    import numpy as np
    fig = figure(11, max(4, len(rows)*.55+2))
    bar, heat = fig.subplots(1, 2)
    labels = [f"{r['task']} / {r['seed']}" for r in rows]
    values = [r['mIoU_pp'] for r in rows]
    bar.barh(labels, values, color=['#b34839' if v < 0 else '#24796e' for v in values])
    bar.invert_yaxis()
    bar.axvline(0, color='black', linewidth=.6)
    bar.set_xlabel('Target Test mIoU gain (pp)')
    names = CLASSES[group]
    matrix = np.asarray([[r[k+'_IoU_pp'] for k in names] for r in rows], dtype=float)
    scale = max(.01, np.nanmax(abs(matrix)) if np.isfinite(matrix).any() else 0)
    im = heat.imshow(matrix, cmap='RdBu', vmin=-scale, vmax=scale, aspect='auto')
    heat.set_xticks(range(len(names)), names, rotation=30, ha='right')
    heat.set_yticks(range(len(rows)), labels)
    fig.colorbar(im, ax=heat, label='IoU gain (pp)')
    fig.suptitle(group+' | UDA minus Source Only | task / seed')
    save(fig, path)


def group_summary(out, group, overall, gains, spectra, status):
    base = [r for r in overall if r['group'] == group]
    pairs = [r for r in gains if r['group'] == group]
    spect = [r for r in spectra if r['group'] == group and r['status'] == 'verified']
    if pairs:
        gain_plot(out/(group+'_gains.png'), group, pairs)
    fields = ['target_test_mIoU', *SCORES[1:]] + (['Goji_IoU', 'Veg_mIoU', 'NonVeg_mIoU'] if group == 'ngmseg' else [])
    tasks = sorted({r['task'] for r in base})
    by_task, changes, spectral = {}, {}, {}
    for task in tasks:
        for mode in MODES:
            hits = [r for r in base if r['task'] == task and r['mode'] == mode]
            by_task[task+'/'+mode] = {k: stats(r[k] for r in hits) for k in fields}
        hits = [r for r in pairs if r['task'] == task]
        if hits:
            changes[task] = {k: stats(r[k] for r in hits) for k in hits[0] if k.endswith('_pp')}
    for r in spect:
        name = r['task']+'-'+r['reference']+'/'+r['mode']
        hits = [s for s in spect if s['mode'] == r['mode'] and s['task'] == r['task']]
        spectral[name] = {k: stats(s[k] for s in hits) for k in r if k.endswith('_pp')}
    macro = {mode: {k: mean(by_task[t+'/'+mode][k]['mean'] for t in tasks) for k in fields} for mode in MODES}
    macro_gain = {k: mean(v[k]['mean'] for v in changes.values()) for k in next(iter(changes.values()), {})}
    lines = [f'# {group} 基线结果（{status}）', '', 'Target Val 只用于选学生。最佳步和 Val mIoU 后的列均为独立 Target Test 全图指标。比率用百分数，缺失用 —。',
             '', '|方向|种子|方法|最佳步|Val mIoU|Test 图幅数|'+'|'.join(fields)+'|', '|---|'+'---:|'*(5+len(fields))]
    for r in base:
        numbers = ['—' if r[k] is None else format_log_value(100*r[k]) for k in fields]
        lines.append(f"|{r['task']}|{r['seed']}|{r['mode']}|{r['best_iter']}|{format_log_value(100*r['target_val_best_mIoU'])}|{r['tiles']}|"+'|'.join(numbers)+'|')
    for mode, values in macro.items():
        numbers = ['—' if values[k] is None else format_log_value(100*values[k]) for k in fields]
        lines.append(f'|方向宏均值|—|{mode}|—|—|—|'+'|'.join(numbers)+'|')
    lines.extend(['', '## 同种子配对增益', '', '|方向|种子|ΔmIoU（百分点）|ΔmF1|ΔOA|判定|', '|---|---:|---:|---:|---:|---|'])
    for r in pairs:
        label = {'negative': '负迁移', 'positive': '提升', 'tie': '持平'}[r['transfer']]
        lines.append(f"|{r['task']}|{r['seed']}|{format_log_value(r['mIoU_pp'])}|{format_log_value(r['mF1_pp'])}|{format_log_value(r['OA_pp'])}|{label}|")
    lines.extend(['', '## 逐方向跨种子统计', '', '|方向|n|平均 ΔmIoU（百分点）|样本标准差|', '|---|---:|---:|---:|'])
    for task, values in changes.items():
        v = values['mIoU_pp']
        sd = '—' if v['sample_std'] is None else format_log_value(v['sample_std'])
        lines.append(f"|{task}|{v['n']}|{format_log_value(v['mean'])}|{sd}|")
    write_text(out/(group+'.md'), '\n'.join(lines)+'\n')
    return dict(pairs=len(pairs), per_task=by_task, paired_changes=changes, spectral=spectral,
                direction_macro=macro, macro_gain_pp=macro_gain,
                negative=[(r['task'], r['seed']) for r in pairs if r['transfer'] == 'negative'])


def summarize(root, lock, *, freeze=False, disclosed=False):
    from uda.baselines import check_evidence, describe, resources

    matrix = lock['matrix']
    unverified = check_matrix(lock)
    disclosed = disclosed or lock.get('test_informed_design', False)
    if freeze:
        check_evidence(lock)
    records, missing, paths, evidence = collect(root, lock)
    gains, spectra = pair_all(records, matrix['seeds'], unverified)
    complete = not missing and not unverified and len(gains) == matrix['pairs']
    require(not freeze or complete, f'Cannot freeze. Missing={missing}, not_verified={unverified}')
    status = ('frozen' if freeze else 'evaluated') if complete else 'incomplete'
    target = child(root, 'frozen') if freeze else fresh_dir(root, 'summary')
    require(not target.exists(), 'Refusing to replace archive')
    out = child(root, '.publishing-'+uuid4().hex)
    out.mkdir()
    overall, per_class, costs = rows_for(records)
    for name, rows in [('baseline_results', overall), ('per_class_results', per_class), ('paired_gains', gains),
                       ('spectral_comparison', spectra), ('inference_resources', costs)]:
        table(out/(name+'.csv'), rows, None if rows else ['group', 'task', 'mode', 'seed'])
    train = [dict(name=k, status=v['status'], **v['diagnostic']) for k, v in lock['runs'].items()]
    table(out/'training_diagnostics.csv', train)
    resources(out, train)
    compare_images(out, records, paths, gains)
    groups = {v['settings']['group'] for v in matrix['training'].values()}
    summaries = {g: group_summary(out, g, overall, gains, spectra, status) for g in sorted(groups)}
    scenes = {r['target']['domain']: sorted({t['tile_id'] for t in r['tiles']})
              for r in records.values() if r['group'] == 'ngmseg'}
    summary = dict(status=status, protocol_id=lock['protocol_id'], scope=matrix['group'], groups=summaries,
                   missing=missing, not_verified=unverified, ngmseg_test_tiles=scenes, pairs=len(gains),
                   test_informed_design=disclosed, unique_runs=len(train), results=len(records), evidence=evidence)
    write_json(out/'summary.json', summary)
    notes = [f"# 基线汇总 · {matrix['group']} · {status}", '', f"完成 {len(gains)}/{matrix['pairs']} 个配对。",
             f"缺项 {missing}。光谱证据不足（not_verified）{unverified}。", '']
    for g, data in summaries.items():
        value = data['macro_gain_pp'].get('mIoU_pp')
        gain = '—' if value is None else format_log_value(value)
        notes.append(f"- [{g}]({g}.md) 有 {data['pairs']} 对，已配对方向宏平均 ΔmIoU 为 {gain} 个百分点。负迁移 {data['negative']}。")
        if data['paired_changes']:
            values = [data['macro_gain_pp'][c+'_IoU_pp'] for c in CLASSES[g]]
            changes = [c+' '+('—' if v is None else format_log_value(v, signed=True)) for c, v in zip(CLASSES[g], values)]
            notes.append('  逐类方向宏平均 ΔIoU（百分点）为 '+'，'.join(changes)+'。')
    notes.extend(['', f'NGMSeg 实际目标场景按域去重为 {scenes}。同场景的切片和不同种子不能作为独立地理样本。',
                  '目标 Val 标签参与选权。只比较完整训练策略，不能将差值归因于单个组件。类别与光谱差值详见 CSV。',
                  '本批目标成绩已用于后续设计，不能再作为未查看的盲测。' if disclosed else
                  '本批目标成绩已报告。后续若用于设计，必须披露并重新界定独立测试。'])
    write_text(out/'summary.md', '\n'.join(notes)+'\n')
    if freeze:
        require(load_lock(root/'protocol.lock.json') == lock, 'Lock changed during freeze')
        check_evidence(lock)
        require(collect(root, lock)[3] == evidence, 'Results changed during freeze')
        write_json(out/'baseline_snapshot.json', dict(summary, created=timestamp(), lock=lock,
                   results_index={k: str(v) for k, v in paths.items()}))
        write_text(out/'protocol.md', describe(lock))
        write_text(out/'handover_04.md', '\n'.join(notes+['', '沿用登记协议。'
                    '独立 Target Val 选学生，目标 Train 只使用无标签影像，Target Test 仅用于最终报告。任何协议变更请使用新版本并记录差异。'])+'\n')
        lines = [f'{ck.file_digest(p)}  {p.relative_to(out).as_posix()}' for p in sorted(out.rglob('*')) if p.is_file()]
        lines.append(f"{ck.file_digest(root/'protocol.lock.json')}  {root/'protocol.lock.json'}")
        for run in lock['runs'].values():
            lines.append(f"{run['sha256']}  {Path(run['run_dir'])/run['best']['path']}")
            for segment in run['chain']:
                lines.extend(f"{v}  {Path(segment['root'])/k}" for k, v in segment['evidence'].items())
        lines.extend(f"{v}  {paths[k]/'run_state.json'}" for k, v in evidence.items())
        write_text(out/'checksums.sha256', '\n'.join(lines)+'\n')
    target.parent.mkdir(exist_ok=True)
    out.rename(target)
    print(status, target)
