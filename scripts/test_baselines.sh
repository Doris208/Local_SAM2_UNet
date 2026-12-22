#!/usr/bin/env bash
# 12 个 15K 学生模型的独立 Target Test。每组结果写入对应权重目录下的 preds/。
# 整图融合计分，预测图只保存彩色裁片 PNG。
# --plan 仅列出权重，--check 只核对远端训练目录。
set -euo pipefail
cd "$(dirname "$0")/.."

exec python -B -u - "$@" <<'PY'
import argparse
from contextlib import ExitStack
from datetime import datetime
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from uda import baselines, evaluation, run_io
from uda.config import EXPERIMENTS, list_configs, plan, require
from uda.protocol import batch_dir, key, load_lock, read, result_dir, safe_output
from utils.logging_utils import run_logger

cli = argparse.ArgumentParser(prog='bash scripts/test_baselines.sh', allow_abbrev=False)
options = cli.add_mutually_exclusive_group()
options.add_argument('--plan', action='store_true', help='Print paths without opening runs or datasets')
options.add_argument('--check', action='store_true', help='Check run metadata and file presence only')
args = cli.parse_args()

# 每个方向依次为 Source Only、UDA。步数和 run_id 取自本轮 Target Val 记录。
selected = {
    'A1': ((5500, '2af4f0dc321149538495cf9f622422f1'), (6500, '0986ea1ba4db4796ad95ef574031f84b')),
    'A3': ((5500, '26088f4eb10c442fb762c588014a6b7a'), (7000, '1bb2a1d9e0764e6e8b5f7ea278269b6f')),
    'A4': ((8500, '15f9f3df14bf4b21a68614285e51c902'), (9500, 'a55c5da77c4f4322980d8d298e55d5d4')),
    'C1': ((6000, '96b0e9513cdf4c34a781d2c021628e57'), (5500, 'f9a469f8bd154207a0b85ff69699c351')),
    'C2': ((12000, '629ca35f2f554a408542251dbfd07887'), (7000, '1853446331ed4d468ad5359feeaac112')),
    'C3': ((11000, '01022274ae9f41aa9c7e7620c95cf2e8'), (6000, '315393adadc040be841d5d1e4a1fd5b6')),
}
root = batch_dir('comparison', [2026])
manifest = root / 'protocol.lock.json'
tasks = {t['task_id']: t for t in list_configs()}
jobs, aliases = {}, {}
for tid, pair in selected.items():
    for mode, (step, run_id) in zip(('source_only', 'uda'), pair):
        info = plan(tasks[tid], mode, warm_source=True)
        name = key(tid, mode, info['seed'])
        original = Path(info['work_dir'])
        suffix = 'uda_baseline' if mode == 'uda' else 'source_only'
        run = original.with_name(info['name'] + '_' + suffix)
        best = run / f'best_mIoU_iter_{step}.pth'
        jobs[name] = (info, best, run_id)
        print(f'[{len(jobs):02}/12] {tid} {mode} -> {info["target"]["domain"]}/{info["target"]["view"]} test  {best.as_posix()}')
        print('        Output:', (run / 'preds').as_posix())
        if args.plan:
            continue
        state = read(run / 'run_state.json')
        ref = state.get('best') or {}
        require(state['status'] == 'completed' and state['progress']['iter'] == 15000
                and state['experiment_id'] == info['experiment_id'] and state['run_id'] == run_id
                and ref.get('run_id') == run_id and ref.get('iter') == step and ref.get('path') == best.name
                and ref.get('eval_split') == 'target_val' and ref.get('student') is True,
                f'{run}: expected the completed 15K run {run_id} and {best.name}')
        files = [best, run / 'config.json', *(run / f for f in run_io.logs(state))]
        if mode == 'uda' and not manifest.exists():
            # 首次锁定会审计 latest，但推理只加载上面指定的 best 学生。
            files.append(run / 'latest.pth')
            saved = Path(read(run / 'config.json')['effective_config']['work_dir'])
            if saved.resolve() != run.resolve():
                require(saved == original and not saved.exists() and not saved.is_symlink(),
                        f'{run}: cannot safely resolve original training directory {saved}')
                aliases[original] = run
        for path in files:
            require(path.is_file() and path.stat().st_size > 0, f'Missing or empty: {path}')

print('Protocol, batch log and summary:', root.as_posix())
if args.plan or args.check:
    raise SystemExit(0)

safe_output(root, '/root/shared-nvme/datasets', Path(EXPERIMENTS) / 'work_dirs')
require(not (root / 'frozen').exists(), 'Frozen protocol is read-only')
common = ['--group', 'comparison', '--protocol-dir', str(root)]
if not manifest.exists():
    # 仅在锁定期间恢复旧路径的可解析性，不移动目录、不改写训练配置。
    def remove_alias(link, target):
        if link.is_symlink() and link.readlink() == target:
            link.unlink()

    with ExitStack() as stack:
        mapping = Path(stack.enter_context(TemporaryDirectory())) / 'runs.json'
        mapping.write_text(json.dumps({k: str(p.parent) for k, (_, p, _) in jobs.items()}), encoding='utf-8')
        for link, target in aliases.items():
            link.symlink_to(target, target_is_directory=True)
            stack.callback(remove_alias, link, target)
        baselines.main(['lock', *common, '--run-map', str(mapping), '--preds-in-run'])

# 已锁定时也校验全部 12 项，防止误用其他批次的协议或权重。
lock = load_lock(manifest)
require(set(lock['runs']) == set(jobs) and lock['matrix'].get('result_layout') == 'run_preds',
        'Unexpected test roster or output layout')
for name, (info, best, run_id) in jobs.items():
    record = lock['runs'][name]
    require(record['best']['run_id'] == run_id and Path(record['run_dir']) / record['best']['path'] == best,
            f'{name}: locked checkpoint differs from {best}')
    require(result_dir(root, info, matrix=lock['matrix']) == best.parent / 'preds',
            f'{name}: output must be next to {best}')
baselines.check_evidence(lock)

log = root / datetime.now().strftime('test_%Y%m%d_%H%M%S_%f.log')
with run_logger(log) as logger:
    for i, (name, (info, best, _)) in enumerate(jobs.items(), 1):
        logger.info('[%02d/12] %s  %s', i, name, best)
        argv = [info['config'], '--mode', info['mode'], '--seed', str(info['seed']),
                '--manifest', str(manifest), '--split', 'target_test', '--color-patches-only']
        evaluation.run(evaluation.parser().parse_args(argv), restart=True)
        output = result_dir(root, info, matrix=lock['matrix'])
        scores = read(output / 'metrics.json')['metrics']
        ious = '  '.join(f"{c} {v['iou']:.2%}" if v['iou'] is not None else f'{c} N/A'
                         for c, v in zip(info['classes'], scores['per_class']))
        logger.info('%s  %s', name, run_io.score_line(scores))
        logger.info('%s  IoU  %s', name, ious)

baselines.main(['summarize', *common])
print('Target Test: 12/12 completed. Log:', log)
PY
