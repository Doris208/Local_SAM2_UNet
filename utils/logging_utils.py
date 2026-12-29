import json
import logging
import math
import platform
import re
import subprocess
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile


def timestamp():
    return datetime.now().astimezone().isoformat(timespec='seconds')


def claim_output_dirs(*paths):
    """Reserve new or empty directories before writing any experiment artifacts."""
    paths = sorted(set(paths), key=lambda path: len(path.parts))
    for path in paths:
        if path.exists() and (not path.is_dir() or any(path.iterdir())):
            raise FileExistsError(f'Output directory is not empty: {path}. Choose a new path.')
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)
        try:
            (path / '.sam2unet-run').touch(exist_ok=False)
        except FileExistsError as error:
            raise FileExistsError(f'Output directory already in use: {path}. Choose a new path.') from error
        # Recheck after claiming in case another writer created an output meanwhile.
        if any(item.name != '.sam2unet-run' for item in path.iterdir()):
            raise FileExistsError(f'Output directory is not empty: {path}. Choose a new path.')


@contextmanager
def run_logger(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(f'sam2unet.{path}')
    logger.setLevel(logging.INFO)
    logger.propagate = False
    fmt = '%(asctime)s | %(levelname)s | %(message)s'
    datefmt = '%Y-%m-%d %H:%M:%S'
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(logging.Formatter(fmt, datefmt))
    file_handler = logging.FileHandler(path, mode='x', encoding='utf-8')
    file_handler.setFormatter(logging.Formatter(fmt, datefmt))
    handlers = (console_handler, file_handler)
    for handler in handlers:
        logger.addHandler(handler)
    token = _validation.set(None)
    logger.addFilter(_format_record)
    try:
        yield logger
        # Only this run's training stream is authoritative for resume/selection.
        if re.fullmatch(r'\d{8}_\d{6}\.log', path.name):
            try:
                _publish_metrics(path)
            except (OSError, ValueError) as exc:
                logger.warning('Could not export readable metrics JSONL: %s', exc)
    finally:
        logger.removeFilter(_format_record)
        _validation.reset(token)
        for handler in handlers:
            logger.removeHandler(handler)
            handler.close()


def format_log_value(value, key='', *, signed=False):
    """Format display values only. Never feed the result back to the trainer."""
    if value is None:
        return 'N/A'
    if isinstance(value, float):
        key = str(key).lower()
        lr = key in ('lr', 'learning_rate', 'eta_min') or key.endswith(('_lr', '_learning_rate'))
        style = 'e' if lr or 0 < abs(value) < 1e-4 else 'f'
        return format(value, ('+' if signed else '') + '.4' + style)
    if isinstance(value, dict):
        return '{' + ', '.join(f'{k!r}: {format_log_value(v, k)}' for k, v in value.items()) + '}'
    if isinstance(value, (list, tuple)):
        body = ', '.join(format_log_value(v, key) for v in value)
        if isinstance(value, tuple):
            return '(' + body + (',' if len(value) == 1 else '') + ')'
        return '[' + body + ']'
    return str(value)


def metric_json(value, key='', *, indent=None, level=0):
    """Keep metric tokens numeric, including scientific notation for LR and tiny values."""
    if isinstance(value, float) and math.isfinite(value):
        return format_log_value(value, key)
    if not isinstance(value, (list, tuple, dict)) or not value:
        return json.dumps(value, ensure_ascii=False, allow_nan=False)

    def encode(item, name):
        return metric_json(item, name, indent=indent, level=level+1)

    if isinstance(value, dict):
        left, right = '{', '}'
        parts = (json.dumps(str(k), ensure_ascii=False) + ': ' + encode(v, k) for k, v in value.items())
    else:
        left, right = '[', ']'
        parts = (encode(v, key) for v in value)
    if indent is None:
        return left + ', '.join(parts) + right
    end = '\n' + ' '*(level*indent)
    start = end + ' '*indent
    return left + start + (',' + start).join(parts) + end + right


def csv_row(row):
    def cell(key, value):
        if isinstance(value, (dict, list, tuple)):
            return metric_json(value, key)
        return format_log_value(value, key) if isinstance(value, float) else value
    return {k: cell(k, v) for k, v in row.items()}


def log_event(stream, kind, task, **values):
    record = dict(timestamp=timestamp(), event=kind, task=task, **values)
    stream.write(metric_json(record) + '\n')
    stream.flush()


def _publish_metrics(path):
    # Export one event at a time. Never reopen a historical run for writing.
    source = path.with_suffix('.log.json')
    if not source.is_file():
        return
    with source.open(encoding='utf-8') as events, path.with_suffix('.metrics.jsonl').open('x', encoding='utf-8') as out:
        for line in events:
            out.write(metric_json(json.loads(line)) + '\n')


def module_lines(name, stats):
    def fields(row):
        return '  '.join(f'{k} {format_log_value(v, k)}' for k, v in row.items()
                         if k not in ('block', 'after_block'))

    lines, scalars = [], {}
    for key, items in stats.items():
        if isinstance(items, (list, tuple)) and items and all(isinstance(r, dict) for r in items):
            for i, row in enumerate(items):
                block = row.get('block', row.get('after_block'))
                # Original Hiera M1 emits three ordered transition slots without block IDs.
                if block is None and key == 'transitions' and len(items) == 3:
                    block = (2, 8, 44)[i]
                label = f'Block {block}' if block is not None else f'{key} {i+1}'
                lines.append(f'{name} | {label:<8} | {fields(row)}')
        else:
            scalars[key] = items
    if scalars:
        lines.append(f'{name} | {fields(scalars)}')
    return '\n'.join(lines)


# The shared runner embeds two-digit percentages in its final strings. Retain
# the displayed validation pair locally so neither training nor its identity changes.
_validation = ContextVar('validation_display', default=None)


def remember_validation(last, best):
    _validation.set((last, best))


def _format_record(record):
    msg, args = record.msg, record.args
    if isinstance(msg, (dict, list, tuple)) and not args:
        record.msg = format_log_value(msg)
    if not args or not isinstance(msg, str):
        return True
    if isinstance(args, dict):
        if msg.endswith('%s'):
            record.args = (format_log_value(args),)
        return True
    if msg == '%s %s' and len(args) == 2 and isinstance(args[1], dict):
        record.msg, record.args = module_lines(args[0], args[1]), ()
        return bool(record.msg)
    if msg == 'V3 Teacher stages %s':
        record.msg, record.args = module_lines('M1 V3', {'v3_stages': args[0]}), ()
        return True
    if _validation.get() and 'last Target Val mIoU' in msg and len(args) == 4:
        last, best = _validation.get()
        args = (*args[:2], last + '%' + args[2].partition('%')[2],
                re.sub(r'(best Target Val mIoU )[^%]+%', lambda m: m[1]+best+'%', args[3], count=1))
    # Change numeric specifiers before interpolation, never rewrite rendered paths.
    record.args = args
    if any(isinstance(v, (float, dict, tuple, list)) for v in args):
        specs = list(re.finditer(r'(?<!%)%[-+0 ]*\d*(?:\.\d+)?[sfegdi]', msg))
        if len(specs) == len(args):
            parts, values, pos = [], [], 0
            for match, value in zip(specs, args):
                prefix = msg[pos:match.start()]
                spec = match.group()
                if isinstance(value, (float, dict, tuple, list)):
                    key = 'lr' if prefix.rstrip(' =:').endswith(('lr', 'learning_rate')) else ''
                    spec, value = '%s', format_log_value(value, key)
                parts.extend((prefix, spec))
                values.append(value)
                pos = match.end()
            record.msg, record.args = ''.join(parts) + msg[pos:], tuple(values)
    return True


@contextmanager
def atomic_file(path, mode):
    """Publish a completed JSON or weight file via a same-directory replace."""
    stream = NamedTemporaryFile(mode=mode, encoding=None if 'b' in mode else 'utf-8',
                                prefix=path.name + '.', suffix='.tmp', dir=path.parent, delete=False)
    temp_path = Path(stream.name)
    try:
        with stream:
            yield stream
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)


def write_json(path, data):
    # Training state, configuration, locks and verified metrics are exact records.
    with atomic_file(path, 'w') as stream:
        if Path(path).name in ('summary.json', 'diagnostics.json'):
            stream.write(metric_json(data, indent=2))
        else:
            json.dump(data, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')


def environment_info(torch, device):
    if not torch.cuda.is_available():
        raise RuntimeError('SAM2-UNet requires CUDA. Run this entry point in the GPU environment.')
    try:
        result = subprocess.run(['git', 'rev-parse', 'HEAD'], check=True, capture_output=True,
                                text=True, timeout=3, cwd=Path(__file__).resolve().parents[1])
        commit = result.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        commit = 'unavailable'
    return {
        'git_commit': commit, 'python': platform.python_version(), 'system': platform.platform(),
        'pytorch': str(torch.__version__), 'pytorch_cuda': torch.version.cuda,
        'device': str(device), 'gpu_name': torch.cuda.get_device_name(device),
        'visible_gpu_count': torch.cuda.device_count(),
    }


def peak_memory_mib(torch, device):
    return torch.cuda.max_memory_allocated(device) / (1024 ** 2)
