import json
import logging
import platform
import subprocess
from contextlib import contextmanager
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


class _RunFileFormatter(logging.Formatter):
    def formatMessage(self, record):
        message = super().formatMessage(record)
        if hasattr(record, 'global_iter'):
            return f'{message}, global_iter: {record.global_iter}'
        return message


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
    file_handler.setFormatter(_RunFileFormatter(fmt, datefmt))
    handlers = (console_handler, file_handler)
    for handler in handlers:
        logger.addHandler(handler)
    try:
        yield logger
    finally:
        for handler in handlers:
            logger.removeHandler(handler)
            handler.close()


def format_log_value(value):
    return 'N/A' if value is None else f'{value:.4f}'


def format_log_values(record, fields, prefix=''):
    return ', '.join(f'{key}: {format_log_value(record[prefix + key])}' for key in fields)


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
    with atomic_file(path, 'w') as stream:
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


def log_configuration(logger, title, *sections):
    logger.info('=== %s ===', title)
    for section in sections:
        for key, value in section.items():
            logger.info('  %s = %s', key, value)
