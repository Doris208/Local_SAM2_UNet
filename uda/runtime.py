"""Shared runtime for source supervision, UDA and full-tile evaluation."""

from hashlib import sha256
from pathlib import Path
import random
from time import perf_counter

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader

from datasets.rs_dataset import read_raster
from tools.prepare_vaihingen import colorize_labels, label_colors
from uda.config import require
from uda.run_io import MIX_PANELS
from utils.inference import TileAccumulator, infer_logits
from utils.logging_utils import peak_memory_mib
from utils.losses import PixelLossTotals
from utils.metrics import MulticlassConfusion


AMP_DTYPES = {'bf16': torch.bfloat16, 'fp16': torch.float16}
METRICS = ('mIoU', 'mF1', 'OA', 'mAcc', 'mPrecision')


def seed_worker(_worker_id):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def prepare_tile_loader(cfg, dataset, generator):
    if not dataset.patch_metadata:
        raise ValueError('Tile evaluation requires prepared patch metadata')
    data = cfg['data']
    ordered = sorted(range(len(dataset)), key=lambda i: (dataset.patch_metadata[dataset.stems[i]]['tile_id'],
                                                        dataset.stems[i]))
    return DataLoader(dataset, batch_size=data['val_batch_size'], sampler=ordered, shuffle=False, drop_last=False,
                      generator=generator, num_workers=data['num_workers'], pin_memory=data['pin_memory'],
                      worker_init_fn=seed_worker)


def set_train_mode(model, pretrained_eval):
    model.train()
    for module in pretrained_eval:
        module.training = False
    if hasattr(model, 'options'):
        require(not model.encoder.training and all(not b.block.training and b.prompt_learn.training
                for b in model.encoder.blocks) and all(m.training for m in model.children() if m is not model.encoder),
                'Unexpected variant mode')
    if hasattr(model, 'projections'):
        require(not model.encoder.training and all(not b.block.training and b.prompt_learn.training
                for b in model.encoder.blocks) and all(m.training for m in model.children() if m is not model.encoder),
                'Unexpected DINOv2/Adapter or decoder mode after train()')
        parameter_groups(model)


def autocast(precision):
    return torch.autocast('cuda', dtype=AMP_DTYPES.get(precision), enabled=precision != 'fp32')


def batch_valid_pixels(batch):
    # The Dataset counted ignore pixels after the crop and flips, before CUDA transfer.
    valid = batch['label'].numel() - int(batch['meta']['ignore_pixels'].sum())
    if not 0 <= valid <= batch['label'].numel():
        raise ValueError('Invalid ignore-pixel count in batch metadata')
    return valid


def cuda_memory(device):
    return {'peak_allocated_mib': peak_memory_mib(torch, device),
            'peak_reserved_mib': torch.cuda.max_memory_reserved(device) / (1024 ** 2)}


def save_visualization(root, meta, label, logits, colors):
    directory = root / meta['stem'][0]
    directory.mkdir(parents=True, exist_ok=False)
    image = read_raster(Path(meta['image_path'][0]), 'RGB', tuple(label.shape))
    prediction = logits.argmax(axis=0).astype(np.uint8)
    gt = colorize_labels(label.astype(np.uint8), colors, meta['label_path'][0])
    rgb = colorize_labels(prediction, colors, meta['stem'][0])
    for name, pixels in (('input', image), ('gt', gt), ('prediction', rgb)):
        Image.fromarray(pixels).save(directory / f'{name}.png')


@torch.inference_mode()
def evaluate_tiles(model, loader, criterion, device, cfg, *, on_patch=None, on_tile=None, on_progress=None,
                   on_input=None, on_fused=None):
    """Evaluate ordered native patches with at most one fused tile in memory."""
    model.eval()
    evaluation = cfg['evaluation']
    totals = PixelLossTotals(criterion, device)
    confusion = MulticlassConfusion(criterion.num_classes, criterion.ignore_index)
    tile = None
    patches = []
    finished_tiles = set()
    if on_progress is not None:
        forward_start = torch.cuda.Event(enable_timing=True)
        forward_end = torch.cuda.Event(enable_timing=True)
        previous = perf_counter()

    def finish(current):
        logits, labels = current.finish()
        prediction = logits.argmax(axis=0)
        if on_tile is None and on_fused is None:
            confusion.update(prediction, labels)
        else:
            prediction = prediction.astype(np.uint8)
            tile_confusion = MulticlassConfusion(criterion.num_classes, criterion.ignore_index)
            tile_confusion.update(prediction, labels)
            confusion.matrix += tile_confusion.matrix
            metrics = tile_confusion.compute()
            if on_fused is not None:
                on_fused(current.tile_id, current.shape, patches, prediction, metrics, labels)
            if on_tile is not None:
                on_tile(current.tile_id, current.shape, patches, prediction, metrics)
        finished_tiles.add(current.tile_id)

    for i, batch in enumerate(loader):
        if on_progress is not None:
            data_time = perf_counter() - previous
        meta = batch['meta']
        tile_id = meta['tile_id'][0]
        tile_shape = tuple(meta['tile_shape'][0].tolist())
        if tile is None or tile.tile_id != tile_id:
            if tile is not None:
                finish(tile)
                del tile
                patches.clear()
            if tile_id in finished_tiles:
                raise ValueError(f'Evaluation reordered already-finished tile {tile_id}')
            tile = TileAccumulator(tile_id, tile_shape, criterion.num_classes, criterion.ignore_index)
        if tile.shape != tile_shape or meta['spatial_mode'] != ['native']:
            raise ValueError(f'{tile_id}: inconsistent tile shape or non-native evaluation window')
        x = batch['image'].to(device, non_blocking=cfg['data']['pin_memory'])
        target = batch['label'].to(device, non_blocking=cfg['data']['pin_memory'])
        valid = batch_valid_pixels(batch)
        with autocast(cfg['precision']):
            if on_progress is not None:
                forward_start.record()
            outputs = infer_logits(model, x, criterion.num_classes, mode=evaluation['inference_mode'],
                                   crop_size=evaluation['crop_size'], stride=evaluation['stride'])
            if on_progress is not None:
                forward_end.record()
        sums = criterion.sums(outputs, target)
        if not torch.stack([torch.isfinite(out).all() for out in outputs] + [torch.isfinite(sums).all()]).all().item():
            raise FloatingPointError(f'Non-finite evaluation logits or loss for {meta["filename"][0]}')
        totals.update(sums, valid)
        label = batch['label'][0].numpy()
        logits = outputs[0][0].cpu().numpy()
        window = tuple(meta['window'][0].tolist())
        tile.add(logits, label, window)
        if on_input is not None:
            on_input(meta, batch['image'][0].numpy(), label)
        if on_tile is not None or on_fused is not None:
            patches.append((meta['stem'][0], window))
        if on_patch is not None:
            on_patch(i, meta, label, logits)
        del outputs, x, target, label, logits
        if on_progress is not None:
            # The finite-value check and blocking main-logit copy have completed both events.
            on_progress(i + 1, data_time, forward_start.elapsed_time(forward_end) / 1000)
            previous = perf_counter()
    if tile is None:
        raise ValueError('Tile evaluation requires at least one patch')
    finish(tile)
    del tile
    return totals.compute(), totals.valid_pixels, confusion.compute(), len(finished_tiles)


def validate(model, loader, criterion, device, cfg, vis_dir, colors):
    spec, data = cfg['target_val'], loader.dataset
    require(spec['eval_split'] == 'target_val' and data.split == spec['split'] == 'val'
            and data.data_root == Path(spec['root']).resolve()
            and data.channel_order == tuple(spec['channel_order']) and data.classes == tuple(cfg['classes']),
            f"{cfg['task_id']}: expected Target Val {spec['domain']}/{spec['view']} at {spec['root']}")
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()

    def visualize(i, meta, label, logits):
        if i < cfg['logging']['vis_num_samples']:
            save_visualization(vis_dir, meta, label, logits, colors)

    val_losses, valid_pixels, metrics, tile_count = evaluate_tiles(model, loader, criterion, device, cfg, on_patch=visualize)
    torch.cuda.synchronize(device)
    require(metrics['valid_pixels'] > 0 and all(metrics[k] is not None and 0 <= metrics[k] <= 1 for k in METRICS),
            f"{cfg['task_id']}: invalid Target Val global metrics at {spec['root']}")
    val_memory = {f'val_{key}': value for key, value in cuda_memory(device).items()}
    return ({**{f'val_patch_{k}': v for k, v in val_losses.items()},
             **{f'val_tile_{k}': metrics[k] for k in METRICS}, 'val_samples': len(loader.dataset),
             'val_tiles': tile_count, 'val_patch_valid_pixels': valid_pixels,
             'val_tile_valid_pixels': metrics['valid_pixels'], 'val_time_s': perf_counter() - start,
             **val_memory}, metrics)


def parameter_groups(model):
    groups = {
        'adapter_prompt_learn': [p for wrapper in model.encoder.blocks for p in wrapper.prompt_learn.parameters()],
        **{f'rfb{i}': list(getattr(model, f'rfb{i}').parameters()) for i in range(1, 5)},
        **{f'up{i}': list(getattr(model, f'up{i}').parameters()) for i in range(1, 4)},
        'main_head': list(model.head.parameters()),
        'side1': list(model.side1.parameters()),
        'side2': list(model.side2.parameters()),
        'up4_unused': list(model.up4.parameters()),
    }
    for i, module in enumerate(getattr(model, 'dynamic', ()), 1):
        groups[f'dynamic_{i}'] = list(module.parameters())
    if hasattr(model, 'evidence_head'):
        groups['evidence_head'] = list(model.evidence_head.parameters())
    adapter_parameters = {id(p) for p in groups['adapter_prompt_learn']}
    frozen = 'hiera_original'
    if hasattr(model, 'projections'):
        frozen = 'dinov2_original'
        groups['projections'] = list(model.projections.parameters())
    groups[frozen] = [p for p in model.encoder.parameters() if id(p) not in adapter_parameters]
    grouped_ids = [id(p) for params in groups.values() for p in params]
    if len(grouped_ids) != len(set(grouped_ids)) or set(grouped_ids) != {id(p) for p in model.parameters()}:
        raise RuntimeError('Parameter groups must cover each model parameter exactly once')
    for name, params in groups.items():
        expected_trainable = name != frozen
        if not params or any(p.requires_grad != expected_trainable for p in params):
            raise RuntimeError(f'Parameter freeze policy failed for {name}')
    if any(p.requires_grad for wrapper in model.encoder.blocks for p in wrapper.block.parameters()):
        raise RuntimeError(f'{frozen}: trainable block inside an Adapter')
    return groups


def check_gradients(model):
    import torch

    require(not model.encoder.training and all(not b.block.training and b.prompt_learn.training
                                               for b in model.encoder.blocks), 'Unexpected encoder/Adapter mode')
    groups = parameter_groups(model)
    results = {}
    for name, params in groups.items():
        gradients = [p.grad for p in params if p.grad is not None]
        if name in ('hiera_original', 'dinov2_original', 'up4_unused'):
            if gradients:
                raise RuntimeError(f'{name}: unexpected gradients')
            results[name] = {'tensors_with_gradient': 0}
            continue

        if len(gradients) != len(params):
            raise RuntimeError(f'{name}: {len(gradients)}/{len(params)} parameter tensors received gradients')
        finite = torch.stack([torch.isfinite(grad).all() for grad in gradients]).all().item()
        nonzero = torch.stack([torch.count_nonzero(grad) for grad in gradients]).any().item()
        if not finite or not nonzero:
            raise RuntimeError(f'{name}: expected finite gradients with at least one nonzero value')
        results[name] = {'tensors_with_gradient': len(gradients), 'finite': finite, 'nonzero': nonzero}
    return results


def state_digest(state):
    """Only at smoke boundaries. Include scalar integer buffers in the byte comparison."""
    import torch

    digest = sha256()
    for key, value in sorted(state.items()):
        digest.update(str((key, tuple(value.shape), value.dtype)).encode())
        digest.update(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy())
    return digest.hexdigest()


def audit_pair(student, teacher, optimizer):
    from SAM2UNet import RFB_modified
    channels = (144, 288, 576, 1152)
    for model in (student, teacher):
        blocks = [m for m in model.modules() if isinstance(m, RFB_modified)]
        require(len(blocks) == 4 and all(block is getattr(model, f'rfb{i}')
                and block.conv_res.conv.in_channels == c and block.conv_res.conv.out_channels == 64
                for i, (block, c) in enumerate(zip(blocks, channels), 1)), 'Unexpected RFB layout')
    trained = {id(p) for group in optimizer.param_groups for p in group['params']}
    require(trained == {id(p) for p in student.parameters() if p.requires_grad}
            and trained.isdisjoint(id(p) for p in teacher.parameters()), 'Unexpected AdamW membership')
    return dict(rfb_inputs=list(channels), rfb_outputs=[64]*4, teacher_in_optimizer=False)


def save_support(root, maps):
    root.mkdir(parents=True, exist_ok=False)
    for name, tensor in maps.items():
        pixels = (tensor.detach().clamp(0, 1)*255).round().byte().cpu().numpy()
        Image.fromarray(pixels).save(root/(name+'.png'))


def save_mix(root, panels, norm, colors):
    require(len(panels) == len(MIX_PANELS), 'Incomplete ClassMix visualization')
    root.mkdir(parents=True, exist_ok=False)
    for name, tensor in zip(MIX_PANELS, panels):
        data = tensor.detach().cpu().numpy()
        require(data.shape[-2:] == tuple(panels[0].shape[-2:]), f'Wrong panel geometry: {name}')
        if name in ('source', 'target_weak', 'mix', 'strong_mix_input'):
            require(data.ndim == 3 and data.shape[0] == 3 and data.dtype.kind == 'f', f'Expected image: {name}')
            image = data.transpose(1, 2, 0)*np.array(norm['std']) + np.array(norm['mean'])
            pixels = np.rint(image.clip(0, 1)*255).astype(np.uint8)
        elif name == 'C_1_source':
            require(data.ndim == 2 and data.dtype == np.bool_, 'Expected boolean ClassMix selection')
            pixels = data.astype(np.uint8)*255
        else:
            require(data.ndim == 2 and data.dtype.kind in 'iu', f'Expected class indices: {name}')
            pixels = colorize_labels(data.astype(np.uint8), colors, name)
        Image.fromarray(pixels).save(root / (name+'.png'))
