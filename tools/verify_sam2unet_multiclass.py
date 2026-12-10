"""Check SAM2-UNet output, freezing and one optimizer step on a CUDA device."""

import argparse
import json
from pathlib import Path
import sys

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_CONFIG = PROJECT_ROOT / 'configs' / 'models' / 'sam2_unet_hiera_large.json'
NO_GRADIENT_GROUPS = ('hiera_original', 'up4_unused')


def parse_args(model_config):
    dataset_config_path, class_key = model_config['num_classes_source'].rsplit(':', 1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hiera-checkpoint', type=Path, default=Path(model_config['pretrained_checkpoint']))
    parser.add_argument('--dataset-config', type=Path, default=PROJECT_ROOT / dataset_config_path)
    parser.add_argument('--num-classes', type=int, help='override the dataset class count for this check')
    parser.add_argument('--input-size', type=int, default=512, help='height and width of the square input')
    parser.add_argument('--forward-only', action='store_true', help='use eval mode and skip backward and the optimizer')
    parser.add_argument('--report', type=Path, help='write JSON to a new file')
    args = parser.parse_args()
    dataset_config = json.loads(args.dataset_config.read_text(encoding='utf-8'))
    if args.num_classes is None:
        args.num_classes = dataset_config[class_key]
    if type(args.num_classes) is not int or args.num_classes < 1:
        parser.error('num_classes must be a positive integer')
    if args.num_classes == 1 and not args.forward_only:
        parser.error('one-channel output checks require --forward-only because one-class cross-entropy has zero gradients')
    if dataset_config['input_channels'] != model_config['input_channels']:
        parser.error('dataset input_channels must match the model configuration')
    if args.input_size < 1:
        parser.error('--input-size must be positive')
    if args.report is not None and (args.report.exists() or args.report.is_symlink()):
        parser.error(f'--report already exists: {args.report}')
    return args, dataset_config


def parameter_groups(model):
    groups = {
        'adapter_prompt_learn': [p for wrapper in model.encoder.blocks for p in wrapper.prompt_learn.parameters()],
        'rfb': [p for module in (model.rfb1, model.rfb2, model.rfb3, model.rfb4) for p in module.parameters()],
        'decoder': [p for module in (model.up1, model.up2, model.up3) for p in module.parameters()],
        'main_head': list(model.head.parameters()),
        'side1': list(model.side1.parameters()),
        'side2': list(model.side2.parameters()),
        'up4_unused': list(model.up4.parameters()),
    }
    adapter_parameters = {id(p) for p in groups['adapter_prompt_learn']}
    groups['hiera_original'] = [p for p in model.encoder.parameters() if id(p) not in adapter_parameters]
    grouped_ids = [id(p) for params in groups.values() for p in params]
    if len(grouped_ids) != len(set(grouped_ids)) or set(grouped_ids) != {id(p) for p in model.parameters()}:
        raise RuntimeError('Parameter groups must cover each model parameter exactly once')
    for name, params in groups.items():
        expected_trainable = name != 'hiera_original'
        if not params or any(p.requires_grad != expected_trainable for p in params):
            raise RuntimeError(f'Parameter freeze policy failed for {name}')
    if any(p.requires_grad for wrapper in model.encoder.blocks for p in wrapper.block.parameters()):
        raise RuntimeError('An original Hiera block inside an Adapter is trainable')
    return groups


def set_check_mode(model, forward_only):
    if forward_only:
        model.eval()
    else:
        # Match train.py: the SAM2 builder marks pretrained modules as eval before Adapter construction.
        pretrained_eval = [module for module in model.modules() if not module.training]
        model.train()
        for module in pretrained_eval:
            module.training = False

    hiera_eval = not model.encoder.training and all(not wrapper.block.training for wrapper in model.encoder.blocks)
    adapter_train = all(wrapper.prompt_learn.training for wrapper in model.encoder.blocks)
    if not hiera_eval or adapter_train != (not forward_only):
        raise RuntimeError('Unexpected Hiera or Adapter training mode')
    return {'hiera_original_eval': hiera_eval, 'adapter_prompt_learn_train': adapter_train}


def check_outputs(outputs, head_names, expected_shape):
    if len(outputs) != len(head_names):
        raise RuntimeError(f'Expected {len(head_names)} output branches, got {len(outputs)}')
    shapes = {}
    for name, logits in zip(head_names, outputs):
        if tuple(logits.shape) != expected_shape or not logits.is_floating_point():
            raise RuntimeError(f'{name}: expected floating-point logits of shape {expected_shape}, '
                               f'got {tuple(logits.shape)} ({logits.dtype})')
        if not torch.isfinite(logits).all().item():
            raise RuntimeError(f'{name}: logits contain NaN or Inf')
        shapes[name] = list(logits.shape)
    return shapes


def check_gradients(groups):
    results = {}
    for name, params in groups.items():
        gradients = [p.grad for p in params if p.grad is not None]
        if name in NO_GRADIENT_GROUPS:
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


def check_optimizer_step(model, groups):
    # Full value comparisons use host snapshots so the frozen Hiera weights are not duplicated on CUDA.
    before = {name: [p.detach().to(device='cpu', copy=True) for p in params] for name, params in groups.items()}
    optimizer = torch.optim.SGD((p for p in model.parameters() if p.requires_grad), lr=1e-2)
    optimizer.step()

    results = {}
    for name, params in groups.items():
        changed = sum(not torch.equal(p.detach().cpu(), previous) for p, previous in zip(params, before[name]))
        if bool(changed) != (name not in NO_GRADIENT_GROUPS):
            raise RuntimeError(f'{name}: unexpected optimizer update result ({changed}/{len(params)} tensors changed)')
        results[name] = {'tensors_total': len(params), 'tensors_changed': changed}
    return results


def check_backward(model, groups, outputs, head_names, input_shape, ignore_index, device):
    n, _, height, width = input_shape
    target = torch.randint(model.num_classes, (n, height, width), device=device, dtype=torch.long)
    target.view(-1)[::97] = ignore_index
    target.view(-1)[1] = 1 if ignore_index == 0 else 0
    loss_fn = torch.nn.CrossEntropyLoss(ignore_index=ignore_index)
    losses = {name: loss_fn(out, target) for name, out in zip(head_names, outputs)}
    loss = sum(losses.values())
    if not torch.isfinite(loss).item():
        raise RuntimeError('CrossEntropyLoss produced NaN or Inf')
    loss.backward()
    gradients = check_gradients(groups)
    updates = check_optimizer_step(model, groups)
    return {
        'cross_entropy': {**{name: value.item() for name, value in losses.items()}, 'total': loss.item()},
        'ignored_target_pixels': (target == ignore_index).sum().item(),
        'gradients': gradients,
        'parameter_updates': updates,
    }


def main():
    model_config = json.loads(MODEL_CONFIG.read_text(encoding='utf-8'))
    args, dataset_config = parse_args(model_config)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for this model check')
    checkpoint = args.hiera_checkpoint.resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f'SAM2 Hiera Large checkpoint not found: {checkpoint}')

    sys.path.insert(0, str(PROJECT_ROOT))
    from SAM2UNet import SAM2UNet
    from utils.logging_utils import environment_info, peak_memory_mib

    if model_config['sam2_model_config'] != SAM2UNet.SAM2_MODEL_CONFIG:
        raise ValueError('The model JSON and SAM2UNet must select the same Hiera YAML')
    device = torch.device('cuda', torch.cuda.current_device())
    environment = environment_info(torch, device)
    torch.manual_seed(2026)
    torch.cuda.reset_peak_memory_stats(device)
    model = SAM2UNet(checkpoint_path=str(checkpoint), num_classes=args.num_classes).to(device)
    groups = parameter_groups(model)
    training_modes = set_check_mode(model, args.forward_only)

    params_by_group = {name: sum(p.numel() for p in params) for name, params in groups.items()}
    total = sum(params_by_group.values())
    frozen = params_by_group['hiera_original']
    input_shape = (1, model_config['input_channels'], args.input_size, args.input_size)
    head_names = model_config['output_heads']
    x = torch.randn(input_shape, device=device)
    with torch.set_grad_enabled(not args.forward_only):
        outputs = model(x)
    output_shapes = check_outputs(outputs, head_names, (1, model.num_classes, *input_shape[-2:]))
    backward = None
    if not args.forward_only:
        backward = check_backward(model, groups, outputs, head_names, input_shape, dataset_config['ignore_index'], device)
    torch.cuda.synchronize(device)

    result = {
        'environment': environment,
        'model_config': str(MODEL_CONFIG),
        'dataset_config': str(args.dataset_config.resolve()),
        'hiera_checkpoint': str(checkpoint),
        'hiera_checkpoint_loaded': True,
        'num_classes': model.num_classes,
        'ignore_index': dataset_config['ignore_index'],
        'forward_only': args.forward_only,
        'input_shape': list(input_shape),
        'output_shapes': output_shapes,
        'parameters': {'total': total, 'trainable': total - frozen, 'frozen': frozen, 'by_group': params_by_group},
        'parameter_freeze_policy_verified': True,
        'training_modes': training_modes,
        'backward': backward,
        'peak_cuda_allocated_mib': round(peak_memory_mib(torch, device), 2),
    }
    report_json = json.dumps(result, indent=2, allow_nan=False)
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        with args.report.open('x', encoding='utf-8') as stream:
            stream.write(report_json + '\n')
    print(report_json)


if __name__ == '__main__':
    try:
        main()
    except (OSError, RuntimeError, ValueError, KeyError) as error:
        raise SystemExit(f'SAM2-UNet multiclass verification failed: {error}') from error
