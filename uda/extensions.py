"""Stateless opt-in contracts. Neither hook is registered on the baseline model."""

from uda.config import require


def feature_levels(levels, hook=None, role='student', training=False):
    if hook is None:
        return levels
    require(role in ('student', 'teacher') and len(levels) == 4 and all(
        x.ndim == 4 and x.is_floating_point() and x.shape[0] == levels[0].shape[0] for x in levels),
        'M1 requires four floating BCHW feature levels')
    values = hook(levels, dict(role=role, training=training))
    if values is None:
        return levels
    require(isinstance(values, (tuple, list)) and len(values) == 4, 'M1 must return four levels')
    for x, y in zip(levels, values):
        require(type(x) is type(y) and x.shape == y.shape and x.dtype == y.dtype and x.device == y.device
                and x.requires_grad == y.requires_grad and (not x.requires_grad or y is x or not y.is_leaf),
                'M1 changed shape, dtype, device or gradient contract')
    return values


def filter_pixels(confidence, classes, valid, keep, hook=None):
    if hook is None:
        return keep
    require(valid.ndim == 3 and str(valid.dtype) == str(keep.dtype) == 'torch.bool'
            and str(classes.dtype) == 'torch.int64' and confidence.is_floating_point()
            and all(x.shape == valid.shape and x.device == valid.device and not x.requires_grad
                    for x in (confidence, classes, keep)), 'M2 requires detached matching BHW tensors')
    counts = dict(n_valid=int(valid.sum().item()), n_keep=int(keep.sum().item()))
    proposed = hook(confidence, classes, valid.clone(), keep, counts)
    if proposed is None:
        proposed = keep
    require(type(proposed) is type(valid) and proposed.shape == valid.shape and proposed.device == valid.device
            and proposed.dtype == valid.dtype and not proposed.requires_grad, 'Invalid M2 mask')
    return proposed & valid
