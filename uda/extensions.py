"""Stateless opt-in contracts. The feature hook is registered on the baseline model."""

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
