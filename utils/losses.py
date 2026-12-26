"""Three-head cross-entropy with effective pixel counts as the denominator."""

import torch
import torch.nn.functional as F


HEADS = ('main', 'aux1', 'aux2')
LOSS_FIELDS = ('loss', *(f'loss_{head}' for head in HEADS))


class DeepSupervisionCE:
    def __init__(self, num_classes, ignore_index, weights):
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.weights = tuple(weights)

    def sums(self, outputs, target):
        if target.ndim != 3 or target.dtype != torch.long:
            raise ValueError('Expected a BHW torch.long class target')
        shape = (target.shape[0], self.num_classes, *target.shape[-2:])
        if len(outputs) != len(HEADS) or any(out.shape != shape or not out.is_floating_point() for out in outputs):
            raise ValueError(f'Expected {len(HEADS)} floating-point logits of shape {shape}')
        # Sum in FP32 even when inference returned half-precision logits.
        if target.is_cuda and torch.are_deterministic_algorithms_enabled():
            # CUDA NLLLoss2d with reduction='sum' uses unordered atomic adds.
            # Keep the same valid-pixel denominator and reduce the FP32 map separately.
            return torch.stack([F.cross_entropy(out.float(), target, ignore_index=self.ignore_index,
                                                reduction='none').sum() for out in outputs])
        return torch.stack([F.cross_entropy(out.float(), target, ignore_index=self.ignore_index, reduction='sum')
                            for out in outputs])

    def objective(self, sums, valid_pixels):
        return sum(value * weight for value, weight in zip(sums.unbind(), self.weights)) / max(valid_pixels, 1)

    def means(self, sums, valid_pixels):
        if not valid_pixels:
            return dict.fromkeys(LOSS_FIELDS)
        parts = (sums / valid_pixels).tolist()
        total = sum(value * weight for value, weight in zip(parts, self.weights))
        return dict(zip(LOSS_FIELDS, (total, *parts)))


class PixelLossTotals:
    def __init__(self, criterion, device):
        self.criterion = criterion
        self.sums = torch.zeros(len(HEADS), dtype=torch.float64, device=device)
        self.valid_pixels = 0

    def update(self, sums, valid_pixels):
        if valid_pixels:
            self.sums += sums.detach().to(dtype=self.sums.dtype)
            self.valid_pixels += valid_pixels

    def compute(self):
        return self.criterion.means(self.sums.cpu(), self.valid_pixels)
