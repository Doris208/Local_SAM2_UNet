class BinaryConfusion:
    """Dataset-level pixel counts from already binarized predictions and targets."""

    def __init__(self):
        self.tp = self.fp = self.fn = self.tn = 0

    def update(self, prediction, target):
        if prediction.shape != target.shape:
            raise ValueError(f'Prediction shape {prediction.shape} differs from GT shape {target.shape}')
        tp = int((prediction & target).sum())
        predicted_fg = int(prediction.sum())
        target_fg = int(target.sum())
        self.tp += tp
        self.fp += predicted_fg - tp
        self.fn += target_fg - tp
        self.tn += prediction.size - predicted_fg - target_fg + tp

    def compute(self):
        def ratio(numerator, denominator):
            return numerator / denominator if denominator else 0.0

        tp, fp, fn, tn = self.tp, self.fp, self.fn, self.tn
        fg_union = tp + fp + fn
        bg_union = tn + fp + fn
        fg_iou = ratio(tp, fg_union)
        bg_iou = ratio(tn, bg_union)
        # A class absent in both prediction and GT has no IoU contribution to mIoU.
        return {
            'val_fg_iou': fg_iou,
            'val_fg_dice': ratio(2 * tp, 2 * tp + fp + fn),
            'val_precision': ratio(tp, tp + fp),
            'val_recall': ratio(tp, tp + fn),
            'val_miou_2class': ratio(fg_iou + bg_iou, int(fg_union > 0) + int(bg_union > 0)),
        }


class MulticlassConfusion:
    """Integer counts indexed by [true class, predicted class]."""

    def __init__(self, num_classes, ignore_index, device='cpu'):
        import torch
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.matrix = torch.zeros((num_classes, num_classes), dtype=torch.int64, device=device)

    def update(self, prediction, target, *, check_ids=True):
        import torch
        prediction, target = torch.as_tensor(prediction), torch.as_tensor(target)
        if prediction.shape != target.shape:
            raise ValueError(f'Prediction/target shape mismatch: {prediction.shape}, {target.shape}')
        for values in (prediction, target):
            if values.is_floating_point() or values.is_complex() or values.dtype == torch.bool:
                raise ValueError('Confusion matrix requires integer class IDs')
        count = self.num_classes
        valid = target != self.ignore_index
        target, prediction = target[valid].long(), prediction[valid].long()
        if check_ids and ((target < 0) | (target >= count) | (prediction < 0) | (prediction >= count)).any().item():
            raise ValueError('Confusion matrix received an illegal class ID at a valid pixel')
        ids = count * target + prediction
        self.matrix += torch.bincount(ids, minlength=count ** 2).reshape(count, count)

    def compute(self):
        return self.from_counts(self.matrix.cpu().tolist())

    @staticmethod
    def from_counts(matrix):
        """Also used for CPU-only audits of exported counts, without importing torch."""
        correct = [row[i] for i, row in enumerate(matrix)]
        support = list(map(sum, matrix))
        predicted = list(map(sum, zip(*matrix)))

        def ratio(numerator, denominator):
            return numerator / denominator if denominator else None

        def mean(values):
            defined = [value for value in values if value is not None]
            return ratio(sum(defined), len(defined))

        per_class = [dict(class_id=i, support_pixels=actual, iou=ratio(tp, actual + pred - tp),
                          f1=ratio(2 * tp, actual + pred), precision=ratio(tp, pred), recall=ratio(tp, actual))
                     for i, (tp, actual, pred) in enumerate(zip(correct, support, predicted))]
        valid_pixels = sum(support)
        oa = ratio(sum(correct), valid_pixels)
        return {'OA': oa, 'aAcc': oa, 'valid_pixels': valid_pixels,
                'mIoU': mean(row['iou'] for row in per_class), 'mF1': mean(row['f1'] for row in per_class),
                'mAcc': mean(row['recall'] for row in per_class),
                'mPrecision': mean(row['precision'] for row in per_class),
                'per_class': per_class, 'confusion_matrix': matrix}
