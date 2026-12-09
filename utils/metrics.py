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
