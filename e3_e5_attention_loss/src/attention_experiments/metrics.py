import torch


def binary_scores(tp, fp, fn):
    def ratio(num, den, empty=0.0):
        return float(num / den) if den else empty

    return {
        "dice": ratio(2 * tp, 2 * tp + fp + fn, 1.0),
        "iou": ratio(tp, tp + fp + fn, 1.0),
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
    }


class ThresholdCounts:
    def __init__(self, thresholds, device):
        self.thresholds = thresholds
        self.cutoffs = torch.tensor(thresholds, device=device, dtype=torch.float32)[:, None]
        self.tp = torch.zeros(len(thresholds), device=device, dtype=torch.int64)
        self.predicted = torch.zeros_like(self.tp)
        self.observed = torch.zeros((), device=device, dtype=torch.int64)

    def update(self, probability, target):
        predicted = probability.reshape(1, -1) > self.cutoffs
        target = target.reshape(1, -1).bool()
        self.tp += (predicted & target).sum(dim=1, dtype=torch.int32)
        self.predicted += predicted.sum(dim=1, dtype=torch.int32)
        self.observed += target.sum(dtype=torch.int32)

    def scores(self):
        observed = self.observed.item()
        return [
            {"threshold": threshold, **binary_scores(tp, pred - tp, observed - tp)}
            for threshold, tp, pred in zip(
                self.thresholds, self.tp.tolist(), self.predicted.tolist()
            )
        ]
