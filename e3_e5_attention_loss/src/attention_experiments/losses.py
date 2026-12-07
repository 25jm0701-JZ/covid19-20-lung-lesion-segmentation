import torch
from torch.nn import functional as F


def foreground_counts(probability, target):
    """Pool soft foreground counts over the batch and spatial dimensions."""
    probability, target = probability.float(), target.float()
    tp = (probability * target).sum()
    fn = ((1 - probability) * target).sum()
    fp = (probability * (1 - target)).sum()
    return tp, fn, fp


def segmentation_loss(logits, target, settings):
    if isinstance(logits, tuple):
        final, *side_outputs = logits
        weights = settings["auxiliary_weights"]
        loss = (1 - sum(weights)) * segmentation_loss(final, target, settings)
        for output, weight in zip(side_outputs, weights, strict=True):
            upsampled = F.interpolate(output.float(), size=target.shape[-2:],
                                      mode="bilinear", align_corners=False)
            loss = loss + weight * segmentation_loss(upsampled, target, settings)
        return loss
    logits, target = logits.float(), target.float()
    probability = logits.sigmoid()
    tp, fn, fp = foreground_counts(probability, target)
    smooth = settings["smooth"]
    if settings["name"] == "bce_dice":
        dice_loss = (fn + fp) / (2 * tp + fn + fp + smooth)
        bce = F.binary_cross_entropy_with_logits(logits, target)
        return 0.5 * (bce + dice_loss)
    if settings["name"] in ("focal_tversky", "focal_tversky_bce"):
        error = settings["fn_weight"] * fn + settings["fp_weight"] * fp
        one_minus_ti = error / (tp + error + smooth)
        exponent = 1 / settings["gamma"]
        # The positive branch avoids the singular x**(exponent-1) at x=0.
        positive_loss = one_minus_ti.clamp_min(torch.finfo(torch.float32).tiny).pow(exponent)
        focal = torch.where(one_minus_ti > 0, positive_loss, one_minus_ti)
        if settings["name"] == "focal_tversky":
            return focal
        weight = 1 + (settings["bce_positive_weight"] - 1) * target
        bce = F.binary_cross_entropy_with_logits(logits, target, weight=weight)
        fraction = settings["bce_fraction"]
        return (1 - fraction) * focal + fraction * bce
    raise ValueError(f"Unknown loss: {settings['name']}")
