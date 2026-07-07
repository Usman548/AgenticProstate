"""Segmentation metrics."""

import torch


def dice_score(pred: torch.Tensor, target: torch.Tensor, num_classes: int, include_background: bool = False) -> dict[str, float]:
    """Compute mean Dice per class. pred/target shape: [B, D, H, W] with class indices."""
    scores: dict[str, float] = {}
    start = 0 if include_background else 1
    valid_scores = []

    for class_idx in range(start, num_classes):
        pred_mask = pred == class_idx
        target_mask = target == class_idx
        intersection = (pred_mask & target_mask).sum().float()
        union = pred_mask.sum().float() + target_mask.sum().float()
        dice = ((2.0 * intersection + 1e-5) / (union + 1e-5)).item()
        scores[f"class_{class_idx}"] = dice
        valid_scores.append(dice)

    scores["mean"] = sum(valid_scores) / max(len(valid_scores), 1)
    return scores
