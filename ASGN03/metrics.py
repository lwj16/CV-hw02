from __future__ import annotations

import torch


def batch_intersection_union(
    logits: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    predictions = logits.argmax(dim=1)
    intersections = torch.zeros(num_classes, device=logits.device)
    unions = torch.zeros(num_classes, device=logits.device)

    for class_index in range(num_classes):
        pred_mask = predictions == class_index
        target_mask = targets == class_index
        intersections[class_index] = torch.logical_and(pred_mask, target_mask).sum()
        unions[class_index] = torch.logical_or(pred_mask, target_mask).sum()

    return intersections, unions


def compute_mean_iou(intersections: torch.Tensor, unions: torch.Tensor) -> float:
    valid = unions > 0
    if not torch.any(valid):
        return 0.0
    iou = intersections[valid] / unions[valid].clamp_min(1.0)
    return iou.mean().item()


def pixel_accuracy(logits: torch.Tensor, targets: torch.Tensor) -> float:
    predictions = logits.argmax(dim=1)
    return (predictions == targets).float().mean().item()