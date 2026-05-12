#!/usr/bin/env python3
"""Focal Loss for multi-label classification with severe class imbalance."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class FocalLoss(nn.Module):
    """
    Multi-label Focal Loss with optional label smoothing.

    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)

    Where:
        gamma: focusing parameter - higher = more focus on hard examples
        alpha: per-class balancing weight tensor [num_classes]
        label_smoothing: soften targets from {0,1} to {eps, 1-eps}
    """

    def __init__(self, alpha: Optional[torch.Tensor] = None, gamma: float = 2.0,
                 label_smoothing: float = 0.0, reduction: str = "mean"):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.label_smoothing = label_smoothing
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if self.label_smoothing > 0:
            targets = targets * (1 - self.label_smoothing) + 0.5 * self.label_smoothing

        bce_loss = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")

        p_t = torch.sigmoid(logits)
        p_t = targets * p_t + (1 - targets) * (1 - p_t)
        focal_weight = (1 - p_t) ** self.gamma

        if self.alpha is not None:
            alpha_factor = targets * self.alpha.view(1, -1) + (1 - targets)
        else:
            alpha_factor = 1.0

        loss = alpha_factor * focal_weight * bce_loss

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss
