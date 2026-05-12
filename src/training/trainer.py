#!/usr/bin/env python3
"""Training loops: single epoch, evaluation, full training orchestration."""

import os, json, time
import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional
from torch_geometric.loader import DataLoader
from torch.cuda.amp import autocast, GradScaler

from training.metrics import compute_metrics

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"

try:
    from tqdm import tqdm
    TQDM_AVAILABLE = True
except ImportError:
    TQDM_AVAILABLE = False


def _autocast_ctx():
    try:
        return torch.amp.autocast('cuda')
    except Exception:
        return autocast()


def _get_scaler():
    try:
        return torch.amp.GradScaler('cuda')
    except Exception:
        return GradScaler()


def train_one_epoch(
    model: nn.Module, loader: DataLoader, optimizer: torch.optim.Optimizer,
    criterion: nn.Module, scaler: Optional, device: torch.device,
    grad_clip: float = 1.0, reg_coef: float = 0.0,
    is_resaudit: bool = True,
) -> float:
    """Train single epoch. Returns average loss."""
    model.train()
    total_loss, n_batches = 0.0, 0

    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()

        if scaler:
            with _autocast_ctx():
                logits, _extra = model(batch)
                batch_y = batch.y.view(logits.shape)
                loss = criterion(logits, batch_y)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            logits, _extra = model(batch)
            batch_y = batch.y.view(logits.shape)
            loss = criterion(logits, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        total_loss += loss.item()
        n_batches += 1

    return total_loss / max(n_batches, 1)


@torch.no_grad()
def evaluate_model(
    model: nn.Module, loader: DataLoader, criterion: nn.Module,
    device: torch.device, vuln_types: List[str],
    is_resaudit: bool = True, reg_coef: float = 0.0,
    thresholds: Optional[Dict[str, float]] = None,
    biases: Optional[Dict[str, float]] = None,
) -> Dict:
    """Evaluate model on a loader. Returns metrics dict."""
    model.eval()
    total_loss, n_batches = 0.0, 0
    all_logits, all_labels = [], []

    for batch in loader:
        batch = batch.to(device)
        logits, _extra = model(batch)
        batch_y = batch.y.view(logits.shape)
        loss = criterion(logits, batch_y)
        total_loss += loss.item()
        n_batches += 1
        all_logits.append(logits)
        all_labels.append(batch_y)

    y_pred = torch.cat(all_logits, dim=0)
    y_true = torch.cat(all_labels, dim=0)
    metrics = compute_metrics(y_true, y_pred, vuln_types, thresholds=thresholds, biases=biases)
    metrics["loss"] = total_loss / max(n_batches, 1)
    return metrics
