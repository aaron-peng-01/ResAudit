#!/usr/bin/env python3
"""Evaluation metrics: per-class thresholds, bias calibration, macro/micro F1, AUC-ROC."""

import torch
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Optional
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score


@torch.no_grad()
def find_optimal_thresholds(
    y_true: torch.Tensor,
    y_pred: torch.Tensor,
    vuln_types: List[str],
) -> Dict[str, float]:
    """
    Find per-class optimal decision thresholds that maximize F1 on validation set.
    Searches thresholds in [0.05, 0.95] with step 0.05 per class.
    """
    y_true_np = y_true.cpu().numpy()
    y_prob = torch.sigmoid(y_pred).cpu().numpy()
    thresholds = {}
    for i, vt in enumerate(vuln_types):
        if y_true_np[:, i].sum() == 0:
            thresholds[vt] = 0.5
            continue
        best_t, best_f1 = 0.5, 0.0
        for t in np.arange(0.05, 1.0, 0.05):
            y_pred_bin = (y_prob[:, i] >= t).astype(float)
            f1 = f1_score(y_true_np[:, i], y_pred_bin, zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_t = t
        thresholds[vt] = float(best_t)
    return thresholds


@torch.no_grad()
def find_optimal_biases(
    y_true: torch.Tensor,
    y_pred: torch.Tensor,
    vuln_types: List[str],
) -> Dict[str, float]:
    """
    Find per-class logit biases that calibrate sigmoid outputs.
    Searches biases in [-2.0, 2.0] with step 0.1 per class.
    Skips classes with < 10 positive samples.
    """
    y_true_np = y_true.cpu().numpy()
    y_logits = y_pred.cpu().numpy()
    biases = {}
    for i, vt in enumerate(vuln_types):
        if y_true_np[:, i].sum() < 10:
            biases[vt] = 0.0
            continue
        best_b, best_f1 = 0.0, 0.0
        for b in np.arange(-2.0, 2.1, 0.1):
            adjusted = y_logits[:, i] + b
            y_prob = torch.sigmoid(torch.tensor(adjusted)).numpy()
            y_pred_bin = (y_prob >= 0.5).astype(float)
            f1 = f1_score(y_true_np[:, i], y_pred_bin, zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_b = float(b)
        biases[vt] = best_b
    return biases


@torch.no_grad()
def compute_metrics(
    y_true: torch.Tensor,
    y_pred: torch.Tensor,
    vuln_types: List[str],
    thresholds: Optional[Dict[str, float]] = None,
    biases: Optional[Dict[str, float]] = None,
) -> Dict:
    """Compute per-class and macro metrics from logits and labels."""
    y_pred_adj = y_pred.clone()
    if biases:
        for i, vt in enumerate(vuln_types):
            b = biases.get(vt, 0.0)
            if abs(b) > 1e-8:
                y_pred_adj[:, i] = y_pred_adj[:, i] + b

    y_true_np = y_true.cpu().numpy()
    y_prob = torch.sigmoid(y_pred_adj).cpu().numpy()

    y_pred_bin = np.zeros_like(y_prob)
    for i, vt in enumerate(vuln_types):
        t = thresholds.get(vt, 0.5) if thresholds else 0.5
        y_pred_bin[:, i] = (y_prob[:, i] >= t).astype(float)

    metrics = {"per_class": {}}

    valid_aucs = []
    for i in range(y_true_np.shape[1]):
        if y_true_np[:, i].sum() > 0 and (y_true_np[:, i].min() < y_true_np[:, i].max()):
            try:
                valid_aucs.append(float(roc_auc_score(y_true_np[:, i], y_prob[:, i])))
            except ValueError:
                pass
    metrics["auc_roc"] = float(np.mean(valid_aucs)) if valid_aucs else 0.5

    metrics["micro_f1"] = float(f1_score(y_true_np, y_pred_bin, average="micro"))
    metrics["macro_f1"] = float(f1_score(y_true_np, y_pred_bin, average="macro", zero_division=0))
    metrics["macro_precision"] = float(precision_score(y_true_np, y_pred_bin, average="macro", zero_division=0))
    metrics["macro_recall"] = float(recall_score(y_true_np, y_pred_bin, average="macro", zero_division=0))

    for i, vt in enumerate(vuln_types):
        cm = {}
        if y_true_np[:, i].sum() == 0:
            cm = {"f1": -1.0, "precision": -1.0, "recall": -1.0, "auc": -1.0, "positives": 0}
        else:
            cm["f1"] = float(f1_score(y_true_np[:, i], y_pred_bin[:, i], zero_division=0))
            cm["precision"] = float(precision_score(y_true_np[:, i], y_pred_bin[:, i], zero_division=0))
            cm["recall"] = float(recall_score(y_true_np[:, i], y_pred_bin[:, i], zero_division=0))
            try:
                cm["auc"] = float(roc_auc_score(y_true_np[:, i], y_prob[:, i]))
            except ValueError:
                cm["auc"] = 0.5
            cm["positives"] = int(y_true_np[:, i].sum())
        metrics["per_class"][vt] = cm

    return metrics
