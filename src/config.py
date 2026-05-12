#!/usr/bin/env python3
"""ResAudit configuration: hyperparameters, paths, device settings."""

import torch
from pathlib import Path

# Project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent  # src/ is inside scripts/, parent.parent = project root

# Directory paths
RESULTS_DIR = PROJECT_ROOT / "results"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

# Device
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Hyperparameters
HP = {
    "in_dim": 8,
    "hidden_dim": 128,
    "out_dim": 256,
    "num_classes": 4,
    "num_layers": 3,
    "dropout": 0.5,
    "learning_rate": 1e-3,
    "weight_decay": 5e-4,
    "batch_size": 128,
    "epochs": 200,
    "patience": 25,
    "grad_clip": 1.0,
    "num_workers": 4,
    "reg_coef": 0.0,
    "train_ratio": 0.70,
    "val_ratio": 0.15,
    "seed": 95,
    "focal_gamma": 2.0,
    "focal_alpha": None,
    "label_smoothing": 0.05,
    "lr_factor": 0.5,
    "lr_patience": 10,
    "lr_min": 1e-6,
}
