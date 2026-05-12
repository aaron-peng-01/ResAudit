#!/usr/bin/env python3
"""
ResAudit Data Loader with Random Stratified Train/Val/Test Split
================================================================
Loads the S-CPG dataset from data/resaudit_dataset.pt and provides
random stratified splitting. ALL 7,377 graphs are used — functions
without audit labels are treated as negative samples (y = all zeros).

Split strategy (two options):
  1. group_kfold:   Group K-Fold — projects stay together, prevents leakage
  2. random_split:  Pure random 70/15/15 split — fastest, simplest

Project group extraction:
  Path: dataset/Aptos/koiz-contracts/sources/koiz_coin.move
  Group key: "Aptos/koiz-contracts" (first 3 segments for chain/project)
"""

import torch
import random
import numpy as np
from pathlib import Path
from typing import List, Tuple, Dict, Optional
from collections import defaultdict
from torch_geometric.loader import DataLoader
from torch_geometric.data import Data

# ── Configuration ──────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_PT = PROJECT_ROOT / "data" / "resaudit_dataset.pt"
BATCH_SIZE = 128
N_FOLDS = 5
NUM_WORKERS = 4  # Conservative for 32GB RAM (~19.2GB target)


# ── Group extraction ───────────────────────────────────────────────
def extract_project_group(file_path: str) -> str:
    """
    Extract project group key from file path.

    Examples:
        dataset/Aptos/koiz-contracts/sources/koiz_coin.move → "Aptos/koiz-contracts"
        dataset/Sui/wormhole/sources/vaa.move             → "Sui/wormhole"
    """
    parts = file_path.replace('\\', '/').split('/')
    # Parts: ['dataset', '{chain}', '{project}', ...]
    if len(parts) >= 3:
        return f"{parts[1]}/{parts[2]}"
    # Fallback: return whole path as group
    return file_path


# ── Dataset class ──────────────────────────────────────────────────
class ResAuditDataset:
    """
    Loads the saved S-CPG dataset and provides splitting utilities.

    Key design:
      - ALL 7,377 graphs are used (not just labeled ones)
      - Unlabeled graphs have y = zeros → treated as negative samples
      - Labeled graphs have y with 1s for matched vulnerability types

    Usage:
        ds = ResAuditDataset()
        train, val, test = ds.random_split(seed=42)
        # OR
        for train, val, test in ds.group_kfold(k=5, seed=42):
            ...
    """

    def __init__(self, pt_path: Optional[Path] = None, exclude_classes: Optional[List[str]] = None):
        self.pt_path = pt_path or DATASET_PT

        # Load dataset
        data_dict = torch.load(str(self.pt_path), weights_only=False)
        self.data_list: List[Data] = data_dict['data_list']
        self.stats: Dict = data_dict['stats']
        self.config: Dict = data_dict['config']
        self.vuln_types: List[str] = self.config['vuln_types']
        self.num_classes: int = self.config['num_classes']
        self.num_features: int = self.config['num_features']

        # ── Exclude specified classes (e.g., R3 with only 1 sample) ──
        self.excluded_indices: List[int] = []
        if exclude_classes:
            self.excluded_indices = [self.vuln_types.index(vt) for vt in exclude_classes if vt in self.vuln_types]
            # Filter y tensors and update vuln_types/num_classes
            for g in self.data_list:
                keep_mask = torch.ones(g.y.size(0), dtype=torch.bool)
                keep_mask[self.excluded_indices] = False
                g.y = g.y[keep_mask]
            # Update config
            self.vuln_types = [vt for i, vt in enumerate(self.vuln_types) if i not in self.excluded_indices]
            self.num_classes = len(self.vuln_types)
            self.config['vuln_types'] = self.vuln_types
            self.config['num_classes'] = self.num_classes

        # Build per-sample metadata
        total_labeled = sum(1 for g in self.data_list if g.y.sum() > 0)
        total_unlabeled = len(self.data_list) - total_labeled

        print(f"ResAuditDataset loaded: {len(self.data_list)} graphs "
              f"({total_labeled} labeled, {total_unlabeled} unlabeled → negatives)")

        # Build project grouping (for GroupKFold)
        self.groups: Dict[str, List[int]] = defaultdict(list)
        for i, g in enumerate(self.data_list):
            group_key = extract_project_group(g.file_path)
            self.groups[group_key].append(i)

        self.project_names = sorted(self.groups.keys())
        self.n_projects = len(self.project_names)

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        return self.data_list[idx]

    # ── Random Split (simple, fast) ───────────────────────────────
    def random_split(
        self,
        train_ratio: float = 0.70,
        val_ratio: float = 0.15,
        seed: int = 42,
    ) -> Tuple[List[Data], List[Data], List[Data]]:
        """
        Pure random shuffle → split into train/val/test.

        This is the simplest and fastest approach. All 7,377 graphs are
        randomly assigned to splits. No project-level grouping.

        Args:
            train_ratio: proportion for training (default 0.70)
            val_ratio:   proportion for validation (default 0.15)
                         test gets 1 - train_ratio - val_ratio (0.15)
            seed:        random seed for reproducibility

        Returns:
            (train_data, val_data, test_data) — lists of Data objects
        """
        assert train_ratio + val_ratio < 1.0, "ratios must sum to < 1.0"

        rng = random.Random(seed)
        indices = list(range(len(self.data_list)))
        rng.shuffle(indices)

        n_train = int(len(indices) * train_ratio)
        n_val = int(len(indices) * val_ratio)

        train_indices = indices[:n_train]
        val_indices = indices[n_train:n_train + n_val]
        test_indices = indices[n_train + n_val:]

        train_data = [self.data_list[i] for i in train_indices]
        val_data = [self.data_list[i] for i in val_indices]
        test_data = [self.data_list[i] for i in test_indices]

        # Print split statistics
        self._print_split_stats(train_data, val_data, test_data, "Random Split")

        return train_data, val_data, test_data

    # ── Group K-Fold (prevents data leakage between projects) ──────
    def group_kfold(
        self,
        k: int = N_FOLDS,
        seed: int = 42,
    ) -> List[Tuple[List[Data], List[Data], List[Data]]]:
        """
        Group K-Fold cross-validation.

        Strategy:
          1. Shuffle project list randomly (fixed seed)
          2. Assign projects to k folds via round-robin
          3. Each fold: test = one group of projects, train/val = rest
          4. From train/val, shuffle per-function indices randomly (80/20)

        Returns: List of (train_data, val_data, test_data) for each fold.
        """
        rng = random.Random(seed)
        projects = list(self.project_names)
        rng.shuffle(projects)

        # Assign projects to k folds (round-robin for balance)
        fold_projects: List[List[str]] = [[] for _ in range(k)]
        for i, proj in enumerate(projects):
            fold_projects[i % k].append(proj)

        splits = []
        for fi in range(k):
            test_projects = set(fold_projects[fi])
            train_val_projects = [p for p in projects if p not in test_projects]

            # Collect ALL indices (not just labeled ones)
            test_indices = []
            for proj in test_projects:
                test_indices.extend(self.groups[proj])

            train_val_indices = []
            for proj in train_val_projects:
                train_val_indices.extend(self.groups[proj])

            # Randomly shuffle per-function indices, then split 80/20
            rng.shuffle(train_val_indices)
            split_point = int(len(train_val_indices) * 0.8)
            train_indices = train_val_indices[:split_point]
            val_indices = train_val_indices[split_point:]

            train_data = [self.data_list[i] for i in train_indices]
            val_data = [self.data_list[i] for i in val_indices]
            test_data = [self.data_list[i] for i in test_indices]

            splits.append((train_data, val_data, test_data))

        return splits

    # ── Statistics helpers ──────────────────────────────────────────
    def _print_split_stats(
        self,
        train_data: List[Data],
        val_data: List[Data],
        test_data: List[Data],
        label: str = "Split",
    ):
        """Print summary of a train/val/test split."""
        def _counts(data):
            labeled = sum(1 for d in data if d.y.sum() > 0)
            total = len(data)
            per_class = {}
            for vi, vt in enumerate(self.vuln_types):
                pos = sum(1 for d in data if d.y[vi] > 0)
                per_class[vt] = pos
            return total, labeled, per_class

        t_total, t_labeled, t_pc = _counts(train_data)
        v_total, v_labeled, v_pc = _counts(val_data)
        ts_total, ts_labeled, ts_pc = _counts(test_data)

        print(f"\n{'='*55}")
        print(f"  {label}: train {t_total}({t_labeled}L) | "
              f"val {v_total}({v_labeled}L) | test {ts_total}({ts_labeled}L)")
        print(f"  Per-class positives:")
        for vt in self.vuln_types:
            print(f"    {vt}: train={t_pc[vt]:4d}  val={v_pc[vt]:3d}  test={ts_pc[vt]:3d}  "
                  f"(total={t_pc[vt]+v_pc[vt]+ts_pc[vt]})")
        print(f"{'='*55}")

    def summary(self) -> str:
        """Return dataset summary string."""
        total_labeled = sum(1 for g in self.data_list if g.y.sum() > 0)
        total_unlabeled = len(self.data_list) - total_labeled
        lines = [
            f"ResAudit Dataset Summary",
            f"{'='*50}",
            f"  Total graphs:          {len(self.data_list)}",
            f"  Labeled (pos):         {total_labeled}",
            f"  Unlabeled (neg):       {total_unlabeled}",
            f"  Projects:              {self.n_projects}",
            f"  Vuln types:            {self.vuln_types}",
            f"  Num classes:           {self.num_classes}",
            f"  Features per node:     {self.num_features}",
            f"  Avg nodes/graph:       {self.stats['total_nodes']/len(self.data_list):.1f}",
            f"  Label distribution:",
        ]
        for vt in self.vuln_types:
            count = self.stats['label_distribution'].get(vt, 0)
            lines.append(f"    {vt}: {count}")
        return '\n'.join(lines)


# ── Utility ─────────────────────────────────────────────────────────
def set_seed(seed: int = 42):
    """Fix random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def create_dataloaders(
    train_data: List[Data],
    val_data: List[Data],
    test_data: List[Data],
    batch_size: int = BATCH_SIZE,
    num_workers: int = NUM_WORKERS,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Create PyG DataLoaders for train/val/test."""
    train_loader = DataLoader(
        train_data, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True, drop_last=False,
    )
    val_loader = DataLoader(
        val_data, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )
    test_loader = DataLoader(
        test_data, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )
    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    ds = ResAuditDataset()
    print(ds.summary())

    # Demo: random split
    train, val, test = ds.random_split(seed=42)

    # Demo: group k-fold
    print(f"\n{'='*55}")
    print(f"  Group K-Fold Splits (k={N_FOLDS})")
    folds = ds.group_kfold(k=N_FOLDS, seed=42)
    for fi, (tr, va, te) in enumerate(folds):
        tr_l = sum(1 for d in tr if d.y.sum() > 0)
        va_l = sum(1 for d in va if d.y.sum() > 0)
        te_l = sum(1 for d in te if d.y.sum() > 0)
        print(f"  Fold {fi+1}: train={len(tr)}({tr_l}L) "
              f"val={len(va)}({va_l}L) test={len(te)}({te_l}L)")
