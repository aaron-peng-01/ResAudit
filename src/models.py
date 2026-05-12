#!/usr/bin/env python3
"""
ResAudit Models (v8)
====================
Core GNN architectures for Move vulnerability detection.

Models:
  GINEncoder      — 3-layer GIN with residual connections
  GatedFusion     — Per-class gated fusion: α⊙TE + (1−α)⊙NIE (NO regularization)
  ResAuditGNN     — Dual-branch GNN with INDEPENDENT encoders + gated fusion
  GINBaseline     — Standard GIN (baseline comparison)

v8 Design:
  - Two SEPARATE GINEncoders (causal vs spurious) — learn truly different reprs
  - Per-class α gate via sigmoid (5-dim) — each class freely chooses causal/spurious ratio
  - ZERO regularization on α — no λ penalty, no locking, model learns optimal fusion
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GINConv, global_mean_pool, global_max_pool
from torch_geometric.data import Data, Batch


# ══════════════════════════════════════════════════════════════════════
# GIN Encoder
# ══════════════════════════════════════════════════════════════════════

class GINEncoder(nn.Module):
    """
    3-layer GIN with residual connections, LayerNorm, and Dropout.

    v8: Used as TWO independent instances — one for causal edges, one for spurious.
        This ensures the two branches learn genuinely different representations.
    """

    def __init__(self, in_dim=8, hidden_dim=64, out_dim=128,
                 num_layers=3, dropout=0.3):
        super().__init__()
        self.num_layers = num_layers
        self.dropout = dropout

        # Input projection for residual dimension matching
        self.input_proj = nn.Linear(in_dim, hidden_dim) if in_dim != hidden_dim else nn.Identity()

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()

        for i in range(num_layers):
            in_ch = in_dim if i == 0 else hidden_dim
            mid_ch = hidden_dim
            out_ch = out_dim if i == num_layers - 1 else hidden_dim

            self.convs.append(
                GINConv(nn.Sequential(
                    nn.Linear(in_ch, mid_ch),
                    nn.ReLU(),
                    nn.Linear(mid_ch, out_ch),
                ))
            )
            self.norms.append(nn.LayerNorm(out_ch))

    def forward(self, x, edge_index):
        """
        Args:
            x:           [n, in_dim]  node features
            edge_index:  [2, E]       edge index tensor (can be empty [2,0])
        Returns:
            x:           [n, out_dim] node embeddings
        """
        for i, (conv, norm) in enumerate(zip(self.convs, self.norms)):
            identity = x
            if edge_index.shape[1] > 0:
                x = conv(x, edge_index)
            else:
                x = conv(x, torch.zeros((2, 0), dtype=torch.long, device=x.device))
            x = norm(x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)

            # Residual connection (when shapes match)
            if i > 0 and x.shape[-1] == identity.shape[-1]:
                x = x + identity

        return x  # [n, out_dim]


# ══════════════════════════════════════════════════════════════════════
# Pooling Functions (Batch-Aware)
# ══════════════════════════════════════════════════════════════════════

def causal_pool(h, edge_index_causal, batch):
    """
    Resource-aware causal pooling for batched graphs (vectorized).

    Args:
        h:                  [N_total, out_dim]   node embeddings from causal branch
        edge_index_causal:  [2, E_c_total]       causal edge index (batched)
        batch:              [N_total]             batch indices (0..B-1)
    Returns:
        pooled:             [B, 3*out_dim]        stacked [causal_mean;global_mean;global_max]
    """
    out_dim = h.size(-1)
    B = int(batch.max().item()) + 1

    # Global mean/max per graph
    g_mean = global_mean_pool(h, batch)  # [B, out_dim]
    g_max = global_max_pool(h, batch)    # [B, out_dim]

    if edge_index_causal.shape[1] == 0:
        c_mean = g_mean
    else:
        # Vectorized: scatter sum of h at causal nodes, divide by scatter count
        causal_idx = torch.unique(edge_index_causal.view(-1))
        n_total = h.size(0)
        causal_idx = causal_idx[causal_idx < n_total]

        if causal_idx.numel() == 0:
            c_mean = g_mean
        else:
            causal_batch = batch[causal_idx]              # [num_causal_nodes]
            causal_h = h[causal_idx]                      # [num_causal_nodes, out_dim]
            c_sum = torch.zeros(B, out_dim, device=h.device, dtype=h.dtype)
            c_cnt = torch.zeros(B, out_dim, device=h.device, dtype=h.dtype)
            c_sum.scatter_add_(0, causal_batch.unsqueeze(-1).expand(-1, out_dim), causal_h)
            c_cnt.scatter_add_(0, causal_batch.unsqueeze(-1).expand(-1, out_dim),
                               torch.ones_like(causal_h))
            no_causal_mask = (c_cnt[:, 0] == 0)
            c_cnt.clamp_min_(1.0)
            c_mean = c_sum / c_cnt
            c_mean[no_causal_mask] = g_mean[no_causal_mask]

    return torch.cat([c_mean, g_mean, g_max], dim=-1)  # [B, 3*out_dim]


def global_pool(h, batch):
    """
    Standard global mean + max pooling for batched graphs.

    Args:
        h:     [N_total, out_dim]  node embeddings
        batch: [N_total]           batch indices
    Returns:
        pooled: [B, 2*out_dim]     [global_mean ; global_max]
    """
    g_mean = global_mean_pool(h, batch)  # [B, out_dim]
    g_max = global_max_pool(h, batch)    # [B, out_dim]
    return torch.cat([g_mean, g_max], dim=-1)  # [B, 2*out_dim]


# ══════════════════════════════════════════════════════════════════════
# Gated Fusion Layer (v8 — replaces CausalIntervention)
# ══════════════════════════════════════════════════════════════════════

class GatedFusion(nn.Module):
    """
    v8: Per-class gated fusion — NO regularization, fully learnable.

    output = σ(α) ⊙ TE + (1 − σ(α)) ⊙ NIE

    - α: learnable per-class parameter [num_classes], initialized to 0 (→ 0.5 after sigmoid)
    - σ(α): clamped to [0,1] via sigmoid — each class freely chooses causal/spurious ratio
    - ZERO penalty on α — model finds optimal fusion naturally through task loss

    Key insight: global λ was the root cause of ResAudit≈GIN.
                 Per-class gates let R1 use 80% causal, R7 use 40% causal, etc.
    """

    def __init__(self, causal_dim=768, spurious_dim=512, num_classes=5, dropout=0.5):
        super().__init__()
        self.num_classes = num_classes

        # MLP_causal: produces Total Effect logits
        self.mlp_causal = nn.Sequential(
            nn.Linear(causal_dim, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )
        # MLP_spurious: produces Natural Indirect Effect logits
        self.mlp_spurious = nn.Sequential(
            nn.Linear(spurious_dim, 192),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(192, num_classes),
        )
        # Per-class learnable gate: α ∈ ℝ, gated via sigmoid → [0,1]
        self.alpha = nn.Parameter(torch.zeros(num_classes))

    def forward(self, h_causal, h_spurious):
        """
        Args:
            h_causal:   [B, causal_dim]   causal branch pooled features
            h_spurious: [B, spurious_dim] spurious branch pooled features
        Returns:
            logits: [B, num_classes]  fused logits
            gates:  [num_classes]     current α_gate = sigmoid(α) per class
        """
        te = self.mlp_causal(h_causal)                      # [B, num_classes]
        nie = self.mlp_spurious(h_spurious)                 # [B, num_classes]
        gates = torch.sigmoid(self.alpha)                   # [num_classes], ∈ (0,1)
        logits = gates.unsqueeze(0) * te + (1 - gates.unsqueeze(0)) * nie
        return logits, gates


# ══════════════════════════════════════════════════════════════════════
# ResAuditGNN — Core Model (v8)
# ══════════════════════════════════════════════════════════════════════

class ResAuditGNN(nn.Module):
    """
    v8: Dual-branch GNN with INDEPENDENT encoders + per-class gated fusion.

    Forward path:
      1. SEPARATE GINEncoders process causal and spurious edge sets
         (different weights → learn truly different representations)
      2. CausalPool extracts resource-aware graph representation
      3. GlobalPool extracts standard graph representation
      4. GatedFusion: α⊙TE + (1−α)⊙NIE per class (ZERO regularization)

    Args:
        in_dim:      node feature dimension (default 8)
        hidden_dim:  GIN hidden dimension
        out_dim:     GIN output dimension (node embedding size)
        num_classes: number of vulnerability types (default 5)
        num_layers:  GIN convolution layers
        dropout:     dropout rate
    """

    def __init__(self, in_dim=8, hidden_dim=128, out_dim=256, num_classes=4,
                 num_layers=3, dropout=0.5):
        super().__init__()
        self.out_dim = out_dim

        # v8: TWO independent encoders — learn different representations
        self.encoder_causal = GINEncoder(in_dim, hidden_dim, out_dim,
                                         num_layers, dropout)
        self.encoder_spurious = GINEncoder(in_dim, hidden_dim, out_dim,
                                           num_layers, dropout)

        # v8: Per-class gated fusion (replaces CausalIntervention)
        self.fusion = GatedFusion(
            causal_dim=out_dim * 3,    # 3*256 = 768
            spurious_dim=out_dim * 2,  # 2*256 = 512
            num_classes=num_classes,
            dropout=dropout,
        )

    def forward(self, data):
        """
        Args:
            data: PyG Batch object with .x, .edge_index_causal,
                  .edge_index_spurious, .batch, .y
        Returns:
            logits: [B, num_classes]  fused logits
            gates:  [num_classes]     current α_gate values (for logging)
        """
        x = data.x
        ec = data.edge_index_causal
        es = data.edge_index_spurious
        batch = data.batch

        # v8: INDEPENDENT encoders — learn truly different node representations
        h_causal = self.encoder_causal(x, ec)        # [N_total, out_dim]
        h_spurious = self.encoder_spurious(x, es)    # [N_total, out_dim]

        # Batch-aware pooling
        hc_pool = causal_pool(h_causal, ec, batch)    # [B, 3*out_dim]
        hs_pool = global_pool(h_spurious, batch)      # [B, 2*out_dim]

        # Per-class gated fusion
        logits, gates = self.fusion(hc_pool, hs_pool)
        return logits, gates


# ══════════════════════════════════════════════════════════════════════
# GINBaseline — Comparison Model
# ══════════════════════════════════════════════════════════════════════

class GINBaseline(nn.Module):
    """
    Standard GIN baseline using merged edge_index (traditional S-CPG).

    Purpose: demonstrate the value of causal/spurious separation.
    """

    def __init__(self, in_dim=8, hidden_dim=128, out_dim=256, num_classes=4,
                 num_layers=3, dropout=0.5):
        super().__init__()
        self.encoder = GINEncoder(in_dim, hidden_dim, out_dim,
                                  num_layers, dropout)
        self.classifier = nn.Sequential(
            nn.Linear(out_dim * 2, 192),   # global mean + max (expanded v2)
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(192, num_classes),
        )

    def forward(self, data):
        """
        Args:
            data: PyG Batch object with .x, .edge_index, .batch
        Returns:
            logits: [B, num_classes]  prediction logits
            None:   placeholder for gates (not applicable)
        """
        h = self.encoder(data.x, data.edge_index)
        pooled = torch.cat([
            global_mean_pool(h, data.batch),
            global_max_pool(h, data.batch),
        ], dim=-1)  # [B, 2*out_dim]
        logits = self.classifier(pooled)
        return logits, None
