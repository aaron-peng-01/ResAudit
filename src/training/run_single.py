#!/usr/bin/env python3
"""Single-run training pipeline: load data, train model, evaluate on test set."""

import os, json, time
import torch
import numpy as np
from src.config import PROJECT_ROOT, DEVICE, HP, RESULTS_DIR, CHECKPOINT_DIR
from src.dataset import ResAuditDataset, create_dataloaders, set_seed
from src.models import ResAuditGNN, GINBaseline
from training.loss import FocalLoss
from training.metrics import find_optimal_thresholds, find_optimal_biases, compute_metrics
from training.trainer import train_one_epoch, evaluate_model

try:
    from tqdm import tqdm
    TQDM_AVAILABLE = True
except ImportError:
    TQDM_AVAILABLE = False


def compute_class_weights(ds, all_data):
    n_total = len(all_data)
    n_classes = ds.num_classes
    weights = []
    for vi in range(n_classes):
        pos_count = max(int(sum(1 for d in all_data if d.y[vi] > 0)), 1)
        weights.append(n_total / (n_classes * pos_count))
    wt = torch.tensor(weights, dtype=torch.float)
    print(f"  Class weights: {[f'{w:.1f}' for w in weights]}")
    return wt


def _sanity_check(test_metrics, vuln_types):
    warnings = []
    for vt in vuln_types:
        f1 = test_metrics["per_class"][vt]["f1"]
        pos = test_metrics["per_class"][vt].get("positives", 0)
        if pos > 0 and f1 <= 0.02:
            warnings.append(f"[WARN] {vt}: F1={f1:.4f} with {pos} positives. Model fails on this class.")
    if warnings:
        print("\n  +- SANITY WARNINGS -----------------------------------")
        for w in warnings:
            print(f"  | {w}")
        print("  +----------------------------------------------------\n")
    else:
        print("\n  [OK] Sanity check passed -- metrics look reasonable.\n")


def single_run(model_name="resaudit", ablation="full", device=None, epochs=200,
               batch_size=128, num_workers=2, dropout=0.5, seed=95, lr=1e-3):
    """Single random 70/15/15 split, train, evaluate on test set."""
    if device is None:
        device = DEVICE

    hp = dict(HP)
    hp.update({
        "epochs": epochs, "batch_size": batch_size,
        "num_workers": num_workers, "dropout": dropout,
        "seed": seed, "learning_rate": lr,
    })

    print(f"\n{'='*60}")
    print(f"ResAudit Single Run")
    print(f"  Model:    {model_name}")
    print(f"  Ablation: {ablation}")
    print(f"  Device:   {device}")
    print(f"  Split:    {hp['train_ratio']:.0%}/{hp['val_ratio']:.0%}/"
          f"{1-hp['train_ratio']-hp['val_ratio']:.0%}")
    print(f"{'='*60}\n")

    set_seed(hp["seed"])

    ds = ResAuditDataset(exclude_classes=["R3", "R2"])
    num_classes = ds.num_classes
    vuln_types = ds.vuln_types

    train_data, val_data, test_data = ds.random_split(
        train_ratio=hp["train_ratio"], val_ratio=hp["val_ratio"], seed=hp["seed"])

    pos_weight = compute_class_weights(ds, train_data).to(device)
    experiment_id = f"{model_name}_{ablation}"

    if ablation == "no_plugin":
        for d in train_data + val_data + test_data:
            d.edge_index_causal = torch.zeros((2, 0), dtype=torch.long)

    train_loader, val_loader, test_loader = create_dataloaders(
        train_data, val_data, test_data,
        batch_size=hp["batch_size"],
        num_workers=min(hp["num_workers"], os.cpu_count() or 4))

    is_resaudit = (ablation != "no_dual") and (model_name == "resaudit")

    if ablation == "no_dual" or model_name == "gin_baseline":
        model = GINBaseline(
            in_dim=hp["in_dim"], hidden_dim=hp["hidden_dim"],
            out_dim=hp["out_dim"], num_classes=num_classes,
            num_layers=hp["num_layers"], dropout=hp["dropout"],
        ).to(device)
    else:
        model = ResAuditGNN(
            in_dim=hp["in_dim"], hidden_dim=hp["hidden_dim"],
            out_dim=hp["out_dim"], num_classes=num_classes,
            num_layers=hp["num_layers"], dropout=hp["dropout"],
        ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Params: {n_params:,} | is_resaudit: {is_resaudit}\n")

    optimizer = torch.optim.AdamW(model.parameters(), lr=hp["learning_rate"], weight_decay=hp["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=hp["lr_factor"], patience=hp["lr_patience"], min_lr=hp["lr_min"])
    criterion = FocalLoss(alpha=pos_weight, gamma=hp["focal_gamma"], label_smoothing=hp["label_smoothing"])
    scaler = torch.amp.GradScaler('cuda') if str(device).startswith("cuda") else None

    best_val_loss = float("inf")
    best_epoch, patience_counter = 0, 0
    train_losses, val_losses, gate_values = [], [], []
    epoch_times = []
    t_start_run = time.time()

    print(f"  Training started at {time.strftime('%H:%M:%S')}")
    print(f"  {'Epoch':>6s} | {'Train Loss':>10s} | {'Val Loss':>10s} | "
          f"{'Val MacroF1':>11s} | {'gate_avg':>8s} | {'LR':>9s} | {'Time':>8s}")
    print(f"  {'-'*6}--+-{'-'*10}--+-{'-'*10}--+-{'-'*11}--+-{'-'*8}--+-{'-'*9}--+-{'-'*8}")

    if TQDM_AVAILABLE:
        epoch_pbar = tqdm(total=hp["epochs"], desc="  Epoch", unit="ep",
                          bar_format="{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}] {postfix}")
    else:
        epoch_pbar = None

    for epoch in range(1, hp["epochs"] + 1):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, scaler, device,
                                     hp["grad_clip"], hp["reg_coef"], is_resaudit)
        train_losses.append(train_loss)

        val_metrics = evaluate_model(model, val_loader, criterion, device, vuln_types, is_resaudit, hp["reg_coef"])
        val_losses.append(val_metrics["loss"])
        scheduler.step(val_metrics["loss"])

        lr_now = optimizer.param_groups[0]["lr"]
        t_epoch = time.time() - t0
        epoch_times.append(t_epoch)

        gate_val = 0.0
        if is_resaudit:
            gates = torch.sigmoid(model.fusion.alpha).detach().cpu()
            gate_val = float(gates.mean().item())
            gate_values.append(gates.tolist())

        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            best_epoch = epoch
            patience_counter = 0
            torch.save(model.state_dict(), CHECKPOINT_DIR / f"{experiment_id}_best.pt")
        else:
            patience_counter += 1

        avg_t = np.mean(epoch_times[-3:]) if len(epoch_times) >= 3 else np.mean(epoch_times)
        eta = avg_t * (hp["epochs"] - epoch)
        if epoch_pbar is not None:
            epoch_pbar.update(1)
            epoch_pbar.set_postfix(loss=f"{train_loss:.3f}", val_f1=f"{val_metrics['macro_f1']:.3f}", best=best_epoch, ETA=f"{eta/60:.0f}m")
        if epoch % 5 == 0 or epoch == 1:
            gate_str = f"{gate_val:.3f}" if is_resaudit else "---"
            print(f"  {epoch:5d} | {train_loss:10.4f} | {val_metrics['loss']:10.4f} | "
                  f"{val_metrics['macro_f1']:11.4f} | {gate_str:>8s} | {lr_now:.2e} | {t_epoch:6.1f}s")

        if patience_counter >= hp["patience"]:
            print(f"  Early stop at epoch {epoch} (best: {best_epoch})")
            if epoch_pbar is not None: epoch_pbar.close()
            break

    if epoch_pbar is not None and not epoch_pbar.disable:
        epoch_pbar.close()

    t_total = time.time() - t_start_run
    avg_epoch_t = np.mean(epoch_times) if epoch_times else 0
    print(f"\n  -- Training finished --")
    print(f"  Total time: {t_total/60:.1f} min ({t_total:.1f}s)")
    print(f"  Avg epoch:  {avg_epoch_t:.1f}s")
    print(f"  Best epoch: {best_epoch}")

    print(f"\n  Tuning per-class decision thresholds on val set...")
    model.eval()
    val_all_logits, val_all_labels = [], []
    for batch in val_loader:
        batch = batch.to(device)
        logits_val, _ = model(batch)
        val_all_logits.append(logits_val)
        val_all_labels.append(batch.y.view(logits_val.shape))
    val_y_pred = torch.cat(val_all_logits, dim=0)
    val_y_true = torch.cat(val_all_labels, dim=0)
    per_class_thresholds = find_optimal_thresholds(val_y_true, val_y_pred, vuln_types)
    print(f"  Optimal thresholds: { {vt: f'{t:.2f}' for vt, t in per_class_thresholds.items()} }")
    per_class_biases = {}

    print(f"\n  Loading best model (epoch {best_epoch})...")
    model.load_state_dict(torch.load(CHECKPOINT_DIR / f"{experiment_id}_best.pt", weights_only=True))
    test_metrics = evaluate_model(model, test_loader, criterion, device, vuln_types, is_resaudit, hp["reg_coef"],
                                  thresholds=per_class_thresholds, biases=per_class_biases)

    print(f"\n  {'='*60}")
    print(f"  TEST RESULTS (with per-class tuned thresholds)")
    print(f"  {'='*60}")
    print(f"  Test Loss:        {test_metrics['loss']:10.4f}")
    print(f"  AUC-ROC (macro):   {test_metrics['auc_roc']:10.4f}")
    print(f"  Micro-F1:          {test_metrics['micro_f1']:10.4f}")
    print(f"  Macro-F1:          {test_metrics['macro_f1']:10.4f}")
    print(f"  Macro-Precision:   {test_metrics['macro_precision']:10.4f}")
    print(f"  Macro-Recall:      {test_metrics['macro_recall']:10.4f}")
    print(f"  {'-'*60}")
    print(f"  Per-class F1 / AUC / Threshold / Bias:")
    for vt in vuln_types:
        f1 = test_metrics["per_class"][vt]["f1"]
        auc = test_metrics["per_class"][vt]["auc"]
        pos = test_metrics["per_class"][vt].get("positives", "?")
        t = per_class_thresholds.get(vt, 0.5)
        b = per_class_biases.get(vt, 0.0)
        f1_str = f"{f1:.4f}" if isinstance(f1, float) and f1 >= 0 else "N/A"
        auc_str = f"{auc:.4f}" if isinstance(auc, float) and auc >= 0 else "N/A"
        print(f"    {vt}: F1={f1_str}  AUC={auc_str}  thresh={t:.2f}  bias={b:+.1f}  (pos={pos})")
    print(f"  {'='*60}")

    _sanity_check(test_metrics, vuln_types)

    result = {
        "experiment": experiment_id, "model": model_name, "ablation": ablation,
        "best_epoch": best_epoch, "n_params": n_params,
        "hyperparameters": hp, "training_time_s": t_total, "avg_epoch_time_s": avg_epoch_t,
        "test_metrics": {k: v for k, v in test_metrics.items() if k != "per_class"},
        "test_metrics_per_class": test_metrics["per_class"],
        "per_class_thresholds": per_class_thresholds, "per_class_biases": per_class_biases,
        "train_losses": train_losses, "val_losses": val_losses, "gate_values": gate_values,
    }
    result_path = RESULTS_DIR / f"{experiment_id}_result.json"
    with open(result_path, "w") as f:
        json.dump(result, f, indent=2, default=float)
    print(f"\n  Results saved -> {result_path}")
    return test_metrics, model
