# ResAudit

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6-red.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> Resource-Aware Smart Contract Vulnerability Detection via Causal Graph Neural Networks on Move

**ResAudit** detects vulnerabilities in Move smart contracts (Sui / Aptos / Starcoin) using a causal GNN with a novel Semantic Code Property Graph (S-CPG).

## Key Results

| Metric | ResAudit | GIN Baseline |
|--------|:--------:|:------------:|
| Macro-F1 | **0.396** | 0.396 |
| AUC-ROC | 0.833 | 0.836 |
| Convergence | **18 epochs** | 38 epochs |
| Interpretability | Per-class | None |

- Removing resource edges → **14.1% Macro-F1 drop**
- Source: [github.com/aaron-peng-01/ResAudit](https://github.com/aaron-peng-01/ResAudit)

## Quick Start

### 1. Install

```bash
pip install -r requirements.txt
```

### 2. Build Dataset & Annotate

```bash
cd scripts
python extract_functions.py
python build_s_cpg_dataset.py
python audit_vulnerabilities.py
```

### 3. Train

```bash
python run.py --model resaudit --epochs 200 --batch_size 128 --seed 95
```

### 4. Ablation & Baseline

```bash
python run.py --model gin_baseline --epochs 200 --batch_size 128 --seed 95
python run.py --model resaudit --ablation no_plugin --epochs 200 --batch_size 128 --seed 95
```

## Project Structure

```
ResAudit/
├── scripts/
│   ├── config.py              # Hyperparameters & paths
│   ├── run.py                 # CLI entry point
│   ├── models.py              # GINEncoder, GatedFusion, ResAuditGNN
│   ├── dataset.py             # Data loading & splitting
│   ├── build_s_cpg_dataset.py # S-CPG graph builder
│   ├── extract_functions.py   # Function boundary extraction
│   ├── audit_vulnerabilities.py # Vulnerability annotation engine
│   └── training/
│       ├── loss.py            # Focal Loss
│       ├── metrics.py         # Threshold tuning, AUC, F1
│       ├── trainer.py         # Train/eval loops
│       └── run_single.py      # Single-run pipeline
├── data/                      # Dataset artifacts
├── results/                   # Experiment results
├── checkpoints/               # Model checkpoints
├── dataset/                   # Raw Move source code
├── ResAudit_BCCA_2026.tex     # Paper (IEEE BCCA 2026)
├── README.md
├── LICENSE
└── requirements.txt
```

## Citation

```bibtex
@inproceedings{peng2026resaudit,
  title={ResAudit: Resource-Aware Smart Contract Vulnerability Detection
         via Causal Graph Neural Networks on Move},
  author={Peng, Tian},
  booktitle={Proc. IEEE BCCA},
  year={2026}
}
```

## License

MIT License.
