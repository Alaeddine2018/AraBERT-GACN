# AraBERT-GACN: Gloss-Aware Cross-Attention Network for Arabic Word Sense Disambiguation

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-ee4c2c.svg)](https://pytorch.org/)

## Overview

This repository contains the implementation code for the paper:

> **AraBERT-GACN: A Gloss-Aware Cross-Attention Network with Contrastive Learning for Arabic Word Sense Disambiguation**
>
> Mohammed Alaeddine ABDERRAHIM
>
> Laboratoire de Traitement Automatique de la Langue Arabe (LTALA), Université Abou Bekr Belkaïd, Tlemcen, Algeria

AraBERT-GACN achieves **93.51% accuracy** (mean over 5 seeds) on the [SALMA](https://sina.birzeit.edu/salma/) corpus, surpassing the ArabicNLU 2024 shared task best result (77.8%) by **+15.71 percentage points**.

## Architecture

<p align="center">
  <img src="figures/fig1_architecture.png" width="700" alt="AraBERT-GACN Architecture"/>
</p>

The model combines:
- **Dual AraBERT encoder** (shared backbone) for context and candidate glosses
- **Multi-head gloss-aware cross-attention** (8 heads)
- **Multi-scale CNN** (kernels 2, 3, 5; 128 filters each)
- **BiLSTM** (hidden 256, bidirectional)
- **Joint cross-entropy + supervised contrastive loss** (λ=0.1, τ=0.1)
- Feature fusion: `[CNN ; BiLSTM ; CLS]` → 1664-dim → scoring head


## Repository Structure

```
AraBERT-GACN/
├── README.md                 # This file
├── requirements.txt          # Python dependencies
├── code/                     # Python source code
│   ├── model.py              # AraBERT-GACN model architecture
│   ├── dataset.py            # Dataset and data loading utilities
│   ├── train.py              # Training script (CLI)
│   ├── convert_salma.py      # SALMA corpus → JSONL converter
│   ├── augment_data.py       # Data augmentation (synonym replacement, etc.)
│   ├── baselines.py          # Baseline models training
│   ├── analyze.py            # Error analysis utilities
│   └── prepare_data.py       # Data preparation pipeline
├── notebooks/                # Kaggle notebooks (ready to run)
│   ├── 01_GACN_main_Kaggle.ipynb           # Main GACN training (with/without aug)
│   ├── 02_GACN_seeds_ablations_Kaggle.ipynb # 5 seeds + 3 ablations
│   ├── 03_Baselines_Kaggle.ipynb           # 7 baseline models
│   ├── 04_Error_Analysis.ipynb             # Comprehensive error analysis
│   └── 05_tSNE_Attention.ipynb             # t-SNE + cross-attention visualizations
└── figures/                  # Paper figures (PNG)
    ├── fig1_architecture.png
    ├── fig2_learning_curves.png
    ├── fig3_confusion_matrix.png
    ├── fig4_baseline_comparison.png
    ├── fig5_attention_heatmap.png
    ├── fig6_tsne.png
    └── fig7_seed_variance.png
```

## Quick Start

### Option 1: Kaggle Notebooks (Recommended)

1. Upload the SALMA dataset as a Kaggle Dataset
2. Open the desired notebook in Kaggle
3. Enable **GPU T4×2** + **Internet**
4. Click **Run All**

| Notebook | What it does | Time |
|----------|-------------|:----:|
| `01_GACN_main_Kaggle` | Train full AraBERT-GACN | ~3h |
| `02_GACN_seeds_ablations_Kaggle` | 5 seeds + 3 ablations (4 sessions) | ~3h/session |
| `03_Baselines_Kaggle` | 7 baseline models (4 sessions) | ~3h/session |
| `04_Error_Analysis` | Error analysis on seed 42 | ~3h (includes training) |
| `05_tSNE_Attention` | t-SNE + attention visualizations | ~3h (includes training) |

### Option 2: Local Training (CLI)

```bash
# Install dependencies
pip install -r requirements.txt

# Prepare data
python code/convert_salma.py --input SALMA_SingleWord_Annotations.json --output data/

# Train
python code/train.py \
    --train data/salma_train.jsonl \
    --valid data/salma_valid.jsonl \
    --test data/salma_test.jsonl \
    --epochs 10 \
    --batch-size 32 \
    --seed 42
```

## Dataset

This work uses the **SALMA** corpus from Birzeit University:

| Split | Examples | Lemmas | Avg Senses | Senses |
|-------|:--------:|:------:|:----------:|:------:|
| Train | 18,276   | 2,737  | 4.3        | 2,986  |
| Valid | 2,342    | 1,298  | 4.2        | 1,331  |
| Test  | 2,306    | 1,298  | 4.2        | 1,322  |
| Total | 22,924   | 2,737  | 4.3        | 3,055  |

Download: [https://sina.birzeit.edu/salma/](https://sina.birzeit.edu/salma/)

## Citation

If you find this work useful, please cite:

```bibtex
@article{abderrahim2026arabert-gacn,
  title={AraBERT-GACN: A Gloss-Aware Cross-Attention Network with Contrastive Learning for Arabic Word Sense Disambiguation},
  author={ABDERRAHIM, Mohammed Alaeddine},
  year={2026}
}
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Contact

- **Author:** Mohammed Alaeddine ABDERRAHIM
- **Email:** abderrahim.alaa@yahoo.fr
- **Affiliation:** LTALA, Université Abou Bekr Belkaïd, Tlemcen, Algeria
