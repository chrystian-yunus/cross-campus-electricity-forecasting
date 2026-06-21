# Cross-Campus Electricity Forecasting

This repository contains experiments for **cross-campus electricity consumption forecasting** under a domain generalization setting. In simple terms, the project uses electricity data from **La Trobe University, Australia** to learn consumption patterns from two campuses and forecast demand on a third campus that is not seen during training.

In the current setup:

- **Campus 1 = Bundoora**
- **Campus 2 = Albury-Wodonga**
- **Campus 3 = Bendigo**

The model is trained on **Bundoora + Albury-Wodonga** and evaluated on **Bendigo** as the unseen target campus.

The project is inspired by [*Learning Latent Spaces for Domain Generalization in Time Series Forecasting*](https://arxiv.org/abs/2412.11171).

## Project Goal

The main objective is to evaluate whether a latent-factor forecasting model can generalize across campuses with different electricity consumption patterns.

Following prior work, this project considers electricity demand as a process influenced by both historical load patterns and external context. Weather variables are included because the selected campuses show distinct weather characteristics in the preliminary analysis, especially in humidity-related features. Therefore, weather is treated as a relevant contextual factor that may contribute to cross-campus distribution shifts, alongside electricity history and temporal features.

Current experiment setup:

- Source domains: `C1` and `C2`
- Target domain: `C3`
- Input window: `48` time steps
- Forecast horizon: `6` steps ahead
- Test setting: unseen target campus

## Method Overview

This codebase implements two main forecasting approaches:

- **DG-LTG (ours)**: an LTG-style model with series decomposition, RevIN normalization, dual conditional beta-VAE encoders for temporal and domain-specific factors, and a forecasting head trained for cross-domain generalization.
- **LSTM baseline**: a simpler recurrent baseline used as the main comparison model.

In line with the paper reference, the LTG approach is designed to separate shared temporal structure from domain-specific variation so the model can transfer more effectively from the source campuses to the unseen target campus.

The repository also evaluates against naive baselines:

- **Persistence**
- **Seasonal Persistence 24h** (shown in the evaluation notebook)

## Dataset

The experiments use the **UNICON** dataset from Kaggle:

- Dataset source: <https://www.kaggle.com/datasets/cdaclab/unicon>

This repository assumes the processed dataset is already prepared under:

- `data/processed/c1c2_to_c3/input48/`

Current configured sample counts:

- Train: `166,842` raw samples
- Validation: `7,611` samples
- Test: `2,954` samples

The training split is additionally balanced across source campuses for the domain generalization setup.

## Repository Structure

- `src/cross_campus_forecasting/`: core package for data loading, models, training loops, and metrics
- `configs/`: experiment, model, and dataset configuration files
- `scripts/`: training and evaluation entry points
- `notebooks/evaluate_ltg_lstm_persistence.ipynb`: comparison notebook for LTG, LSTM, persistence, and seasonal persistence
- `outputs/`: checkpoints, figures, and evaluation reports

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

## Running Experiments

Train LTG:

```bash
python scripts/train_ltg.py --experiment-config configs/experiment/ltg_c1c2_to_c3_input48.yaml
```

Train LSTM baseline:

```bash
python scripts/train_lstm_baseline.py --experiment-config configs/experiment/lstm_c1c2_to_c3_input48.yaml
```

Evaluate a trained checkpoint:

```bash
python scripts/evaluate.py --experiment-config configs/experiment/ltg_c1c2_to_c3_input48.yaml --checkpoint outputs/checkpoints/ltg_c1c2_to_c3_input48_best.pt
```

## Forecasting Results

The main side-by-side forecasting results are shown in:

- [`notebooks/evaluate_ltg_lstm_persistence.ipynb`](./notebooks/evaluate_ltg_lstm_persistence.ipynb)

Summary metrics on the unseen `C3` test set in **kWh** for the **all-horizon** view:

| Model | Horizon | MAE | RMSE | sMAPE (%) |
|---|---:|---:|---:|---:|
| DG-LTG (ours) | all | 1.324 | 2.645 | 15.183 |
| LSTM | all | 1.566 | 2.687 | 20.017 |
| Persistence | all | 1.790 | 3.432 | 17.969 |
| Seasonal Persistence 24h | all | 1.537 | 3.308 | 15.083 |

Key takeaways:

- DG-LTG has the best overall **MAE** (`1.324`) and **RMSE** (`2.645`) among the four methods.
- Seasonal Persistence 24h has the lowest overall **sMAPE** (`15.083%`), narrowly ahead of DG-LTG (`15.183%`).
- Relative to LSTM, DG-LTG reduces **MAE by about 15.5%**, **RMSE by about 1.5%**, and **sMAPE by about 24.2%**.
- Relative to Persistence, DG-LTG reduces **MAE by about 26.0%** and **RMSE by about 22.9%**.

### C3 Unseen Forecast Comparison at Horizon `t+1`

![C3 unseen horizon t+1 comparison](./outputs/figures/c3_unseen_horizon_t_plus_1_comparison.png)

The evaluation notebook also includes:

- per-horizon metric curves from `t+1` to `t+6`
- a direct forecasting comparison plot on unseen `C3`
- full metric tables in both `kWh` and `global_zscore` scales
