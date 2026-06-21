# Experiment Protocol

## Task

The primary task in this repository is domain generalization:

`Campus 1 + Campus 2 -> Campus 3`

## Model

- Primary model: `LTG`
- Official baseline: `LSTM`

## Current Scope

- Input length: `48`
- Forecast horizon: `6`
- Dataset: prepared dataset without additional preprocessing
- Environment: local execution

## Implementation Principles

- Legacy notebooks are migration references only.
- The source of truth lives in `src/cross_campus_forecasting/`.
- Scripts in `scripts/` are the official training and evaluation entrypoints.
