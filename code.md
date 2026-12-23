# Code & Reproducibility

[Back to Home](index.md)

## Repository Layout

- `code/numerical.py` — Newton-Raphson solar-cell MPP solver, finite-difference check, `brentq` verification, and `figures/solar_mpp.png`.
- `code/model.py` — Data loading, EDA summary, pipeline grid search, single test evaluation, diagnostic metrics, and diagnostic plots.
- `data/` — Downloaded UCI Gas Turbine `.zip` archive (see `data/README.md`).
- `figures/` — Generated PNG figures (`solar_mpp.png`, `learning_curve.png`, `residuals.png`, `permutation_importance.png`).
- `requirements.txt` — Pinned Python package versions.

## Setup

```bash
pip install -r requirements.txt
```

Download the Gas Turbine CO and NOx Emission Data Set from [https://doi.org/10.24432/C5WC95](https://doi.org/10.24432/C5WC95) and place the `.zip` archive (or extracted `gt_2011.csv`–`gt_2015.csv` files) inside `data/`.

## Run Commands & Key Outputs

Run both scripts from the repository root folder:

```bash
python code/numerical.py
```

Key printed output:

```text
V_mp = 0.656986 V, I_mp = 3.342196 A, P_mp = 2.195778 W, R_L = 0.1966 ohm
Finite-difference max |diff| (h=1e-6 V): 3.08e-08 A/V
Independent check (brentq): V_mp = 0.656986 V, |diff| = 0.00e+00 V
```

```bash
python code/model.py
```

Key printed output:

```text
Chosen model: Gradient Boosting: 5-fold CV RMSE = 0.6208 +/- 0.0112 MWh, Test RMSE = 0.6186 MWh
```

## Random Seeds

- `code/numerical.py`: deterministic (no random seed).
- `code/model.py`: `SEED = 42` (seed) set in `train_test_split`, `KFold`, `RandomForestRegressor`, `HistGradientBoostingRegressor`, and `permutation_importance`.

## Software Versions

See `requirements.txt` for exact pinned versions.
