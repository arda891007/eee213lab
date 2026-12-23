# Machine Learning Comparison: Gas Turbine Energy Yield

[Back to Home](index.md)

## 1. Data Card

- **Dataset:** Gas Turbine CO and NOx Emission Data Set
- **Source:** UCI Machine Learning Repository (2019), DOI: [10.24432/C5WC95](https://doi.org/10.24432/C5WC95)
- **Licence:** Creative Commons Attribution 4.0 International ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/))
- **Dimensions:** `36733` rows (count), `11` columns (count); `0` missing values (count)
- **Target:** Turbine energy yield `TEY` (MWh) — min `100.02 MWh`, mean `133.51 MWh`, SD `15.62 MWh`, max `179.50 MWh`
- **Features used (`8`, count):**
  - `AT`: Ambient temperature (°C)
  - `AP`: Ambient pressure (mbar)
  - `AH`: Ambient humidity (%)
  - `AFDP`: Air filter difference pressure (mbar)
  - `GTEP`: Gas turbine exhaust pressure (mbar)
  - `TIT`: Turbine inlet temperature (°C)
  - `TAT`: Turbine after temperature (°C)
  - `CDP`: Compressor discharge pressure (mbar)
- **Excluded columns (`2`, count):** `CO` (mg/m³) and `NOX` (mg/m³)

## 2. EDA Decisions

- Missing values (`0`, count) required no imputation.
- Exact duplicate rows (`7`, count) were retained unchanged to preserve the raw UCI archive during reproduction.
- Post-combustion emission outputs (`CO` and `NOX`) were excluded so the model predicts `TEY` solely from ambient and turbine operating sensors.
- Target distribution (`TEY`, `100.02` to `179.50 MWh`, SD `15.62 MWh`) was modeled directly on the original scale without transformation so RMSE remains directly interpretable in MWh.

## 3. Split Rule, Seed, and Pipelines

- **Train/test split:** `80/20` random split (`train = 29386` rows, `test = 7347` rows, count) with `random_state = 42` (seed).
- **Cross-validation:** `5`-fold `KFold` (count), `shuffle = True`, `random_state = 42` (seed), run strictly on the training set.
- **Error metric:** Root Mean Squared Error (`RMSE`, MWh).
- **Models & pipelines (tuned via `GridSearchCV`):**
  - **Dummy baseline:** `Pipeline([DummyRegressor(strategy="mean")])`
  - **k-NN:** `Pipeline([StandardScaler(), KNeighborsRegressor(n_jobs=-1)])` over `n_neighbors in [5, 11]`, `weights in ["uniform", "distance"]`
  - **Random Forest:** `Pipeline([RandomForestRegressor(random_state=42, n_jobs=-1)])` over `n_estimators = 60`, `max_depth in [12, 20, None]`
  - **Gradient Boosting:** `Pipeline([HistGradientBoostingRegressor(random_state=42)])` over `learning_rate in [0.05, 0.1]`, `max_iter in [200, 350]`
- **Model selection and test discipline:** The best model was selected exclusively by lowest 5-fold CV RMSE on the training set; the test set (`7347` rows, count) was evaluated **once** after all hyperparameters and the winning model were locked.

## 4. Results Table

| Model | Selected Hyperparameters | 5-Fold CV RMSE (mean ± sd, MWh) | Test RMSE (MWh) |
| :--- | :--- | ---: | ---: |
| Dummy | `strategy='mean'` | 15.6205 ± 0.1062 | 15.6118 |
| k-NN | `n_neighbors=5`, `weights='distance'` | 1.0541 ± 0.0122 | 1.0130 |
| Random Forest | `n_estimators=60`, `max_depth=None` | 0.6415 ± 0.0119 | 0.6298 |
| **Gradient Boosting** | `learning_rate=0.1`, `max_iter=350` | **0.6208 ± 0.0112** | **0.6186** |

**Chosen model:** **Gradient Boosting** (`HistGradientBoostingRegressor`) achieved the lowest 5-fold CV RMSE (`0.6208 ± 0.0112 MWh`) and lowest test RMSE (`0.6186 MWh`) across the identical split and folds.

## 5. Diagnostics (Gradient Boosting)

### Learning Curve

| Training Fraction | Rows (count) | Training RMSE (MWh) | 5-Fold CV RMSE (MWh) | Gap (MWh) |
| ---: | ---: | ---: | ---: | ---: |
| 20% | 4701 | 0.3053 | 0.7503 | 0.4451 |
| 40% | 9403 | 0.3887 | 0.6816 | 0.2929 |
| 60% | 14104 | 0.4489 | 0.6492 | 0.2003 |
| 80% | 18806 | 0.4649 | 0.6324 | 0.1675 |
| 100% | 23508 | 0.4758 | 0.6211 | 0.1453 |

As training size increases from `20%` (`4701` rows) to `100%` (`23508` rows), validation RMSE drops from `0.7503 MWh` to `0.6211 MWh` while training RMSE rises from `0.3053 MWh` to `0.4758 MWh`, narrowing the gap from `0.4451 MWh` to `0.1453 MWh`. Performance is primarily limited by **variance**, though the curves remain fairly close at full training size.

![Learning Curve — Gradient Boosting](figures/learning_curve.png)
*Figure 1: Gradient Boosting learning curve showing 5-fold CV RMSE decreasing from 0.7503 MWh at 20% training data (4701 rows) to 0.6211 MWh at 100% (23508 rows) with a 0.1453 MWh gap above training RMSE (0.4758 MWh), indicating variance-limited performance.*

### Residual Analysis (Test Set)

- **Mean residual:** `0.0102 MWh`
- **Residual SD:** `0.6185 MWh`
- **95th percentile of `|error|`:** `1.2544 MWh`
- **Residual SD by predicted `TEY` tertile:** low = `0.5952 MWh`, mid = `0.4767 MWh`, high = `0.7523 MWh`

Residuals are centered very close to zero with no global bias, but error spread increases in the highest predicted `TEY` tertile (`0.7523 MWh` vs. `0.4767 MWh` in the middle tertile).

![Residual Analysis — Gradient Boosting](figures/residuals.png)
*Figure 2: Test-set residual diagnostics for Gradient Boosting showing near-zero mean error (0.0102 MWh, SD 0.6185 MWh; 95% of |errors| <= 1.2544 MWh) and widest spread in the highest predicted TEY tertile (SD 0.7523 MWh vs. 0.4767 MWh in the middle tertile).*

### Permutation Importance (`10` repeats, count; `seed = 42`)

| Feature | Increase in Test RMSE (mean ± sd, MWh) |
| :--- | ---: |
| `CDP` | +16.7851 ± 0.1016 |
| `TIT` | +3.6439 ± 0.0230 |
| `AT` | +3.1682 ± 0.0265 |
| `GTEP` | +0.9260 ± 0.0097 |
| `AFDP` | +0.1772 ± 0.0037 |
| `AP` | +0.1347 ± 0.0036 |
| `AH` | +0.1108 ± 0.0033 |
| `TAT` | +0.0964 ± 0.0026 |

Compressor discharge pressure (`CDP`) dominates predictions (`+16.7851 MWh` RMSE increase when permuted), followed by turbine inlet temperature (`TIT`, `+3.6439 MWh`) and ambient temperature (`AT`, `+3.1682 MWh`).

![Permutation Importance — Gradient Boosting](figures/permutation_importance.png)
*Figure 3: Test-set permutation importance (10 repeats, seed 42) showing that compressor discharge pressure (CDP, +16.7851 MWh) dominates TEY predictions, followed by turbine inlet temperature (TIT, +3.6439 MWh) and ambient temperature (AT, +3.1682 MWh).*

## 6. Limitation

Using a random 80/20 split and random 5-fold cross-validation ignores the chronological ordering of hourly measurements across multi-year operation. Because adjacent operating hours share similar ambient and turbine states, the random-split test RMSE may be slightly optimistic compared to predicting strictly unseen future operating years.
## AI-Use Statement

- **Tool and date:** Google Gemini, 23 December 2026.
- **Purpose:** Assistance with Python debugging, Matplotlib plotting syntax, Markdown formatting, and reviewing English phrasing and word limits.
- **What was used:** Selected helper snippets for ZIP loading, scikit-learn pipeline/diagnostic plots in `code/model.py` and `code/numerical.py`, plus Markdown structure suggestions adapted to my project.
- **How it was checked:** I reviewed and edited all code and documentation, ran both scripts locally on the downloaded UCI dataset, cross-checked the solar-cell MPP independently with finite differences and `scipy.optimize.brentq`, and reproduced identical RMSE metrics and figures in a fresh download test.

