import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import GridSearchCV, KFold, learning_curve, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
FEATURES = ["AT", "AP", "AH", "AFDP", "GTEP", "TIT", "TAT", "CDP"]
TARGET = "TEY"


def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def load_gas_turbine_data(data_dir: Path) -> pd.DataFrame:
    csv_files = sorted(data_dir.glob("gt_*.csv"))
    if csv_files:
        df = pd.concat([pd.read_csv(f) for f in csv_files], ignore_index=True)
        df.columns = df.columns.str.strip()
        return df

    for zpath in sorted(data_dir.glob("*.zip")):
        with zipfile.ZipFile(zpath, "r") as zf:
            names = sorted(
                n for n in zf.namelist()
                if n.lower().endswith(".csv") and not Path(n).name.startswith(".")
            )
            if names:
                df = pd.concat([pd.read_csv(zf.open(n)) for n in names], ignore_index=True)
                df.columns = df.columns.str.strip()
                return df

    any_csv = sorted(data_dir.glob("*.csv"))
    if any_csv:
        df = pd.concat([pd.read_csv(f) for f in any_csv], ignore_index=True)
        df.columns = df.columns.str.strip()
        return df

    raise FileNotFoundError(
        "Dataset not found in data/. Download the zip from https://doi.org/10.24432/C5WC95 "
        "and place it inside data/."
    )


def main():
    data_dir = Path("data")
    fig_dir = Path("figures")
    fig_dir.mkdir(parents=True, exist_ok=True)

    df = load_gas_turbine_data(data_dir)
    n_rows, n_cols = df.shape
    n_missing = int(df.isna().sum().sum())
    n_dups = int(df.duplicated().sum())

    print("=== Dataset & EDA Summary ===")
    print(f"Rows: {n_rows} (count), Columns: {n_cols} (count)")
    print(f"Missing values: {n_missing} (count), Exact duplicates: {n_dups} (count)")
    print(f"Target {TARGET} (MWh): min={df[TARGET].min():.2f}, mean={df[TARGET].mean():.2f}, "
          f"std={df[TARGET].std():.2f}, max={df[TARGET].max():.2f}")

    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=SEED
    )
    cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
    print(f"Split: 80/20 (train={len(X_train)}, test={len(X_test)}), seed={SEED}, 5-fold CV (count)\n")

    models = {
        "Dummy": (
            Pipeline([("model", DummyRegressor(strategy="mean"))]),
            {},
        ),
        "k-NN": (
            Pipeline([("scaler", StandardScaler()), ("model", KNeighborsRegressor(n_jobs=-1))]),
            {"model__n_neighbors": [5, 11], "model__weights": ["uniform", "distance"]},
        ),
        "Random Forest": (
            Pipeline([("model", RandomForestRegressor(random_state=SEED, n_jobs=-1))]),
            {"model__n_estimators": [60], "model__max_depth": [12, 20, None]},
        ),
        "Gradient Boosting": (
            Pipeline([("model", HistGradientBoostingRegressor(random_state=SEED))]),
            {"model__learning_rate": [0.05, 0.1], "model__max_iter": [200, 350]},
        ),
    }

    results = {}
    for name, (pipe, grid) in models.items():
        gs = GridSearchCV(
            pipe,
            grid,
            cv=cv,
            scoring="neg_root_mean_squared_error",
            n_jobs=1,
            refit=True,
        )
        gs.fit(X_train, y_train)
        idx = gs.best_index_
        results[name] = {
            "estimator": gs.best_estimator_,
            "params": gs.best_params_,
            "cv_mean": float(-gs.cv_results_["mean_test_score"][idx]),
            "cv_std": float(gs.cv_results_["std_test_score"][idx]),
        }

    # Choose best model strictly from 5-fold CV (before touching test set)
    chosen_name = min(
        [k for k in results if k != "Dummy"],
        key=lambda k: results[k]["cv_mean"],
    )

    # Evaluate test set ONCE after all model choices are locked
    chosen_pred = None
    print("=== Model Comparison (RMSE in MWh) ===")
    for name, info in results.items():
        y_pred = info["estimator"].predict(X_test)
        info["test_rmse"] = rmse(y_test, y_pred)
        if name == chosen_name:
            chosen_pred = y_pred
        print(
            f"{name}: params={info['params']} | "
            f"5-fold CV RMSE = {info['cv_mean']:.4f} +/- {info['cv_std']:.4f} MWh | "
            f"Test RMSE = {info['test_rmse']:.4f} MWh"
        )

    best_info = results[chosen_name]
    print(
        f"\nChosen model: {chosen_name}: "
        f"5-fold CV RMSE = {best_info['cv_mean']:.4f} +/- {best_info['cv_std']:.4f} MWh, "
        f"Test RMSE = {best_info['test_rmse']:.4f} MWh"
    )

    # --- Diagnostic 1: Learning Curve ---
    best_est = best_info["estimator"]
    train_fracs = np.linspace(0.2, 1.0, 5)
    train_sizes, train_scores, val_scores = learning_curve(
        best_est,
        X_train,
        y_train,
        train_sizes=train_fracs,
        cv=cv,
        scoring="neg_root_mean_squared_error",
        n_jobs=1,
    )
    tr_mean = -train_scores.mean(axis=1)
    tr_std = train_scores.std(axis=1)
    val_mean = -val_scores.mean(axis=1)
    val_std = val_scores.std(axis=1)

    print("\n=== Diagnostic 1: Learning Curve ===")
    for frac, sz, tm, vm in zip(train_fracs, train_sizes, tr_mean, val_mean):
        print(f"frac={int(frac*100):3d}% (n={sz:5d}): train RMSE={tm:.4f} MWh, val RMSE={vm:.4f} MWh, gap={vm-tm:.4f} MWh")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(train_sizes, tr_mean, "o-", label="Training RMSE")
    ax.fill_between(train_sizes, tr_mean - tr_std, tr_mean + tr_std, alpha=0.15)
    ax.plot(train_sizes, val_mean, "s-", label="5-Fold CV RMSE")
    ax.fill_between(train_sizes, val_mean - val_std, val_mean + val_std, alpha=0.15)
    ax.set_xlabel("Training set size (rows)")
    ax.set_ylabel("RMSE (MWh)")
    ax.set_title(f"Learning Curve — {chosen_name}")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "learning_curve.png", dpi=150)
    plt.close(fig)

    # --- Diagnostic 2: Residual Analysis ---
    residuals = y_test.to_numpy() - chosen_pred
    res_mean = float(np.mean(residuals))
    res_std = float(np.std(residuals, ddof=1))
    res_p95 = float(np.percentile(np.abs(residuals), 95))

    q1, q2 = np.quantile(chosen_pred, [1 / 3, 2 / 3])
    sd_low = float(np.std(residuals[chosen_pred <= q1], ddof=1))
    sd_mid = float(np.std(residuals[(chosen_pred > q1) & (chosen_pred <= q2)], ddof=1))
    sd_high = float(np.std(residuals[chosen_pred > q2], ddof=1))

    print("\n=== Diagnostic 2: Residual Analysis (Test Set) ===")
    print(f"Mean={res_mean:.4f} MWh, SD={res_std:.4f} MWh, 95th pct |error|={res_p95:.4f} MWh")
    print(f"Residual SD by predicted TEY tertile: low={sd_low:.4f}, mid={sd_mid:.4f}, high={sd_high:.4f} MWh")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    axes[0].scatter(chosen_pred, residuals, s=6, alpha=0.25)
    axes[0].axhline(0.0, color="red", ls="--", lw=1)
    axes[0].set_xlabel("Predicted TEY (MWh)")
    axes[0].set_ylabel("Residual (Actual - Predicted) (MWh)")
    axes[0].set_title(f"Residuals vs. Predicted — {chosen_name}")
    axes[0].grid(True, alpha=0.3)

    axes[1].hist(residuals, bins=50, edgecolor="black", alpha=0.75)
    axes[1].axvline(0.0, color="red", ls="--", lw=1)
    axes[1].set_xlabel("Residual (MWh)")
    axes[1].set_ylabel("Count")
    axes[1].set_title("Residual Distribution (Test Set)")
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(fig_dir / "residuals.png", dpi=150)
    plt.close(fig)

    # --- Diagnostic 3: Permutation Importance ---
    perm = permutation_importance(
        best_est,
        X_test,
        y_test,
        scoring="neg_root_mean_squared_error",
        n_repeats=10,
        random_state=SEED,
        n_jobs=-1,
    )
    order = np.argsort(perm.importances_mean)[::-1]

    print("\n=== Diagnostic 3: Permutation Importance (10 repeats, seed=42) ===")
    for idx in order:
        print(f"{FEATURES[idx]:5s}: +{perm.importances_mean[idx]:.4f} +/- {perm.importances_std[idx]:.4f} MWh")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    sorted_feats = [FEATURES[i] for i in order[::-1]]
    sorted_means = perm.importances_mean[order[::-1]]
    sorted_stds = perm.importances_std[order[::-1]]
    ax.barh(sorted_feats, sorted_means, xerr=sorted_stds, capsize=3)
    ax.set_xlabel("Increase in Test RMSE when Permuted (MWh)")
    ax.set_ylabel("Feature")
    ax.set_title(f"Permutation Importance — {chosen_name}")
    ax.grid(True, axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "permutation_importance.png", dpi=150)
    plt.close(fig)

    print("\nSaved figures: figures/learning_curve.png, figures/residuals.png, figures/permutation_importance.png")


if __name__ == "__main__":
    main()

