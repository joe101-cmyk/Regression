"""
End-to-end KNN Regression pipeline for TMDB movie revenue prediction.

Run from the knn_model/ directory:
    python src/knn_pipeline.py
"""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.sparse import csr_matrix, hstack
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42

# Relative paths (assuming script is run from knn_model/ or anywhere via __file__)
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_DIR / "data" / "preprocessed_data.pkl"
LASSO_PREDICTIONS_PATH = (
    PROJECT_DIR.parent / "Liner Regression&&Lasso" / "Liner Regression" / "lasso_predictions.csv"
)
RESULTS_DIR = PROJECT_DIR / "results"
FIGURES_DIR = PROJECT_DIR / "figures"
MODELS_DIR = PROJECT_DIR / "models"
CACHE_DIR = PROJECT_DIR / "knn_cache"


def evaluate_regression(y_true, y_pred):
    """Return R2, MAE, MSE, and RMSE for regression predictions."""
    r2 = r2_score(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = float(np.sqrt(mse))
    return {"R2": r2, "MAE": mae, "MSE": mse, "RMSE": rmse}


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Step 2: Load preprocessed_data.pkl and verify shapes
    # ------------------------------------------------------------------
    print(f"Loading data from {DATA_PATH} ...")
    data = joblib.load(DATA_PATH)
    X_train = data["X_train"]
    X_test = data["X_test"]
    y_train = data["y_train"]
    y_test = data["y_test"]

    print(f"X_train shape: {X_train.shape}, X_test shape: {X_test.shape}")
    print(f"y_train shape: {y_train.shape}, y_test shape: {y_test.shape}")

    if X_train.shape != (14716, 2107) or X_test.shape != (3679, 2107):
        raise ValueError(
            f"Unexpected shapes: X_train={X_train.shape}, X_test={X_test.shape}. "
            "Expected (14716, 2107) and (3679, 2107)."
        )

    # ------------------------------------------------------------------
    # Step 3: Scale the 4 numeric columns (2103:2107) on X_train ONLY
    # ------------------------------------------------------------------
    # Column layout: 0-2102 are sparse one-hot/TF-IDF, 2103-2106 are numeric.
    # Fit StandardScaler on X_train numeric columns only to prevent data leakage.
    scaler = StandardScaler()
    X_train_num = scaler.fit_transform(X_train[:, 2103:2107].toarray())
    X_test_num = scaler.transform(X_test[:, 2103:2107].toarray())

    X_train_scaled = hstack([X_train[:, :2103], csr_matrix(X_train_num)]).tocsr()
    X_test_scaled = hstack([X_test[:, :2103], csr_matrix(X_test_num)]).tocsr()
    print(f"Scaled shapes -> X_train: {X_train_scaled.shape}, X_test: {X_test_scaled.shape}")

    # ------------------------------------------------------------------
    # Step 5: Baseline KNN (default k=5 on all 2107 scaled features)
    # ------------------------------------------------------------------
    print("\n--- Step 5: Baseline KNN (all 2107 features) ---")
    baseline_knn = KNeighborsRegressor()
    baseline_knn.fit(X_train_scaled, y_train)
    y_pred_base = baseline_knn.predict(X_test_scaled)
    base_metrics = evaluate_regression(y_test, y_pred_base)
    print(
        f"Baseline KNN -> R2: {base_metrics['R2']:.4f}, "
        f"MAE: {base_metrics['MAE']:.4f}, "
        f"MSE: {base_metrics['MSE']:.4f}, "
        f"RMSE: {base_metrics['RMSE']:.4f}"
    )

    # ------------------------------------------------------------------
    # Step 6: Curse-of-dimensionality analysis with TruncatedSVD
    # ------------------------------------------------------------------
    print("\n--- Step 6: Curse-of-dimensionality SVD sweep ---")
    svd_sweep_results = []
    for n_comp in [20, 50, 100, 200]:
        svd = TruncatedSVD(n_components=n_comp, random_state=RANDOM_STATE)
        X_tr_svd = svd.fit_transform(X_train_scaled)
        X_te_svd = svd.transform(X_test_scaled)

        knn_svd = KNeighborsRegressor(n_neighbors=10, weights="distance")
        knn_svd.fit(X_tr_svd, y_train)
        pred_svd = knn_svd.predict(X_te_svd)
        metrics_svd = evaluate_regression(y_test, pred_svd)
        svd_sweep_results.append({"n_components": n_comp, **metrics_svd})
        print(f"SVD n_components={n_comp:3d} -> Test R2: {metrics_svd['R2']:.4f}, RMSE: {metrics_svd['RMSE']:.4f}")

    # ------------------------------------------------------------------
    # Step 7: GridSearchCV for SVD + KNN
    # ------------------------------------------------------------------
    print("\n--- Step 7: GridSearchCV ---")
    pipe = Pipeline(
        [
            ("svd", TruncatedSVD(random_state=RANDOM_STATE)),
            ("knn", KNeighborsRegressor()),
        ],
        memory=str(CACHE_DIR),
    )
    param_grid = {
        "svd__n_components": [50, 100],
        "knn__n_neighbors": [5, 10, 15, 20, 30],
        "knn__weights": ["uniform", "distance"],
        "knn__p": [1, 2],
    }
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    grid = GridSearchCV(
        estimator=pipe,
        param_grid=param_grid,
        cv=cv,
        scoring="neg_mean_squared_error",
        n_jobs=-1,
        verbose=1,
    )
    grid.fit(X_train_scaled, y_train)

    best_params = grid.best_params_
    best_cv_mse = -grid.best_score_
    print(f"\nBest Params: {best_params}")
    print(f"Best CV MSE: {best_cv_mse:.4f} (CV RMSE: {np.sqrt(best_cv_mse):.4f})")

    cv_df = pd.DataFrame(grid.cv_results_).sort_values("rank_test_score")
    cv_df.to_csv(RESULTS_DIR / "knn_cv_results.csv", index=False)

    top10_cols = [
        "rank_test_score",
        "param_svd__n_components",
        "param_knn__n_neighbors",
        "param_knn__weights",
        "param_knn__p",
        "mean_test_score",
        "std_test_score",
    ]
    print("\nTop 10 GridSearchCV configurations:")
    print(cv_df[top10_cols].head(10).to_string(index=False))

    # ------------------------------------------------------------------
    # Step 8: Final evaluation on untouched test set
    # ------------------------------------------------------------------
    print("\n--- Step 8: Final Test Evaluation ---")
    best_model = grid.best_estimator_
    y_pred_tuned = best_model.predict(X_test_scaled)
    tuned_metrics = evaluate_regression(y_test, y_pred_tuned)
    print(
        f"Tuned KNN (log scale) -> R2: {tuned_metrics['R2']:.4f}, "
        f"MAE: {tuned_metrics['MAE']:.4f}, "
        f"MSE: {tuned_metrics['MSE']:.4f}, "
        f"RMSE: {tuned_metrics['RMSE']:.4f}"
    )

    y_test_orig = np.expm1(y_test.values)
    y_pred_orig = np.expm1(y_pred_tuned)
    orig_metrics = evaluate_regression(y_test_orig, y_pred_orig)
    print(
        f"Tuned KNN (original revenue scale) -> R2: {orig_metrics['R2']:.4f}, "
        f"RMSE: ${orig_metrics['RMSE']:,.2f}"
    )
    print(
        "Note: Original-scale R2 is low because expm1 amplifies errors on "
        "high-revenue blockbusters."
    )

    # ------------------------------------------------------------------
    # Step 10: Model comparison table (compute before Step 9 plots)
    # ------------------------------------------------------------------
    print("\n--- Step 10: Model Comparison ---")
    # Known teammate results
    lr_metrics = {"R2": 0.8307, "MAE": 1.6702, "MSE": 6.2202, "RMSE": 2.4940}
    lasso_metrics = {"R2": 0.8503, "MAE": 1.4924, "MSE": 5.4992, "RMSE": 2.3450}

    if LASSO_PREDICTIONS_PATH.exists():
        lasso_df = pd.read_csv(LASSO_PREDICTIONS_PATH)
        lasso_metrics = evaluate_regression(lasso_df["Actual_Log"], lasso_df["Predicted_Log"])
        print(f"Recomputed Lasso metrics from {LASSO_PREDICTIONS_PATH.name}: {lasso_metrics}")

    comparison_df = pd.DataFrame(
        [
            {"Model": "Lasso (Tuned)", **lasso_metrics},
            {"Model": "KNN (Tuned)", **tuned_metrics},
            {"Model": "Linear Regression", **lr_metrics},
            {"Model": "KNN (Baseline)", **base_metrics},
        ]
    ).sort_values("RMSE", ascending=True).reset_index(drop=True)
    print(comparison_df.to_string(index=False))

    # ------------------------------------------------------------------
    # Step 9: Plots (save to figures/)
    # ------------------------------------------------------------------
    print("\n--- Step 9: Saving figures ---")
    # 1. Actual vs Predicted scatter
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(y_test, y_pred_tuned, alpha=0.35, s=15, color="#2563eb", label="Test movies")
    min_val = min(y_test.min(), y_pred_tuned.min())
    max_val = max(y_test.max(), y_pred_tuned.max())
    ax.plot([min_val, max_val], [min_val, max_val], "r--", lw=2, label="Ideal (y = x)")
    ax.set_xlabel("Actual Revenue (log1p)")
    ax.set_ylabel("Predicted Revenue (log1p)")
    ax.set_title(f"Tuned KNN: Actual vs Predicted (R2 = {tuned_metrics['R2']:.4f})")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "actual_vs_predicted.png", dpi=150)
    plt.close(fig)

    # 2. Residuals histogram
    residuals = y_test.values - y_pred_tuned
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.hist(residuals, bins=40, color="#0ea5e9", edgecolor="white", alpha=0.85)
    ax.axvline(0, color="red", linestyle="--", lw=1.5, label="Zero error")
    ax.set_xlabel("Residual (Actual_Log - Predicted_Log)")
    ax.set_ylabel("Number of Movies")
    ax.set_title(f"Tuned KNN: Residual Distribution (MAE = {tuned_metrics['MAE']:.4f})")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "residuals_hist.png", dpi=150)
    plt.close(fig)

    # 3. Test MSE vs k (using best svd__n_components, weights, and p)
    k_values = [5, 10, 15, 20, 30]
    best_svd = TruncatedSVD(n_components=best_params["svd__n_components"], random_state=RANDOM_STATE)
    X_tr_best_svd = best_svd.fit_transform(X_train_scaled)
    X_te_best_svd = best_svd.transform(X_test_scaled)
    k_mses = []
    for k in k_values:
        knn_k = KNeighborsRegressor(
            n_neighbors=k,
            weights=best_params["knn__weights"],
            p=best_params["knn__p"],
            n_jobs=-1,
        )
        knn_k.fit(X_tr_best_svd, y_train)
        pred_k = knn_k.predict(X_te_best_svd)
        k_mses.append(mean_squared_error(y_test, pred_k))

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(k_values, k_mses, marker="o", lw=2, color="#7c3aed")
    ax.axvline(best_params["knn__n_neighbors"], color="red", linestyle="--", lw=1.5,
               label=f"Best k = {best_params['knn__n_neighbors']}")
    ax.set_xlabel("Number of Neighbors (k)")
    ax.set_ylabel("Test MSE (log scale)")
    ax.set_title(
        f"Test MSE vs k (SVD={best_params['svd__n_components']}, "
        f"weights={best_params['knn__weights']}, p={best_params['knn__p']})"
    )
    ax.set_xticks(k_values)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "k_vs_mse.png", dpi=150)
    plt.close(fig)

    # 4. Model comparison bar chart
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    colors = ["#10b981", "#2563eb", "#f59e0b", "#ef4444"]
    axes[0].barh(comparison_df["Model"], comparison_df["RMSE"], color=colors)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Test RMSE (log scale, lower is better)")
    axes[0].set_title("Model Comparison: RMSE")
    axes[0].grid(axis="x", alpha=0.3)

    axes[1].barh(comparison_df["Model"], comparison_df["R2"], color=colors)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Test R2 (higher is better)")
    axes[1].set_title("Model Comparison: R2")
    axes[1].set_xlim(0.75, 0.90)
    axes[1].grid(axis="x", alpha=0.3)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "model_comparison.png", dpi=150)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Step 12: Save best model, predictions, and CSVs
    # ------------------------------------------------------------------
    print("\n--- Step 12: Saving artifacts ---")
    joblib.dump(best_model, MODELS_DIR / "knn_best_model.joblib")

    knn_metrics_df = pd.DataFrame(
        [
            {"Model": "KNN (Baseline)", "Scale": "log1p", **base_metrics},
            {"Model": "KNN (Tuned)", "Scale": "log1p", **tuned_metrics},
            {"Model": "KNN (Tuned)", "Scale": "original", **orig_metrics},
        ]
    )
    knn_metrics_df.to_csv(RESULTS_DIR / "knn_metrics.csv", index=False)

    preds_df = pd.DataFrame(
        {
            "Actual_Log": y_test.values,
            "Predicted_Log": y_pred_tuned,
            "Actual_Revenue": y_test_orig,
            "Predicted_Revenue": y_pred_orig,
        }
    )
    preds_df.to_csv(RESULTS_DIR / "knn_predictions.csv", index=False)
    comparison_df.to_csv(RESULTS_DIR / "model_comparison.csv", index=False)
    print("All models, results, and figures saved successfully.")


if __name__ == "__main__":
    main()
