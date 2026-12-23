# TMDB Movie Revenue Prediction — KNN Regression

## Project Goal
Predict pre-release movie revenue (`revenue_log = log1p(revenue)`) on the TMDB dataset (~18,400 movies) using only pre-release features:
- **Genres** (cols `0–19`, one-hot)
- **Languages** (cols `20–102`, one-hot)
- **Keywords** (cols `103–602`, TF-IDF)
- **Overview** (cols `603–2102`, TF-IDF)
- **Numeric metadata** (cols `2103–2106`: `budget_log`, `runtime`, `release_year`, `release_month`)

## Task Description (K-Nearest Neighbors)
This module implements the **K-Nearest Neighbors (`KNeighborsRegressor`)** component of the team project using the exact same preprocessed train/test split (`14,716` train / `3,679` test) created by teammates so all models are directly comparable:
1. **No-leakage scaling:** `StandardScaler` is fit **only** on the 4 numeric columns of `X_train`, then applied to `X_test` and re-attached to the sparse one-hot/TF-IDF matrix.
2. **Baseline KNN:** Default `KNeighborsRegressor(k=5)` on all 2,107 scaled features.
3. **Curse-of-dimensionality analysis:** `TruncatedSVD` sweep (`n_components` in `[20, 50, 100, 200]`) to compress sparse text features before distance calculation.
4. **Hyperparameter tuning:** 5-fold `GridSearchCV` over `Pipeline([("svd", TruncatedSVD), ("knn", KNeighborsRegressor)])` searching `svd__n_components`, `knn__n_neighbors`, `knn__weights`, and distance metric `knn__p` (`1` = Manhattan, `2` = Euclidean).

## Folder Structure
```text
knn_model/
├── .gitignore
├── README.md
├── requirements.txt
├── data/
│   └── preprocessed_data.pkl
├── figures/
│   ├── actual_vs_predicted.png
│   ├── k_vs_mse.png
│   ├── model_comparison.png
│   └── residuals_hist.png
├── models/
│   └── knn_best_model.joblib
├── notebooks/
│   └── KNN_Regression.ipynb
├── results/
│   ├── knn_cv_results.csv
│   ├── knn_metrics.csv
│   ├── knn_predictions.csv
│   └── model_comparison.csv
└── src/
    └── knn_pipeline.py
```

## Setup & How to Run

### 1. Create and activate the virtual environment
From `knn_model/`:
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m ipykernel install --sys-prefix --name=knn-venv --display-name "Python (knn-venv)"
```

### 2. Run the reproducible Python script
From `knn_model/`:
```powershell
python src/knn_pipeline.py
```
This regenerates all files in `results/`, `figures/`, and `models/`.

### 3. Run the Jupyter Notebook
```powershell
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=knn-venv notebooks/KNN_Regression.ipynb
```
Or open `notebooks/KNN_Regression.ipynb` in Jupyter / VS Code and select the `knn-venv` kernel.

## Results (Log Scale: `log1p(revenue)`)

### Baseline vs. Tuned KNN
**Best Hyperparameters:** `svd__n_components=100`, `knn__n_neighbors=30`, `knn__weights='uniform'`, `knn__p=2` (Euclidean)

| Model | Scale | R² | MAE | MSE | RMSE |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **KNN (Baseline, k=5, 2107 features)** | `log1p` | 0.8126 | 1.8277 | 6.8852 | 2.6240 |
| **KNN (Tuned, SVD=100, k=30)** | `log1p` | **0.8328** | **1.6867** | **6.1428** | **2.4785** |
| **KNN (Tuned)** | Original USD | 0.2301 | — | — | \$124,654,363.10 |

### Model Comparison (Sorted by Test RMSE)
| Rank | Model | R² | MAE | MSE | RMSE |
| :---: | :--- | :---: | :---: | :---: | :---: |
| 1 | **Lasso (Tuned)** | 0.8503 | 1.4924 | 5.4992 | 2.3450 |
| 2 | **KNN (Tuned)** | 0.8328 | 1.6867 | 6.1428 | 2.4785 |
| 3 | **Linear Regression** | 0.8307 | 1.6702 | 6.2202 | 2.4940 |
| 4 | **KNN (Baseline)** | 0.8126 | 1.8277 | 6.8852 | 2.6240 |

## Key Takeaways
- **Scaling is essential for KNN:** Standardizing the 4 numeric features (`budget_log`, `runtime`, `release_year`, `release_month`) prevents large-magnitude columns like `release_year` from dominating Euclidean distances.
- **Dimensionality reduction overcomes the curse of dimensionality:** Compressing 2,107 sparse features to 100 dense components with `TruncatedSVD` and increasing `k` from 5 to 30 improves test $R^2$ from `0.8126` to `0.8328` and beats standard Linear Regression.
- **Trade-offs vs. Lasso:** Tuned Lasso still outperforms KNN (`RMSE 2.3450` vs `2.4785`) because L1 regularization selects informative TF-IDF terms directly, whereas KNN averages neighbor targets, is slower at inference, and cannot extrapolate beyond training revenue values.
