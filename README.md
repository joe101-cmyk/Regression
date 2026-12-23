# Movie Revenue Prediction with XGBoost

Estimate a film's revenue after release from budget, runtime, language, genres, release date, text descriptions, and audience signals. The notebook trains on log revenue and reports error in both log units and US dollars.

## Repository structure

```text
.
├── README.md
├── requirements.txt
├── data/
│   ├── README.md
│   └── movies_selected_columns.csv
└── notebooks/
    └── Movie_Revenue_Preprocessing_and_XGBoost.ipynb
```

## Run locally

Use Python 3.13, the version used for the saved notebook results. From the repository root:

```bash
python -m venv .venv
```

Activate the environment with `.\.venv\Scripts\Activate.ps1` on Windows PowerShell or `source .venv/bin/activate` on macOS or Linux. Then run:

```bash
python -m pip install -r requirements.txt
jupyter lab
```

The repository includes [the input CSV](data/movies_selected_columns.csv). See [the data notes](data/README.md) for its schema. Open [the notebook](notebooks/Movie_Revenue_Preprocessing_and_XGBoost.ipynb), select the environment's Python kernel, and run all cells in order. Grid search and cross-validation may take several minutes.

## Workflow

1. Validate and clean the movie dataset, then split the retained rows into 14,716 training films and 3,679 test films.
2. Prepare numeric and categorical features and encode keywords and overviews with TF-IDF. The pipeline fits its preprocessing within each cross-validation fold.
3. Tune XGBoost with `GridSearchCV` over three parameter combinations and three folds. Compare the tuned baseline with text feature selection, then test the addition of release weekday.
4. Select the final configuration by mean validation RMSE and report its performance on the held-out test films.

## Saved results

The source dataset contains 18,513 films and 14 columns. The selected XGBoost pipeline uses text feature selection and release weekday. The tuned model uses 300 trees, a maximum depth of 6, and a learning rate of 0.03.

| Metric | Value |
| --- | ---: |
| Mean cross-validation RMSE (log revenue) | 2.374189 |
| Test MSE (log revenue) | 5.0253 |
| Test RMSE (log revenue) | 2.2417 |
| Test R² (log revenue) | 0.8632 |
| Test MAE (USD) | $25,946,872 |

The comparisons in the notebook use variants of XGBoost. The release-weekday variant lowered test MAE and slightly increased test RMSE. Audience signals are available after release, so the model is intended for post-release estimates.
