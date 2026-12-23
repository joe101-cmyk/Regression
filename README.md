# Movie Revenue Dataset Preparation

[full.ipynb](notebooks/full.ipynb) combines four movie datasets into a single dataset for downstream revenue analysis. It standardizes identifiers and column names, merges overlapping records, removes duplicates, and normalizes list fields.

## Inputs

| Source | Repository path |
| --- | --- |
| Movie dataset 1 | [`data/raw/data.csv`](data/raw/data.csv) |
| Movie dataset 2 | [`data/raw/data45.csv`](data/raw/data45.csv) · Git LFS |
| TMDB movie dataset | [`data/raw/TMDB_movie_dataset_v11.csv`](data/raw/TMDB_movie_dataset_v11.csv) · Git LFS |
| Movie dataset 4 | [`data/raw/data_ML.csv`](data/raw/data_ML.csv) |

## Run the notebook

Install Git LFS and use the repository's Python 3.13 environment. From the repository root, run:

```bash
git lfs install
git lfs pull
python -m pip install -r requirements.txt
jupyter lab
```

Open [`notebooks/full.ipynb`](notebooks/full.ipynb), select the Python environment where the dependencies are installed, and run the cells from top to bottom. This order matters because the notebook saves and later reloads the intermediate CSV. Git LFS downloads the two tracked datasets in place of their pointer files.

## Preparation steps

1. Read and inspect the four source CSVs, then align column names such as IMDb identifiers, ratings, and directors.
2. Convert movie IDs, budget, revenue, and runtime to numeric values. Treat blank strings and zeros in budget, revenue, and runtime as missing, and remove rows with invalid IDs.
3. Concatenate the sources in the order shown above. Group by movie ID and keep the first available value for each column. Remove merged rows without revenue or budget.
4. Check and remove duplicate titles and original titles, then save the intermediate dataset.
5. Parse genres, keywords, and production companies from JSON or comma-separated strings into lists, inspect missing values, and export the prepared dataset.

## Generated outputs

| Output | Contents |
| --- | --- |
| `data/full_data.csv` | Merged dataset after filtering and deduplication. The notebook reloads this file for the final cleaning steps. |
| `data/data_full_pro_max.csv` | Prepared dataset after normalizing the list fields. |

The notebook generates these CSVs locally. Both output files are ignored by Git.
