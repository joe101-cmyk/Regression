# Movie revenue data

[movies_selected_columns.csv](movies_selected_columns.csv) is the input used by the notebook. It contains 18,513 rows and these 14 columns:

```text
vote_average, title, vote_count, budget, original_language, revenue, id,
keywords, genres, runtime, original_title, overview, release_date, popularity
```

`revenue` is the regression target. Running the notebook generates `data/movies_cleaned.csv` locally. The generated export is ignored by Git.
