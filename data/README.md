# Dataset placement

Place the project CSV here as `movies_selected_columns.csv`. The input contains one row per film and these 14 columns:

```text
vote_average, title, vote_count, budget, original_language, revenue, id,
keywords, genres, runtime, popularity, release_date, overview, original_title
```

`revenue` is the regression target. The notebook writes an intermediate cleaned export to `data/movies_cleaned.csv`. CSV files in this directory stay local and are ignored by Git.
