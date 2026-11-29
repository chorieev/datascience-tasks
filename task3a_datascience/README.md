# Task 3A – Data Cleaning Champion

End-to-end data cleaning on a messy dataset (Titanic), where every decision is justified by the data
instead of one default rule:

- **Missing values, decided per column:** `deck` (~77% missing) is dropped rather than invented;
  `age` is imputed with the median of each sex × class group; the two missing ports use the mode;
  `alive` is removed because it duplicates the target `survived` (target leakage).
- **Outliers:** high fares are genuine first-class prices, so they are **flagged, not deleted or clipped**,
  and a `log_fare` feature reduces their leverage in models.
- **Feature engineering:** `age_group`, `family_size`, `log_fare`.

## Structure

```
task3a_datascience/
├── src/
│   ├── data_cleaning.py        # missing-value summary, sparse-column drop, group/simple imputation, IQR outliers
│   └── feature_engineering.py  # age_group, family_size, log transform
├── tests/
│   └── test_data_cleaning.py
├── notebooks/
│   └── data_cleaning_champion.ipynb
└── README.md
```

## How to Run

From inside `task3a_datascience/`:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/data_cleaning_champion.ipynb
python -m pytest tests
```

The notebook loads Titanic with `seaborn.load_dataset("titanic")`, which downloads it on first use
(internet connection needed). To use your own CSV, replace the load cell with `pd.read_csv(...)`.
