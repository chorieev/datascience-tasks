# Task 3B – Option B: EDA Storyteller

This project provides a narrative, end-to-end Exploratory Data Analysis (EDA) report:
- Dataset description (what it is, size, columns, types)
- Distributions and relationships
- Trends and patterns supported by visuals and tables
- Written conclusions (not just charts)

## Structure

```
task3b_datascience/
├── src/
│   └── eda_utils.py
├── notebooks/
│   └── eda_storyteller.ipynb
└── README.md
```

## How to Run

From inside `task3b_datascience/`:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/eda_storyteller.ipynb
```

## Notes

- The notebook uses the Titanic dataset via `seaborn.load_dataset("titanic")`, which is downloaded on first use (internet connection needed).
- Missing values are shown as their own "missing" category in the categorical plots.
- If you have your own CSV, replace the load cell with `pd.read_csv(...)` and update the target/column names used in plots.
