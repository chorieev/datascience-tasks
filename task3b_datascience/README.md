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

1. Open `notebooks/eda_storyteller.ipynb`
2. Run cells top-to-bottom

## Notes

- The notebook uses the Titanic dataset via `seaborn.load_dataset("titanic")` for a fully reproducible submission.
- If you have your own CSV, replace the load cell with `pd.read_csv(...)` and update the target/column names used in plots.
