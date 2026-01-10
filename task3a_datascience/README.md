# Task 3A – Option A: Data Cleaning Champion

This project demonstrates end-to-end data cleaning on a messy dataset:
- Missing value handling
- Outlier detection and treatment (IQR method)
- Feature engineering (useful derived fields)
- Clear explanations and intermediate checks in a notebook

## Structure

```
task3a_datascience/
├── src/
│   ├── data_cleaning.py
│   └── feature_engineering.py
├── notebooks/
│   └── data_cleaning_champion.ipynb
└── README.md
```

## How to Run

1. Open `notebooks/data_cleaning_champion.ipynb`
2. Run cells top-to-bottom

## Notes

- The notebook uses the Titanic dataset via `seaborn.load_dataset("titanic")` for a fully reproducible submission.
- If you have your own CSV, replace the load cell with `pd.read_csv(...)` and adjust column names in the config cell.
