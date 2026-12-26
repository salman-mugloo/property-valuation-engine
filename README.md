# Property Valuation Engine

Machine learning project predicting house sale prices (Kaggle: House Prices, Ames, Iowa).

## Data
Download `train.csv` from the Kaggle competition page and put it in this folder:
https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques


## Progress
- Module 1: data audit and leakage-safe preprocessing: done
- Module 2: feature engineering and linear models: done
  - `02_features_and_models.ipynb`, `module2_report.md`
  - `ablation_table.csv`, `model_comparison.csv`, `residual_diagnostics.png`
- Run tests: `python -m pytest -v test_no_leakage.py`