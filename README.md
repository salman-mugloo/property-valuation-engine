# Property Valuation Engine

Machine learning project predicting house sale prices (Kaggle: House Prices, Ames, Iowa).

## Data
Download `train.csv` from the Kaggle competition page and put it in this folder:
https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques

## Progress
## Progress
- Module 1: data audit and leakage-safe preprocessing: done
  - `01_data_audit.ipynb`: data dictionary, outliers, pipeline, leakage proof
  - `pipeline.py`: preprocessing pipeline
  - `test_no_leakage.py`: run with `python -m pytest -v test_no_leakage.py`
  - `data_audit_report.md`: summary of findings
- Module 2: feature engineering and linear models: not started