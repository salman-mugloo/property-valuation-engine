# Data Audit Report: Property Valuation Engine (Module 1)

Dataset: Kaggle "House Prices: Advanced Regression Techniques" (Ames, Iowa; data by Dean De Cock). Training file: 1,460 houses, 81 columns (79 features, Id, SalePrice).

## 1. Data dictionary
Full table: `data_dictionary.csv`. Feature types: 33 numeric, 24 nominal, 22 ordinal, 1 identifier, 1 target. Some ordinal/nominal assignments (e.g. Fence, Functional) are judgment calls.

19 columns have missing values. For each, I checked whether a blank means "none" (feature absent) or "unknown" (never recorded):

| Evidence | Finding | Meaning |
|---|---|---|
| All 1,453 houses with blank PoolQC have PoolArea = 0 | no pool | none |
| The 81 houses with blank GarageType have GarageArea = 0 and GarageCars = 0 (same 81 in the other garage columns) | no garage | none |
| All 690 houses with blank FireplaceQu have Fireplaces = 0 | no fireplace | none |
| 37 houses blank in every basement column | no basement | none |
| Id 949 (BsmtExposure) and Id 333 (BsmtFinType2) are blank but BsmtQual = Gd | basement exists | unknown |
| MasVnrType: 872 blanks = 864 real category "None" + 8 "NA" (read with keep_default_na=False); the same 8 houses lack MasVnrArea | mostly none | 864 none, 8 unknown |
| Electrical: only Id 1380 blank | every house has electrics | unknown |
| LotFrontage: 259 blanks | every lot touches a street (judgment, not proof) | unknown |
| Alley, Fence, MiscFeature | houses without the feature | none |

## 2. Outlier investigation
A plot of GrLivArea against SalePrice showed 4 houses above 4,000 sq ft, all with OverallQual = 10:

| Id | GrLivArea | SalePrice | Neighborhood | SaleCondition |
|---|---|---|---|---|
| 524 | 4,676 | $184,750 | Edwards | Partial |
| 692 | 4,316 | $755,000 | NoRidge | Normal |
| 1183 | 4,476 | $745,000 | NoRidge | Abnorml |
| 1299 | 5,642 | $160,000 | Edwards | Partial |

Decision: remove Id 524 and Id 1299 (the largest, top-quality houses sold far below the trend and both are Partial sales, i.e. unfinished homes at assessment). Keep Id 692 and Id 1183, whose prices follow the trend of comparable NoRidge houses. Result: 1,458 houses.

Measured: 5-fold CV repeated 3 times (15 folds) with Ridge (alpha 10), scored on the same validation houses for both versions. RMSE on log price is 0.1122 ± 0.0071 with the two houses removed versus 0.1177 ± 0.0068 with them kept (mean difference 0.0055, about 5%). Removing them was better in 14 of 15 folds (paired t-test p < 0.0001). Limitation: only a fixed Ridge model was tested; the decision should be re-checked with the final model in Module 2.

## 3. Target
SalePrice is right-skewed (skewness 1.88); log(1 + SalePrice) has skewness 0.12. All modelling uses y = log(1 + SalePrice).

## 4. Preprocessing pipeline (`pipeline.py`)
One ColumnTransformer with five branches, all fitted only on training rows:
- Ordinal (20 columns): blank filled with "None", ordered encoding with explicit orders (e.g. Po < Fa < TA < Gd < Ex); unseen value becomes -1.
- Nominal where blank means none (Alley, GarageType, MiscFeature, MasVnrType): fill "None", one-hot encoding.
- Other nominal (24 nominal columns in total; includes Electrical): most frequent value, one-hot encoding (unseen categories become all zeros). MSSubClass is converted to text because it is a building class.
- Numeric (31 non-year columns): median imputation, Yeo-Johnson transformation, standard scaling.
- Year columns (YearBuilt, YearRemodAdd, GarageYrBlt, YrSold): median imputation and scaling only.

Output: 1,458 rows x 238 columns, no NaN or infinite values; every numeric column has standard deviation 1.0 after scaling. PowerTransformer prints an overflow RuntimeWarning during fitting; I checked that it produces no bad values.

### Pipeline failure found and fixed
The first run of the outlier comparison crashed with a BracketError from PowerTransformer. A diagnostic over the same 15 folds showed it failed in 1 of 15 folds, only for YearRemodAdd (1,460 non-zero values, 61 distinct years) and only when the 2 outliers were in the training set. Cause: year columns have large values with a very small relative spread, and the Yeo-Johnson optimiser cannot always find a valid search bracket. Fix: year columns are not skewed measurements, so they now skip the skew correction. After the fix the comparison ran on all 15 folds and the 3 leakage tests still pass.

### Skew per numeric feature (skewness before → after Yeo-Johnson, 31 columns)
19 columns are skewed (|skew| > 0.75) and 12 are roughly symmetric.
- Fixed well: LotArea (12.57 → 0.04), GrLivArea (1.01 → 0.00), OpenPorchSF (2.34 → -0.01), 1stFlrSF (0.89 → 0.00), WoodDeckSF (1.55 → 0.13), LotFrontage (1.72 → 0.17), MasVnrArea (2.70 → 0.43), 2ndFlrSF, BsmtUnfSF and BsmtFinSF1.
- Not fixed: PoolArea (15.95 → 15.51), 3SsnPorch (10.30 → 7.61), LowQualFinSF (9.00 → 7.29), BsmtHalfBath, ScreenPorch, BsmtFinSF2, EnclosedPorch and MiscVal (24.46 → 5.01). These are mostly zeros, so a transformation cannot remove the spike at zero. KitchenAbvGr is over-corrected (4.48 → -2.80).
- Already roughly symmetric (e.g. OverallQual, FullBath, GarageArea): the transformation changes them little (all |skew| ≤ 0.53 afterwards), so it is harmless.

Decision: keep Yeo-Johnson on the 31 non-year numeric columns, because it clearly helps the continuous skewed size columns.

### Known limitations
- GarageYrBlt blanks (no garage) are filled with the median year; a HasGarage indicator is planned for Module 2.
- Columns that are mostly zeros (PoolArea: 6 houses with a pool, MiscVal: 52, 3SsnPorch: 24) and the near-constant KitchenAbvGr (one house with 0 kitchens, scaled min -20.04 in the first version) have large scaled values. They are real data, not errors. Yes/no indicators (HasPool, HasPorch, ...) are planned for Module 2.

## 5. Proof of no leakage (`test_no_leakage.py`)
Three pytest tests, 3 passed (re-run after the year-column fix):
1. A spy transformer at the front of the pipeline recorded the rows given to `fit()` in each of 5 folds: always exactly the training rows (1,166 or 1,167), never a validation row.
2. The fitted imputer medians equal the training-fold medians and differ from the all-rows medians.
3. Replacing validation values with absurd numbers (LotArea 10,000,000; LotFrontage 5,000) does not change the fitted scaler; a deliberately leaky fit on all rows does change it, so the test can detect a leak.

Sanity check: Ridge on the pipeline gives RMSE on log price of about 0.112 over 15 folds (see section 2). This is not a final model result.

## 6. Sources and credits
Dataset: Kaggle House Prices competition (Dean De Cock). Libraries: pandas, NumPy, scikit-learn, SciPy, matplotlib, pytest. The code was developed step by step with explanations from Claude (an AI assistant by Anthropic), and I typed, ran and understood each step.