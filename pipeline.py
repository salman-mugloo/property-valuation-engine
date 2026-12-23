"""Leakage-safe preprocessing pipeline for the Ames house-price project."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, PowerTransformer, StandardScaler

OUTLIER_IDS = [524, 1299]          # large partial sales removed in the outlier investigation

QUALITY = ["None", "Po", "Fa", "TA", "Gd", "Ex"]
ORDINAL_ORDERS = {
    "ExterQual": QUALITY, "ExterCond": QUALITY,
    "BsmtQual": QUALITY, "BsmtCond": QUALITY,
    "HeatingQC": QUALITY, "KitchenQual": QUALITY,
    "FireplaceQu": QUALITY, "GarageQual": QUALITY,
    "GarageCond": QUALITY, "PoolQC": QUALITY,
    "BsmtExposure": ["None", "No", "Mn", "Av", "Gd"],
    "BsmtFinType1": ["None", "Unf", "LwQ", "Rec", "BLQ", "ALQ", "GLQ"],
    "BsmtFinType2": ["None", "Unf", "LwQ", "Rec", "BLQ", "ALQ", "GLQ"],
    "GarageFinish": ["None", "Unf", "RFn", "Fin"],
    "Fence": ["None", "MnWw", "GdWo", "MnPrv", "GdPrv"],
    "LotShape": ["IR3", "IR2", "IR1", "Reg"],
    "LandSlope": ["Sev", "Mod", "Gtl"],
    "Utilities": ["ELO", "NoSeWa", "NoSewr", "AllPub"],
    "Functional": ["Sal", "Sev", "Maj2", "Maj1", "Mod", "Min2", "Min1", "Typ"],
    "PavedDrive": ["N", "P", "Y"],
}
NOMINAL_NONE = ["Alley", "GarageType", "MiscFeature", "MasVnrType"]   # blank means "none"
YEAR_COLS = ["YearBuilt", "YearRemodAdd", "GarageYrBlt", "YrSold"]   # years: scale only, no skew correction


def load_clean_data(path="train.csv"):
    """Read the data, drop the 2 outliers, return X (79 features) and y = log(1 + SalePrice)."""
    df = pd.read_csv(path)
    df = df[~df["Id"].isin(OUTLIER_IDS)].copy()
    y = np.log1p(df["SalePrice"])
    X = df.drop(columns=["SalePrice", "Id"])
    X["MSSubClass"] = X["MSSubClass"].astype(str)     # building class is a category
    return X, y


def build_preprocessor(X):
    """Return an unfitted ColumnTransformer. Nothing is learned until fit() is called."""
    ordinal_cols = list(ORDINAL_ORDERS)
    nominal_cols = [c for c in X.columns if X[c].dtype == "object" and c not in ordinal_cols]
    numeric_cols = [c for c in X.columns if c not in ordinal_cols + nominal_cols + YEAR_COLS]
    nominal_other = [c for c in nominal_cols if c not in NOMINAL_NONE]

    ordinal_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="None")),
        ("encode", OrdinalEncoder(categories=[ORDINAL_ORDERS[c] for c in ordinal_cols],
                                  handle_unknown="use_encoded_value", unknown_value=-1)),
    ])
    nominal_none_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="None")),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    nominal_other_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    numeric_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("skew", PowerTransformer(method="yeo-johnson", standardize=False)),
        ("scale", StandardScaler()),
    ])
    
    year_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])

    return ColumnTransformer([
        ("ordinal", ordinal_pipe, ordinal_cols),
        ("nominal_none", nominal_none_pipe, NOMINAL_NONE),
        ("nominal_other", nominal_other_pipe, nominal_other),
        ("numeric", numeric_pipe, numeric_cols),
        ("year", year_pipe, YEAR_COLS),
    ])

def add_features(df):
    """11 row-wise engineered features. Each uses only the same house's own columns, so nothing can leak."""
    df = df.copy()
    df["TotalSF"] = df["TotalBsmtSF"] + df["1stFlrSF"] + df["2ndFlrSF"]
    df["TotalBath"] = (df["FullBath"] + 0.5 * df["HalfBath"]
                       + df["BsmtFullBath"] + 0.5 * df["BsmtHalfBath"])
    df["HouseAge"] = df["YrSold"] - df["YearBuilt"]
    df["RemodAge"] = df["YrSold"] - df["YearRemodAdd"]
    df["TotalPorchSF"] = (df["OpenPorchSF"] + df["EnclosedPorch"]
                          + df["3SsnPorch"] + df["ScreenPorch"])
    df["HasPool"] = (df["PoolArea"] > 0).astype(int)
    df["HasGarage"] = (df["GarageArea"] > 0).astype(int)
    df["HasFireplace"] = (df["Fireplaces"] > 0).astype(int)
    df["HasBasement"] = (df["TotalBsmtSF"] > 0).astype(int)
    df["IsRemodeled"] = (df["YearRemodAdd"] != df["YearBuilt"]).astype(int)
    df["Qual_x_SF"] = df["OverallQual"] * df["TotalSF"]
    return df