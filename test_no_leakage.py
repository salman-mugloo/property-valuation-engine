"""Tests proving that no transformer is fitted on validation rows."""
import numpy as np
import pytest
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_validate
from sklearn.pipeline import Pipeline

from pipeline import load_clean_data, build_preprocessor, add_features, build_full_pipeline

pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")


@pytest.fixture(scope="module")
def data():
    return load_clean_data("train.csv")


class FitSpy(BaseEstimator, TransformerMixin):
    """Passes data through unchanged and records which rows fit() was called with."""
    log = []

    def fit(self, X, y=None):
        FitSpy.log.append(set(X.index))
        return self

    def transform(self, X):
        return X


def numeric_part(preprocessor):
    """Return the fitted numeric sub-pipeline and its column names."""
    for name, transformer, cols in preprocessor.transformers_:
        if name == "numeric":
            return transformer, list(cols)


def test_fit_sees_only_training_rows(data):
    """In every CV fold, fit() receives exactly the training rows and no validation row."""
    X, y = data
    pipe = Pipeline([("spy", FitSpy()), ("prep", build_preprocessor(X)), ("model", Ridge(alpha=10))])
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    FitSpy.log = []
    cross_validate(pipe, X, y, cv=kf, scoring="neg_root_mean_squared_error")

    assert len(FitSpy.log) == 5
    for fold, (train_idx, val_idx) in enumerate(kf.split(X)):
        seen = FitSpy.log[fold]
        assert seen == set(X.index[train_idx])
        assert seen.isdisjoint(set(X.index[val_idx]))


def test_fitted_statistics_come_from_training_rows_only(data):
    """The imputer medians equal the medians of the training rows, not of all rows."""
    X, y = data
    train_idx, val_idx = next(KFold(5, shuffle=True, random_state=42).split(X))
    X_train = X.iloc[train_idx]

    prep = build_preprocessor(X).fit(X_train)
    transformer, cols = numeric_part(prep)
    fitted_medians = transformer.named_steps["impute"].statistics_

    assert np.allclose(fitted_medians, X_train[cols].median().values)
    # control: the medians of ALL rows are different, so this test can tell the two apart
    assert not np.allclose(fitted_medians, X[cols].median().values)


def test_changing_validation_rows_changes_nothing_fitted(data):
    """Poison the validation rows with absurd values: a leak-free fit must not notice."""
    X, y = data
    train_idx, val_idx = next(KFold(5, shuffle=True, random_state=42).split(X))

    X_poison = X.copy()
    X_poison.iloc[val_idx, X.columns.get_loc("LotArea")] = 10_000_000
    X_poison.iloc[val_idx, X.columns.get_loc("LotFrontage")] = 5000.0

    clean_fit = build_preprocessor(X).fit(X.iloc[train_idx])
    poison_fit = build_preprocessor(X_poison).fit(X_poison.iloc[train_idx])
    leaky_fit = build_preprocessor(X_poison).fit(X_poison)      # fitted on ALL rows: a deliberate leak

    mean_clean = numeric_part(clean_fit)[0].named_steps["scale"].mean_
    mean_poison = numeric_part(poison_fit)[0].named_steps["scale"].mean_
    mean_leaky = numeric_part(leaky_fit)[0].named_steps["scale"].mean_

    assert np.allclose(mean_clean, mean_poison)       # fitted on training rows only: unaffected
    assert not np.allclose(mean_clean, mean_leaky)    # control: a leaky fit IS affected
    
def test_features_are_row_wise(data):
    """Each engineered feature depends only on its own row: computing on 100 rows equals the first 100 of all rows."""
    X, y = data
    assert add_features(X.iloc[:100]).equals(add_features(X).iloc[:100])


def test_full_pipeline_fit_sees_only_training_rows(data):
    """Same spy test, but in front of the Module 2 pipeline (features, preprocessing, target encoder)."""
    X, y = data
    pipe = Pipeline([("spy", FitSpy()), ("full", build_full_pipeline(X)), ("model", Ridge(alpha=10))])
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    FitSpy.log = []
    cross_validate(pipe, X, y, cv=kf, scoring="neg_root_mean_squared_error")

    assert len(FitSpy.log) == 5
    for fold, (train_idx, val_idx) in enumerate(kf.split(X)):
        seen = FitSpy.log[fold]
        assert seen == set(X.index[train_idx])
        assert seen.isdisjoint(set(X.index[val_idx]))