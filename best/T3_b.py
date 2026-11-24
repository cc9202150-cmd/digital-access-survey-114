"""Model for one task variant. This is the ONLY kind of file the agent edits (trains/*.py).

fit_predict(task, variant, X_train, y_train, w_train, X_valid) must return
  * classification: P(y=1) for each row of X_valid  (T1: y=1 means NON-user)
  * regression: predicted value for each row of X_valid
X only contains the columns prepare.py allows for this variant.

Baseline: logistic regression (Ridge for regression) on one-hot categoricals + scaled numerics.
"""
import numpy as np
from pandas.api.types import is_numeric_dtype
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# coded-number columns that are categories, not quantities
NOMINAL = {'v1', 'v37', 'v39', 'v40', 'v42', 'v43', 'v44', 'area1', 'area2', 'area3', 'area4', 'area5',
           'area6', 'sample', 'v6_1', 'v7', 'v33', 'v31_1', 'v32_1'}
DROP = {'v2'}  # 360 townships: too sparse for the baseline


def _preprocess(X):
    cols = [c for c in X.columns if c not in DROP]
    cat = [c for c in cols if c in NOMINAL or not is_numeric_dtype(X[c])]
    num = [c for c in cols if c not in cat]
    return ColumnTransformer([
        ('cat', make_pipeline(SimpleImputer(strategy='constant', fill_value='NA'),
                              OneHotEncoder(handle_unknown='ignore', min_frequency=20)), cat),
        ('num', make_pipeline(SimpleImputer(strategy='median', add_indicator=True), StandardScaler()), num),
    ])


def _as_str(X):
    X = X.copy()
    for c in X.columns:
        if c in NOMINAL or not is_numeric_dtype(X[c]):
            X[c] = X[c].map(lambda v: np.nan if v is None or v != v else str(v)).astype(object)
    return X


def fit_predict(task, variant, X_train, y_train, w_train, X_valid):
    Xtr, Xva = _as_str(X_train), _as_str(X_valid)
    if task == 'T3':
        model = make_pipeline(_preprocess(Xtr), Ridge(alpha=1.0))
        model.fit(Xtr, y_train)
        return np.clip(model.predict(Xva), 0, 10)
    model = make_pipeline(_preprocess(Xtr), LogisticRegression(max_iter=3000))
    model.fit(Xtr, y_train)
    return model.predict_proba(Xva)[:, 1]
