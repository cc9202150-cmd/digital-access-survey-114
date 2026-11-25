"""T1_a model. Only trains/*.py may be edited by the agent.

fit_predict returns P(y=1) (T1: y=1 means NON-user).
"""
import lightgbm as lgb
import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype

NOMINAL = {'v1', 'v37', 'v39', 'v40', 'v42', 'v43', 'v44', 'area1', 'area2', 'area3', 'area4', 'area5',
           'area6', 'sample', 'v6_1', 'v7', 'v33', 'v31_1', 'v32_1'}
# text labels that duplicate a coded column
DUP_TEXT = {'age_group', 'edu_label', 'county', 'region', 'digital_level', 'work_status'}
DROP = {'v2'} | DUP_TEXT

PARAMS = dict(n_estimators=800, learning_rate=0.015, num_leaves=7, min_child_samples=40,
              subsample=0.8, subsample_freq=1, scale_pos_weight=4.5, colsample_bytree=0.5, reg_lambda=1.0, verbose=-1, random_state=0)
USE_WEIGHT = False


def _prep(X, cats=None):
    X = X[[c for c in X.columns if c not in DROP]].copy()
    for c in X.columns:
        if c in NOMINAL or not is_numeric_dtype(X[c]):
            X[c] = pd.Categorical(X[c], categories=None if cats is None else cats[c])
    return X


def fit_predict(task, variant, X_train, y_train, w_train, X_valid):
    Xtr = _prep(X_train)
    cats = {c: Xtr[c].cat.categories for c in Xtr.columns if isinstance(Xtr[c].dtype, pd.CategoricalDtype)}
    Xva = _prep(X_valid, cats)
    model = lgb.LGBMClassifier(**PARAMS)
    model.fit(Xtr, y_train, sample_weight=w_train if USE_WEIGHT else None)
    return model.predict_proba(Xva)[:, 1]


# ---- GA feature-group selection (ga_select.py, 2026-11-25 17:42) ----
# groups: 工作內容（就業者）, 年齡, 教育程度, 族群, 生活滿意度 v34, 跟上科技自評 v35, 身心障礙
# confirmation gain vs all features: +0.0034
GA_COLUMNS = ["v40", "v41", "v42", "v43", "age", "age_group", "age_imputed", "v4", "v3_missing", "v38", "edu_label", "v44", "v44_missing", "v34", "v34_missing", "v35", "v35_missing", "v37"]
_fit_predict_all_features = fit_predict


def fit_predict(task, variant, X_train, y_train, w_train, X_valid):
    return _fit_predict_all_features(task, variant, X_train[GA_COLUMNS], y_train, w_train, X_valid[GA_COLUMNS])
