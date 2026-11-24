"""FIXED evaluation harness. The agent must NOT edit this file.

Defines, for every task variant:
  * the population and the target
  * the ONLY columns a model may see (allow-list; everything else is invisible)
  * a locked 20% test split
  * 5-fold cross-validation on the remaining 80%, scored with wei2 as sample weight
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, f1_score, mean_absolute_error,
                             mean_squared_error, r2_score, roc_auc_score)
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split

HERE = Path(__file__).resolve().parent
DATA = HERE / 'data' / 'data114_1_clean.csv'
SEED = 42

# ---------------------------------------------------------------- feature groups
ACT = [f'act_v{i}' for i in range(9, 31)]
DEMO = ['age', 'age_imputed', 'age_group', 'v4', 'female', 'v38', 'edu_label', 'v39', 'work_status',
        'v40', 'v41', 'v42', 'v43', 'v37', 'v44', 'v44_missing', 'v3_missing',
        'v1', 'county', 'v2', 'v2_missing', 'region', 'digital_level',
        'area1', 'area2', 'area3', 'area4', 'area5', 'area6', 'sample']
ATT = ['v34', 'v34_missing', 'v35', 'v35_missing']          # raw self-ratings, asked of everyone
HOME = ['v6_1', 'conn_mobile', 'conn_fixed', 'conn_wifi', 'conn_hotspot', 'conn_free', 'home_no_internet']
BEHAV = ['internet_user', 'recent_user', 'v7', 'v8', 'net_freq', 'v33', 'v31_1', 'v32_1',
         'n_activities', 'gov_notice', 'gov_query', 'gov_apply', 'n_gov'] + ACT + \
        [f'reason_{k}' for k in (1, 2, 3, 6, 7, 8, 10)]

# never visible to any model: design weights, leaky imputations, the raw v5 answer
ALWAYS_BLOCKED = {'wei', 'wei2', 'v34_imp', 'v35_imp', 'v5', 'cluster'}


def _minus(cols, drop):
    return [c for c in cols if c not in set(drop)]


# kind: 'clf' (predict P(y=1)) or 'reg'
TASKS = {
    # T1 positive class = NON-user, so PR-AUC focuses on the minority we want to find
    'T1': dict(kind='clf', metric='pr_auc', higher=True, min_gain=0.002,
               population=lambda d: d.index == d.index,
               target=lambda d: 1 - d.internet_user,
               variants={'a': DEMO + ATT,                    # without v6 (home connection)
                         'b': DEMO + ATT + HOME}),            # with v6
    'T2': dict(kind='clf', metric='roc_auc', higher=True, min_gain=0.002,
               population=lambda d: d.recent_user == 1,
               target=lambda d: d.act_v17,
               variants={'a': DEMO + ATT,                                  # demographics only
                         'b': _minus(DEMO + ATT + HOME + BEHAV,            # + online behaviour
                                     ['act_v17', 'n_activities', 'recent_user', 'internet_user'])}),
    'T3': dict(kind='reg', metric='mae', higher=False, min_gain=0.01,
               population=lambda d: d.v35_missing == 0,
               target=lambda d: d.v35,
               variants={'a': DEMO + ['v34', 'v34_missing'],
                         'b': DEMO + ['v34', 'v34_missing'] + HOME + BEHAV}),
}

TARGET_COLS = {'T1': {'internet_user', 'v5'}, 'T2': {'act_v17', 'v17', 'n_activities'},
               'T3': {'v35', 'v35_missing', 'v35_imp'}}


def allowed_columns(task, variant):
    cols = TASKS[task]['variants'][variant]
    bad = (set(cols) & ALWAYS_BLOCKED) | (set(cols) & TARGET_COLS[task])
    if task == 'T1':  # anything only asked of internet users is a leak for T1
        bad |= set(cols) & set(BEHAV)
    assert not bad, f'leak in allow-list for {task}{variant}: {sorted(bad)}'
    return cols


def load(task, variant):
    """Return X_train, y_train, w_train, X_test, y_test, w_test for one task variant."""
    t = TASKS[task]
    d = pd.read_csv(DATA, encoding='utf-8-sig', low_memory=False)
    d = d[t['population'](d)].reset_index(drop=True)
    y = t['target'](d).astype(float if t['kind'] == 'reg' else int).to_numpy()
    w = d.wei2.to_numpy()
    X = d[allowed_columns(task, variant)].copy()
    strat = y if t['kind'] == 'clf' else np.digitize(y, [3, 5, 7, 9])
    idx_tr, idx_te = train_test_split(np.arange(len(d)), test_size=0.2, random_state=SEED, stratify=strat)
    return (X.iloc[idx_tr].reset_index(drop=True), y[idx_tr], w[idx_tr],
            X.iloc[idx_te].reset_index(drop=True), y[idx_te], w[idx_te])


def score(task, y, pred, w):
    t = TASKS[task]
    if t['kind'] == 'clf':
        return {'pr_auc': average_precision_score(y, pred, sample_weight=w),
                'roc_auc': roc_auc_score(y, pred, sample_weight=w),
                'f1@0.5': f1_score(y, pred >= 0.5, sample_weight=w, zero_division=0)}
    return {'mae': mean_absolute_error(y, pred, sample_weight=w),
            'rmse': float(np.sqrt(mean_squared_error(y, pred, sample_weight=w))),
            'r2': r2_score(y, pred, sample_weight=w)}


def _check_pred(task, pred, n):
    pred = np.asarray(pred, dtype=float).ravel()
    assert pred.shape == (n,), f'expected {n} predictions, got {pred.shape}'
    assert np.isfinite(pred).all(), 'predictions contain NaN/inf'
    if TASKS[task]['kind'] == 'clf':
        assert ((pred >= 0) & (pred <= 1)).all(), 'classification output must be P(y=1) in [0, 1]'
    return pred


def cross_validate(task, variant, fit_predict, folds=5):
    X, y, w, *_ = load(task, variant)
    kind = TASKS[task]['kind']
    splitter = (StratifiedKFold(folds, shuffle=True, random_state=0).split(X, y) if kind == 'clf'
                else KFold(folds, shuffle=True, random_state=0).split(X))
    rows = []
    for tr, va in splitter:
        pred = fit_predict(task, variant, X.iloc[tr].reset_index(drop=True), y[tr], w[tr],
                           X.iloc[va].reset_index(drop=True))
        rows.append(score(task, y[va], _check_pred(task, pred, len(va)), w[va]))
    df = pd.DataFrame(rows)
    out = {k: float(v) for k, v in df.mean().items()}
    out['std'] = float(df[TASKS[task]['metric']].std())
    return out


def final_test(task, variant, fit_predict):
    X, y, w, Xt, yt, wt = load(task, variant)
    pred = _check_pred(task, fit_predict(task, variant, X, y, w, Xt), len(yt))
    return {k: float(v) for k, v in score(task, yt, pred, wt).items()}


if __name__ == '__main__':
    # self-check: every allow-list is leak-free and loads
    for task, t in TASKS.items():
        for v in t['variants']:
            X, y, w, Xt, yt, wt = load(task, v)
            print(json.dumps({'task': task, 'variant': v, 'n_train': len(y), 'n_test': len(yt),
                              'n_features': X.shape[1], 'pos_rate': round(float(y.mean()), 3)}))
    # the guard must reject a leaky list
    TASKS['T1']['variants']['x'] = DEMO + ['n_activities']
    try:
        allowed_columns('T1', 'x')
        raise SystemExit('GUARD FAILED: leak not detected')
    except AssertionError as e:
        print('guard ok:', re.sub(r'\s+', ' ', str(e)))
