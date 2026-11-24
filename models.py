"""Model zoo + search spaces for search.py (the long automatic search).

A model is fully described by a JSON-able CONFIG dict:
    {'family': 'lgbm', 'fe': {...feature options...}, 'use_w': bool, 'p': {...model params...}}
or an ensemble:
    {'family': 'ensemble', 'members': [config, config, ...]}

fit_predict_config(CONFIG, task, X_train, y_train, w_train, X_valid) has the same contract as
trains/*.py fit_predict, so a winning config can be dropped into trains/ unchanged.
Everything (target encoding, scaling, one-hot) is fitted on the training fold only.
"""
import os
import warnings

import numpy as np
import pandas as pd
from scipy.stats import rankdata

warnings.filterwarnings('ignore')
THREADS = int(os.environ.get('AR_THREADS', '2'))

# coded columns that are categories, not quantities
NOMINAL = {'v1', 'v37', 'v39', 'v40', 'v42', 'v43', 'v44', 'area1', 'area2', 'area3', 'area4', 'area5',
           'area6', 'sample', 'v6_1', 'v7', 'v33', 'v31_1', 'v32_1'}
# text labels that duplicate a coded column
DUP_TEXT = {'age_group', 'edu_label', 'county', 'region', 'digital_level', 'work_status'}
# sampling-design indicators (may or may not help)
DESIGN = {'area1', 'area2', 'area3', 'area4', 'area5', 'area6', 'sample'}
INTERACTIONS = [('age', 'female'), ('age', 'v38'), ('age', 'v34'), ('v38', 'female')]

CLF_FAMILIES = ['lgbm', 'xgb', 'cat', 'hgb', 'rf', 'et', 'linear', 'mlp', 'knn']
REG_FAMILIES = CLF_FAMILIES
NATIVE_CAT = {'lgbm', 'xgb', 'cat', 'hgb'}          # models that take categorical columns directly


def _kind(task):
    import prepare
    return prepare.TASKS[task]['kind']


# ---------------------------------------------------------------- feature engineering
def _target_encode(col_tr, y, col_va, smooth, k=5):
    """Out-of-fold smoothed mean of y per category for train rows; full-train mapping for valid rows."""
    prior = float(np.mean(y))

    def enc(keys, vals, apply_to):
        s = pd.DataFrame({'k': keys, 'y': vals}).groupby('k').y.agg(['sum', 'count'])
        m = (s['sum'] + prior * smooth) / (s['count'] + smooth)
        return apply_to.map(m).fillna(prior).to_numpy(dtype=float)

    col_tr, col_va = col_tr.reset_index(drop=True), col_va.reset_index(drop=True)
    oof = np.empty(len(col_tr))
    folds = np.random.default_rng(0).integers(0, k, len(col_tr))
    for f in range(k):
        tr, va = folds != f, folds == f
        oof[va] = enc(col_tr[tr], y[tr], col_tr[va])
    return oof, enc(col_tr, y, col_va)


def engineer(Xtr, ytr, Xva, fe):
    """Returns (Xtr, Xva, categorical_columns). All columns numeric afterwards."""
    drop = set(DUP_TEXT)
    if fe.get('drop_design'):
        drop |= DESIGN
    Xtr = Xtr[[c for c in Xtr.columns if c not in drop]].copy()
    Xva = Xva[[c for c in Xva.columns if c not in drop]].copy()
    cat = [c for c in Xtr.columns if c in NOMINAL]
    if 'v2' in Xtr.columns:
        mode = fe.get('v2', 'drop')
        if mode == 'te':
            Xtr['v2_te'], Xva['v2_te'] = _target_encode(Xtr['v2'], ytr, Xva['v2'], fe.get('te_smooth', 50))
        if mode == 'cat':
            cat.append('v2')
        else:
            Xtr, Xva = Xtr.drop(columns='v2'), Xva.drop(columns='v2')
    if fe.get('inter'):
        for a, b in INTERACTIONS:
            if a in Xtr.columns and b in Xtr.columns:
                Xtr[f'{a}_x_{b}'] = Xtr[a] * Xtr[b]
                Xva[f'{a}_x_{b}'] = Xva[a] * Xva[b]
    return Xtr.reset_index(drop=True), Xva.reset_index(drop=True), cat


def _as_category(Xtr, Xva, cat):
    """Integer codes (missing -> -1) as pandas categories; unseen valid categories become NaN."""
    Xtr, Xva = Xtr.copy(), Xva.copy()
    for c in cat:
        Xtr[c] = pd.Categorical(Xtr[c].fillna(-1).round().astype('int64'))
        Xva[c] = pd.Categorical(Xva[c].fillna(-1).round().astype('int64'), categories=Xtr[c].cat.categories)
    return Xtr, Xva


def _as_string(Xtr, Xva, cat):
    """CatBoost: categorical columns as strings, missing -> '-1'."""
    Xtr, Xva = Xtr.copy(), Xva.copy()
    for c in cat:
        Xtr[c] = Xtr[c].fillna(-1).round().astype('int64').astype(str)
        Xva[c] = Xva[c].fillna(-1).round().astype('int64').astype(str)
    return Xtr, Xva


def _linear_pre(cat, num, p):
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler
    parts = [('cat', make_pipeline(SimpleImputer(strategy='most_frequent'),
                                   OneHotEncoder(handle_unknown='infrequent_if_exist',
                                                 min_frequency=p.get('min_freq', 20))), cat)]
    if p.get('spline') and 'age' in num:
        num = [c for c in num if c != 'age']
        parts.append(('age', make_pipeline(SimpleImputer(strategy='median'),
                                           SplineTransformer(n_knots=p.get('knots', 5), degree=3)), ['age']))
    parts.append(('num', make_pipeline(SimpleImputer(strategy='median', add_indicator=True), StandardScaler()), num))
    return ColumnTransformer(parts)


# ---------------------------------------------------------------- model builders
def _build(family, kind, p, n_pos_ratio=None):
    clf = kind == 'clf'
    if family == 'lgbm':
        import lightgbm as lgb
        q = dict(p, verbose=-1, random_state=0, n_jobs=THREADS, subsample_freq=1)
        return (lgb.LGBMClassifier if clf else lgb.LGBMRegressor)(**q)
    if family == 'xgb':
        import xgboost as xgb
        q = dict(p, tree_method='hist', enable_categorical=True, random_state=0, n_jobs=THREADS, verbosity=0)
        return (xgb.XGBClassifier if clf else xgb.XGBRegressor)(**q)
    if family == 'cat':
        import catboost as cb
        q = dict(p, random_seed=0, thread_count=THREADS, verbose=0, allow_writing_files=False)
        return (cb.CatBoostClassifier if clf else cb.CatBoostRegressor)(**q)
    if family == 'hgb':
        from sklearn.ensemble import HistGradientBoostingClassifier as C, HistGradientBoostingRegressor as R
        return (C if clf else R)(**p, categorical_features='from_dtype', early_stopping=False, random_state=0)
    if family in ('rf', 'et'):
        from sklearn.ensemble import (ExtraTreesClassifier, ExtraTreesRegressor, RandomForestClassifier,
                                      RandomForestRegressor)
        M = {('rf', True): RandomForestClassifier, ('rf', False): RandomForestRegressor,
             ('et', True): ExtraTreesClassifier, ('et', False): ExtraTreesRegressor}[family, clf]
        return M(**p, n_jobs=THREADS, random_state=0)
    if family == 'linear':
        from sklearn.linear_model import ElasticNet, HuberRegressor, LogisticRegression
        if clf:
            l1 = p['l1_ratio']
            return LogisticRegression(C=p['C'], l1_ratio=l1, class_weight=p.get('class_weight'),
                                      solver='saga' if l1 > 0 else 'lbfgs', max_iter=3000)
        if p['reg'] == 'huber':
            return HuberRegressor(epsilon=p['epsilon'], alpha=p['alpha'], max_iter=1000)
        return ElasticNet(alpha=p['alpha'], l1_ratio=p['l1_ratio'], max_iter=5000)
    if family == 'mlp':
        from sklearn.neural_network import MLPClassifier, MLPRegressor
        q = dict(hidden_layer_sizes=tuple([p['width']] * p['layers']), alpha=p['alpha'],
                 learning_rate_init=p['lr'], batch_size=p['batch'], max_iter=300, early_stopping=True,
                 n_iter_no_change=15, random_state=0)
        return (MLPClassifier if clf else MLPRegressor)(**q)
    if family == 'knn':
        from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
        return (KNeighborsClassifier if clf else KNeighborsRegressor)(n_neighbors=p['k'], weights=p['weights'],
                                                                     n_jobs=THREADS)
    raise ValueError(family)


def _fit_single(cfg, kind, Xtr, ytr, wtr, Xva, want_train):
    from sklearn.pipeline import make_pipeline
    fam, p = cfg['family'], dict(cfg['p'])
    Xtr, Xva, cat = engineer(Xtr, ytr, Xva, cfg.get('fe', {}))
    sw = wtr / wtr.mean() if cfg.get('use_w') else None
    if fam in NATIVE_CAT:
        model, fit_kw = _build(fam, kind, p), {}
        if fam == 'cat':
            Xtr, Xva = _as_string(Xtr, Xva, cat)
            fit_kw['cat_features'] = cat
        else:
            Xtr, Xva = _as_category(Xtr, Xva, cat)
        model.fit(Xtr, ytr, sample_weight=sw, **fit_kw)
    elif fam in ('rf', 'et'):
        Xtr, Xva = Xtr.fillna(-999), Xva.fillna(-999)
        model = _build(fam, kind, p)
        model.fit(Xtr, ytr, sample_weight=sw)
    else:   # linear / mlp / knn: one-hot + scaling
        num = [c for c in Xtr.columns if c not in cat]
        est = _build(fam, kind, p)
        model = make_pipeline(_linear_pre(cat, num, p), est)
        kw = {} if fam == 'knn' or sw is None else {f'{model.steps[-1][0]}__sample_weight': sw}
        model.fit(Xtr, ytr, **kw)

    def pred(X):
        out = model.predict_proba(X)[:, 1] if kind == 'clf' else np.clip(model.predict(X), 0, 10)
        return np.asarray(out, dtype=float)

    return pred(Xva), (pred(Xtr) if want_train else None)


def _combine(kind, preds):
    if kind == 'clf':   # rank average: members have different calibrations
        return np.mean([rankdata(q) / len(q) for q in preds], axis=0)
    return np.mean(preds, axis=0)


def fit_predict_config(cfg, task, X_train, y_train, w_train, X_valid, want_train=False):
    kind = _kind(task)
    if cfg['family'] == 'ensemble':
        outs = [fit_predict_config(m, task, X_train, y_train, w_train, X_valid, want_train) for m in cfg['members']]
        if not want_train:
            return _combine(kind, outs)
        return _combine(kind, [o[0] for o in outs]), _combine(kind, [o[1] for o in outs])
    va, tr = _fit_single(cfg, kind, X_train, y_train, w_train, X_valid, want_train)
    return (va, tr) if want_train else va


# ---------------------------------------------------------------- search spaces (optuna)
def suggest(trial, family, task):
    """Sample one CONFIG for `family`. Ranges lean towards regularised models (small leaves, many samples per leaf)."""
    kind = _kind(task)
    clf, t1 = kind == 'clf', task == 'T1'
    S = trial
    v2_opts = ['drop', 'te', 'cat'] if family in ('lgbm', 'xgb', 'cat') else ['drop', 'te']
    fe = {'v2': S.suggest_categorical('v2', v2_opts),
          'drop_design': S.suggest_categorical('drop_design', [False, True]),
          'inter': S.suggest_categorical('inter', [False, True])}
    if fe['v2'] == 'te':
        fe['te_smooth'] = S.suggest_float('te_smooth', 5, 300, log=True)
    use_w = family != 'knn' and S.suggest_categorical('use_w', [False, True])
    spw = (lambda: S.suggest_float('scale_pos_weight', 1, 8, log=True)) if t1 else \
          (lambda: S.suggest_float('scale_pos_weight', 0.5, 2, log=True))
    p = {}
    if family == 'lgbm':
        p = dict(n_estimators=S.suggest_int('n_estimators', 100, 3000, log=True),
                 learning_rate=S.suggest_float('learning_rate', 0.005, 0.2, log=True),
                 num_leaves=S.suggest_int('num_leaves', 3, 63, log=True),
                 max_depth=S.suggest_categorical('max_depth', [-1, 3, 4, 5, 6, 8]),
                 min_child_samples=S.suggest_int('min_child_samples', 5, 300, log=True),
                 subsample=S.suggest_float('subsample', 0.5, 1.0),
                 colsample_bytree=S.suggest_float('colsample_bytree', 0.2, 1.0),
                 reg_alpha=S.suggest_float('reg_alpha', 1e-3, 10, log=True),
                 reg_lambda=S.suggest_float('reg_lambda', 1e-3, 30, log=True),
                 path_smooth=S.suggest_float('path_smooth', 0, 50),
                 cat_smooth=S.suggest_float('cat_smooth', 1, 100, log=True),
                 min_data_per_group=S.suggest_int('min_data_per_group', 10, 200, log=True))
        if clf:
            p['scale_pos_weight'] = spw()
        else:
            p['objective'] = S.suggest_categorical('objective', ['regression', 'regression_l1', 'huber'])
    elif family == 'xgb':
        p = dict(n_estimators=S.suggest_int('n_estimators', 100, 3000, log=True),
                 learning_rate=S.suggest_float('learning_rate', 0.005, 0.2, log=True),
                 max_depth=S.suggest_int('max_depth', 2, 8),
                 min_child_weight=S.suggest_float('min_child_weight', 1, 50, log=True),
                 subsample=S.suggest_float('subsample', 0.5, 1.0),
                 colsample_bytree=S.suggest_float('colsample_bytree', 0.2, 1.0),
                 gamma=S.suggest_float('gamma', 1e-3, 5, log=True),
                 reg_alpha=S.suggest_float('reg_alpha', 1e-3, 10, log=True),
                 reg_lambda=S.suggest_float('reg_lambda', 1e-2, 30, log=True),
                 max_cat_to_onehot=S.suggest_int('max_cat_to_onehot', 1, 16))
        if clf:
            p['scale_pos_weight'] = spw()
        else:
            p['objective'] = S.suggest_categorical('objective', ['reg:squarederror', 'reg:absoluteerror',
                                                                 'reg:pseudohubererror'])
    elif family == 'cat':
        p = dict(iterations=S.suggest_int('iterations', 200, 2000, log=True),
                 learning_rate=S.suggest_float('learning_rate', 0.01, 0.2, log=True),
                 depth=S.suggest_int('depth', 3, 8),
                 l2_leaf_reg=S.suggest_float('l2_leaf_reg', 1, 30, log=True),
                 random_strength=S.suggest_float('random_strength', 0.1, 5, log=True),
                 bagging_temperature=S.suggest_float('bagging_temperature', 0, 2),
                 min_data_in_leaf=S.suggest_int('min_data_in_leaf', 1, 100, log=True))
        if clf:
            p['auto_class_weights'] = S.suggest_categorical('auto_class_weights', ['None', 'SqrtBalanced', 'Balanced'])
            if p['auto_class_weights'] == 'None':
                del p['auto_class_weights']
        else:
            p['loss_function'] = S.suggest_categorical('loss_function', ['RMSE', 'MAE', 'Huber:delta=1.5'])
    elif family == 'hgb':
        p = dict(learning_rate=S.suggest_float('learning_rate', 0.01, 0.3, log=True),
                 max_iter=S.suggest_int('max_iter', 100, 1500, log=True),
                 max_leaf_nodes=S.suggest_int('max_leaf_nodes', 3, 63, log=True),
                 max_depth=S.suggest_categorical('max_depth', [None, 3, 4, 6, 8]),
                 min_samples_leaf=S.suggest_int('min_samples_leaf', 5, 300, log=True),
                 l2_regularization=S.suggest_float('l2_regularization', 1e-4, 10, log=True),
                 max_features=S.suggest_float('max_features', 0.3, 1.0))
        if clf:
            p['class_weight'] = S.suggest_categorical('class_weight', [None, 'balanced'])
        else:
            p['loss'] = S.suggest_categorical('loss', ['squared_error', 'absolute_error'])
    elif family in ('rf', 'et'):
        p = dict(n_estimators=S.suggest_int('n_estimators', 200, 600, step=100),
                 max_depth=S.suggest_categorical('max_depth', [None, 6, 10, 16, 24]),
                 min_samples_leaf=S.suggest_int('min_samples_leaf', 1, 60, log=True),
                 max_features=S.suggest_float('max_features', 0.1, 0.8),
                 max_samples=S.suggest_categorical('max_samples', [None, 0.5, 0.8]) if family == 'rf' else None)
        if family == 'et':
            p.pop('max_samples')
        if clf:
            p['class_weight'] = S.suggest_categorical('class_weight', [None, 'balanced', 'balanced_subsample'])
    elif family == 'linear':
        p = dict(min_freq=S.suggest_int('min_freq', 5, 60, log=True),
                 spline=S.suggest_categorical('spline', [False, True]))
        if p['spline']:
            p['knots'] = S.suggest_int('knots', 3, 8)
        if clf:
            p.update(C=S.suggest_float('C', 1e-3, 10, log=True),
                     l1_ratio=S.suggest_categorical('l1_ratio', [0.0, 0.2, 0.5, 1.0]),
                     class_weight=S.suggest_categorical('class_weight', [None, 'balanced']))
        else:
            p['reg'] = S.suggest_categorical('reg', ['enet', 'huber'])
            p['alpha'] = S.suggest_float('alpha', 1e-5, 1, log=True)
            if p['reg'] == 'enet':
                p['l1_ratio'] = S.suggest_float('l1_ratio', 0, 1)
            else:
                p['epsilon'] = S.suggest_float('epsilon', 1.05, 2.5)
    elif family == 'mlp':
        p = dict(min_freq=S.suggest_int('min_freq', 5, 60, log=True), spline=False,
                 width=S.suggest_categorical('width', [16, 32, 64, 128, 256]),
                 layers=S.suggest_int('layers', 1, 3),
                 alpha=S.suggest_float('alpha', 1e-5, 10, log=True),
                 lr=S.suggest_float('lr', 1e-4, 1e-2, log=True),
                 batch=S.suggest_categorical('batch', [64, 128, 256, 512]))
    elif family == 'knn':
        p = dict(min_freq=S.suggest_int('min_freq', 5, 60, log=True), spline=False,
                 k=S.suggest_int('k', 10, 400, log=True),
                 weights=S.suggest_categorical('weights', ['uniform', 'distance']))
    return {'family': family, 'fe': fe, 'use_w': bool(use_w), 'p': p}


def complexity(cfg):
    """Rough rank used only to break ties (simpler first): 1 single linear, 2 single tree model, 3+ ensembles."""
    if cfg['family'] == 'ensemble':
        return 2 + len(cfg['members'])
    return 1 if cfg['family'] in ('linear', 'knn') else 2
