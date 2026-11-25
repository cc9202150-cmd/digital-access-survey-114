"""Grouped permutation importance of the best model of every variant (training data only).

  python importance.py            # all 6 variants -> importance/<variant>.csv + importance/summary.json

Method: the same 5-fold CV as run.py. In each fold the best/<variant>.py model is trained on the
training folds; then, on the validation fold, one GROUP of related columns at a time is shuffled
(rows permuted jointly, 5 repeats) and the drop of the wei2-weighted primary metric is recorded.
Grouping matters because e.g. age, age_group and v4 carry the same information: shuffling one alone
would understate how important age is. The test set is not used.
"""
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import prepare  # noqa: E402

OUT = HERE / 'importance'
REPEATS = 5

ACT = {'v9': '電子郵件', 'v10': '搜尋商品資訊', 'v11': '網購/訂餐叫車', 'v12': '網路販售', 'v13': '下載軟體',
       'v14': '網路百科', 'v15': '健康資訊', 'v16': '網路銀行', 'v17': '行動支付', 'v18': '即時通訊/網路電話',
       'v19': '線上新聞', 'v20': '線上課程', 'v21': '影音/遊戲', 'v22': '雲端儲存', 'v23': '求職',
       'v24': '遠距工作', 'v25': '修圖剪片', 'v26': '社群媒體', 'v27': '社群PO文', 'v28': '發表公共意見',
       'v29': '網路掛號', 'v30': '數位創作'}

GROUPS = [
    ('年齡', ['age', 'age_group', 'age_imputed', 'v4', 'v3_missing']),
    ('性別', ['female']),
    ('教育程度', ['v38', 'edu_label']),
    ('就業狀態／行業', ['v39', 'work_status']),
    ('工作內容（就業者）', ['v40', 'v41', 'v42', 'v43']),
    ('身心障礙', ['v37']),
    ('族群', ['v44', 'v44_missing']),
    ('居住地（縣市、鄉鎮、分區）', ['v1', 'county', 'v2', 'v2_missing', 'region', 'digital_level',
                         'area1', 'area2', 'area3', 'area4', 'area5', 'area6']),
    ('樣本來源（手機／市話）', ['sample']),
    ('生活滿意度 v34', ['v34', 'v34_missing']),
    ('跟上科技自評 v35', ['v35', 'v35_missing']),
    ('家中連網方式 v6', ['v6_1', 'conn_mobile', 'conn_fixed', 'conn_wifi', 'conn_hotspot', 'conn_free',
                    'home_no_internet']),
    ('上網經驗與頻率', ['internet_user', 'recent_user', 'v7', 'v8', 'net_freq']),
    ('網路活動總數', ['n_activities']),
    ('健康影響上網 v33', ['v33']),
    ('政府網路服務', ['v31_1', 'gov_notice', 'gov_query', 'gov_apply', 'n_gov']),
    ('未網路申辦原因', ['v32_1'] + [f'reason_{k}' for k in (1, 2, 3, 6, 7, 8, 10)]),
] + [(f'活動：{name}', [f'act_{k}']) for k, name in ACT.items()]


# coarse view: which kind of information matters (used with --coarse)
COARSE = [
    ('人口與工作特徵', prepare.DEMO),
    ('生活滿意度 v34', ['v34', 'v34_missing']),
    ('跟上科技自評 v35', ['v35', 'v35_missing']),
    ('家中連網方式 v6', prepare.HOME),
    ('上網經驗與頻率', ['internet_user', 'recent_user', 'v7', 'v8', 'net_freq']),
    ('22 項網路活動（含總數）', prepare.ACT + ['n_activities']),
    ('政府服務、申辦原因、健康', ['v31_1', 'gov_notice', 'gov_query', 'gov_apply', 'n_gov', 'v32_1', 'v33']
     + [f'reason_{k}' for k in (1, 2, 3, 6, 7, 8, 10)]),
]


def groups_for(cols, groups=None):
    cols = list(cols)
    out = [(g, [c for c in cs if c in cols]) for g, cs in (groups or GROUPS)]
    out = [(g, cs) for g, cs in out if cs]
    covered = {c for _, cs in out for c in cs}
    out += [(c, [c]) for c in cols if c not in covered]       # anything unmapped gets its own group
    return out


def load_fp(key):
    spec = importlib.util.spec_from_file_location(f'best_{key}', HERE / 'best' / f'{key}.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.fit_predict


def run(task, variant, coarse=False):
    key = f'{task}_{variant}'
    t = prepare.TASKS[task]
    metric, higher = t['metric'], t['higher']
    X, y, w, *_ = prepare.load(task, variant)
    fp = load_fp(key)
    G = groups_for(X.columns, COARSE if coarse else None)
    if coarse:
        key += '_coarse'
    splits = (StratifiedKFold(5, shuffle=True, random_state=0).split(X, y) if t['kind'] == 'clf'
              else KFold(5, shuffle=True, random_state=0).split(X))
    rng = np.random.default_rng(0)
    rows, base_scores = [], []
    t0 = time.time()
    for k, (tr, va) in enumerate(splits):
        Xv = X.iloc[va].reset_index(drop=True)
        n = len(Xv)
        blocks, meta = [Xv], []
        for g, cols in G:
            for r in range(REPEATS):
                Xp = Xv.copy()
                Xp[cols] = Xv[cols].iloc[rng.permutation(n)].reset_index(drop=True)
                blocks.append(Xp)
                meta.append((g, r))
        # one fit per fold; the model predicts the original and every shuffled copy in one call
        pred = np.asarray(fp(task, variant, X.iloc[tr].reset_index(drop=True), y[tr], w[tr],
                             pd.concat(blocks, ignore_index=True)), float)

        def sc(p):
            return prepare.score(task, y[va], p, w[va])[metric]

        base = sc(pred[:n])
        base_scores.append(base)
        for i, (g, r) in enumerate(meta):
            s = sc(pred[(i + 1) * n:(i + 2) * n])
            rows.append({'fold': k, 'group': g, 'repeat': r, 'drop': (base - s) if higher else (s - base)})
        print(f'{key} fold {k}: {metric}={base:.4f} ({time.time() - t0:.0f}s)', flush=True)
    df = pd.DataFrame(rows)
    per_fold = df.groupby(['group', 'fold'])['drop'].mean().unstack()
    res = pd.DataFrame({'drop_mean': per_fold.mean(axis=1), 'drop_sd_folds': per_fold.std(axis=1),
                        'columns': [', '.join(dict(G)[g]) for g in per_fold.index]})
    res = res.sort_values('drop_mean', ascending=False)
    res['share_of_positive'] = res.drop_mean.clip(lower=0) / res.drop_mean.clip(lower=0).sum()
    OUT.mkdir(exist_ok=True)
    res.to_csv(OUT / f'{key}.csv', encoding='utf-8-sig')
    return {'key': key, 'metric': metric, 'higher': higher, 'cv_base': float(np.mean(base_scores)),
            'groups': [{'group': g, 'drop': float(r.drop_mean), 'sd': float(r.drop_sd_folds),
                        'share': float(r.share_of_positive)} for g, r in res.iterrows()]}


if __name__ == '__main__':
    coarse = '--coarse' in sys.argv
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    todo = [a.split('_') for a in args] or [(t, v) for t in prepare.TASKS for v in prepare.TASKS[t]['variants']]
    summary = {}
    for t, v in todo:
        r = run(t, v, coarse)
        summary[r['key']] = r
    p = OUT / 'summary.json'
    old = json.loads(p.read_text(encoding='utf-8')) if p.exists() else {}
    old.update(summary)
    p.write_text(json.dumps(old, indent=1, ensure_ascii=False), encoding='utf-8')
