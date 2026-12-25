"""K-means 群名依據：8 類用途雷達圖（k=3 vs k=4）、一對其他群的特徵活動、所有群兩兩最大差異、k=3/k=4 穩定度。
於專案根目錄執行： .venv/Scripts/python autoresearch/kmeans_radar.py"""
import sys, io, contextlib, json
from unittest.mock import MagicMock; sys.modules['seaborn'] = MagicMock()
import matplotlib; matplotlib.use('Agg')
import numpy as np, pandas as pd
from itertools import combinations
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
src = open('autoresearch/_report1_cells.py', encoding='utf-8').read().split('# ===== cell 26')[0]
src = src.replace("Path('..')", "Path('release')").replace("fig.savefig(FIG / f'{name}.png', bbox_inches='tight', facecolor='white')", "pass")
src = '\n'.join(l for l in src.split('\n') if '.style' not in l)
g = {'__name__': 'x', 'display': lambda *a, **k: None}
with contextlib.redirect_stdout(io.StringIO()):
    exec(compile(src, 'cells', 'exec'), g)
u, Xu, ACTB, ACT, K = g['u'], g['Xu'], g['ACTB'], g['ACT'], g['K']
cols = list(ACTB.values()); name = {c: ACT[c.replace('act_', '')] for c in cols}
print('cols', [name[c] for c in cols]); print('Xu', Xu.shape)
CAT = {'通訊社群': ['v18', 'v26'], '影音閱讀': ['v21', 'v19'], '資訊查詢': ['v15', 'v10', 'v14'],
       '購物掛號': ['v11', 'v29'], '金融支付': ['v16', 'v17'], '檔案工具': ['v9', 'v13', 'v22', 'v25'],
       '工作學習': ['v20', 'v23', 'v24'], '創作發言': ['v27', 'v28', 'v30', 'v12']}
assert sorted(v for vs in CAT.values() for v in vs) == sorted(c.replace('act_', '') for c in cols)
lab4 = u.cluster.values
lab3 = KMeans(3, n_init=20, random_state=0).fit(Xu).labels_
# order k=3 groups by activity count
nact = u[cols].sum(1).values
o3 = np.argsort([nact[lab3 == k].mean() for k in range(3)]); lab3 = np.argsort(o3)[lab3]
def prof(lab, k):
    act = pd.DataFrame({name[c]: [u.loc[lab == j, c].mean() * 100 for j in range(k)] for c in cols})
    cat = pd.DataFrame({ct: [u.loc[lab == j, ['act_' + v for v in vs]].values.mean() * 100 for j in range(k)] for ct, vs in CAT.items()})
    return act, cat
a4, c4 = prof(lab4, 4); a3, c3 = prof(lab3, 3)
n4 = np.bincount(lab4); n3 = np.bincount(lab3)
print('n4', n4, 'n3', n3)
print('== k=4 categories'); print(c4.round(0).to_string())
print('== k=3 categories'); print(c3.round(0).to_string())
print('== crosstab k3 x k4'); print(pd.crosstab(lab3, lab4))
# one-vs-rest: each cluster vs the average of the other clusters (rate difference + Cohen h)
h = lambda p, q: 2 * np.arcsin(np.sqrt(p / 100)) - 2 * np.arcsin(np.sqrt(q / 100))
print('== one vs rest (k=4), top +/- by h')
ovr = {}
for j in range(4):
    rest = pd.Series({name[c]: u.loc[lab4 != j, c].mean() * 100 for c in cols})
    d = pd.DataFrame({'this': a4.loc[j], 'rest': rest}); d['diff'] = d.this - d.rest; d['h'] = h(d.this, d.rest)
    d = d.sort_values('h'); ovr[j] = d
    print(f'C{j} (n={n4[j]})'); print(pd.concat([d.head(3), d.tail(4)]).round(2).to_string())
print('== pairwise: biggest-gap activities (k=4)')
for a, b in combinations(range(4), 2):
    d = (a4.loc[a] - a4.loc[b]); top = d.abs().sort_values(ascending=False).head(3)
    print(f'C{a} vs C{b}:', ', '.join(f'{k} {a4.loc[a,k]:.0f} vs {a4.loc[b,k]:.0f}' for k in top.index),
          '| mean |diff|', round(d.abs().mean(), 1))
print('== demographics')
for lab, k, nm in [(lab4, 4, 'k4'), (lab3, 3, 'k3')]:
    print(nm, [(round(u.loc[lab == j, 'age'].mean(), 1), round(nact[lab == j].mean(), 1)) for j in range(k)])
# stability k=3 vs k=4
rng = np.random.default_rng(0); res = {}
for k in (3, 4):
    ref = KMeans(k, n_init=20, random_state=0).fit(Xu).labels_
    s = [adjusted_rand_score(ref, KMeans(k, n_init=20, random_state=r).fit(Xu).labels_) for r in range(1, 21)]
    s1 = [adjusted_rand_score(ref, KMeans(k, n_init=1, random_state=r).fit(Xu).labels_) for r in range(1, 21)]
    bs = []
    for b in range(50):
        idx = rng.choice(len(Xu), len(Xu), replace=True)
        bs.append(adjusted_rand_score(ref, KMeans(k, n_init=10, random_state=b).fit(Xu[idx]).predict(Xu)))
    res[k] = dict(seed_mean=np.mean(s), seed_min=np.min(s), single_min=np.min(s1), single_mean=np.mean(s1),
                  boot_mean=np.mean(bs), boot_lo=np.percentile(bs, 2.5), boot_hi=np.percentile(bs, 97.5))
    print('stability k', k, {a: round(v, 3) for a, v in res[k].items()})
pd.to_pickle(dict(c4=c4, c3=c3, a4=a4, a3=a3, n4=n4, n3=n3, ovr=ovr, stab=res), 'autoresearch/kmeans_radar.pkl')
