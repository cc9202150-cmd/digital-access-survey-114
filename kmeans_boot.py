"""k=3 與 k=4 的重抽樣穩定度（同一批 200 份 bootstrap 樣本，報告表 21 與 10.6 節）。
於專案根目錄執行： .venv/Scripts/python autoresearch/kmeans_boot.py"""
import sys, io, contextlib
from unittest.mock import MagicMock; sys.modules['seaborn'] = MagicMock()
import matplotlib; matplotlib.use('Agg')
import numpy as np
from joblib import Parallel, delayed
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

B = 200


def one(X, ref, idx, b):
    ari, jac = {}, None
    for k in (3, 4):
        lab = KMeans(k, n_init=10, random_state=b).fit(X[idx]).predict(X)
        ari[k] = adjusted_rand_score(ref[k], lab)
        if k == 4:
            jac = [max(((ref[4] == q) & (lab == r)).sum() / ((ref[4] == q) | (lab == r)).sum() for r in range(4)) for q in range(4)]
    return ari[3], ari[4], jac


if __name__ == '__main__':
    src = open('autoresearch/_report1_cells.py', encoding='utf-8').read().split('# ===== cell 26')[0]
    src = src.replace("Path('..')", "Path('release')").replace("fig.savefig(FIG / f'{name}.png', bbox_inches='tight', facecolor='white')", "pass")
    src = '\n'.join(l for l in src.split('\n') if '.style' not in l)
    g = {'__name__': 'x', 'display': lambda *a, **k: None}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(src, 'cells', 'exec'), g)
    X, cl = np.asarray(g['Xu']), g['u'].cluster.values
    ref = {k: KMeans(k, n_init=20, random_state=0).fit(X).labels_ for k in (3, 4)}
    rng = np.random.default_rng(0)
    idx = [rng.choice(len(X), len(X), replace=True) for _ in range(B)]
    res = Parallel(n_jobs=4)(delayed(one)(X, ref, i, b) for b, i in enumerate(idx))
    for k, a in ((3, [r[0] for r in res]), (4, [r[1] for r in res])):
        print(f'k={k} ARI mean {np.mean(a):.3f}  95% [{np.percentile(a, 2.5):.3f}, {np.percentile(a, 97.5):.3f}]  min {min(a):.3f}')
    J = np.array([r[2] for r in res])
    for q in sorted(range(4), key=lambda q: cl[ref[4] == q][0]):
        print(f'C{cl[ref[4] == q][0]} Jaccard mean {J[:, q].mean():.3f}  min {J[:, q].min():.3f}')
