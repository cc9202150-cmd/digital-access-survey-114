"""K-means 分群檢定：各活動卡方、群名依據的相鄰群比較、種子與 bootstrap 穩定度、人口特徵外部驗證。於專案根目錄執行： .venv/Scripts/python autoresearch/kmeans_tests.py"""
import sys, io, contextlib
from unittest.mock import MagicMock; sys.modules['seaborn'] = MagicMock()
import matplotlib; matplotlib.use('Agg')
import numpy as np, pandas as pd
from scipy.stats import chi2_contingency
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
cl = u.cluster.values; n = len(u)

# 1. omnibus chi-square per activity (4 x 2), Bonferroni over 22
rows = []
for c in cols:
    tab = pd.crosstab(cl, u[c].values)
    chi2, p, dof, _ = chi2_contingency(tab)
    V = np.sqrt(chi2 / (n * (min(tab.shape) - 1)))
    rows.append((name[c], chi2, min(p * len(cols), 1), V))
om = pd.DataFrame(rows, columns=['活動', 'chi2', 'p_bonf', 'CramerV']).sort_values('CramerV', ascending=False)
print('== 1. omnibus'); print(om.round(3).to_string(index=False))

# 2. naming claims: adjacent-group 2x2 tests, difference + 95% CI, Cohen's h
claims = [(1, 0, ['健康資訊', '線上新聞']), (1, 0, ['網路銀行', '行動支付']),
          (2, 1, ['網路銀行', '行動支付', '網購/訂餐叫車']), (2, 1, ['健康資訊', '線上新聞']),
          (3, 2, ['下載軟體', '修圖剪片', '社群PO文', '網路百科', '雲端儲存', '電子郵件', '遠距工作'])]
inv = {v: k for k, v in name.items()}
m = sum(len(a) for *_, a in claims)
rows = []
for a, b, acts in claims:
    for act in acts:
        x1 = u.loc[cl == a, inv[act]]; x0 = u.loc[cl == b, inv[act]]
        p1, p0 = x1.mean(), x0.mean(); d = p1 - p0
        se = np.sqrt(p1 * (1 - p1) / len(x1) + p0 * (1 - p0) / len(x0))
        tab = [[x1.sum(), len(x1) - x1.sum()], [x0.sum(), len(x0) - x0.sum()]]
        p = chi2_contingency(tab)[1]
        h = 2 * np.arcsin(np.sqrt(p1)) - 2 * np.arcsin(np.sqrt(p0))
        rows.append((f'C{a} vs C{b}', act, p1 * 100, p0 * 100, d * 100, (d - 1.96 * se) * 100, (d + 1.96 * se) * 100, min(p * m, 1), h))
pw = pd.DataFrame(rows, columns=['比較', '活動', 'pA%', 'pB%', '差', 'CI低', 'CI高', 'p_bonf', 'h'])
print('== 2. claims'); print(pw.round(3).to_string(index=False))

# 3. stability
ref = KMeans(K, n_init=20, random_state=0).fit(Xu).labels_
ari_seed = [adjusted_rand_score(ref, KMeans(K, n_init=20, random_state=s).fit(Xu).labels_) for s in range(1, 21)]
ari_single = [adjusted_rand_score(ref, KMeans(K, n_init=1, random_state=s).fit(Xu).labels_) for s in range(1, 21)]
print('== 3a. seed ARI n_init=20', np.round([min(ari_seed), np.mean(ari_seed)], 3), ' n_init=1', np.round([min(ari_single), np.mean(ari_single)], 3))
rng = np.random.default_rng(0); B = 50
ari_b, jac = [], np.zeros((B, K))
for b in range(B):
    idx = rng.choice(n, n, replace=True)
    km = KMeans(K, n_init=10, random_state=b).fit(Xu[idx])
    lab = km.predict(Xu)
    ari_b.append(adjusted_rand_score(cl, lab))
    for k in range(K):
        A = cl == k
        jac[b, k] = max(((A & (lab == j)).sum() / (A | (lab == j)).sum()) for j in range(K))
print('== 3b. bootstrap ARI mean %.3f  min %.3f  [2.5%%,97.5%%] %s' % (np.mean(ari_b), np.min(ari_b), np.round(np.percentile(ari_b, [2.5, 97.5]), 3)))
print('   Jaccard per cluster mean', np.round(jac.mean(0), 3), ' min', np.round(jac.min(0), 3))
# 4. demographics differ (external validation)
from scipy.stats import kruskal
for v in ['age', 'v38', 'v35_imp']:
    s = u[[v, 'cluster']].dropna()
    print('== 4.', v, 'Kruskal H=%.0f p=%.1e' % kruskal(*[s.loc[s.cluster == k, v] for k in range(K)]),
          'eps2=%.3f' % (kruskal(*[s.loc[s.cluster == k, v] for k in range(K)])[0] / (len(s) - 1)))
