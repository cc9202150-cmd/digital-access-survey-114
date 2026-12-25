"""一對其他群檢定：每群 vs 其他三群合併，差距 95% CI、Cohen h、Bonferroni p（22 活動 x 4 群）。於專案根目錄執行。"""
import sys, io, contextlib
from unittest.mock import MagicMock; sys.modules['seaborn'] = MagicMock()
import matplotlib; matplotlib.use('Agg')
import numpy as np, pandas as pd
from scipy.stats import chi2_contingency
src = open('autoresearch/_report1_cells.py', encoding='utf-8').read().split('# ===== cell 26')[0]
src = src.replace("Path('..')", "Path('release')").replace("fig.savefig(FIG / f'{name}.png', bbox_inches='tight', facecolor='white')", "pass")
src = '\n'.join(l for l in src.split('\n') if '.style' not in l)
g = {'__name__': 'x', 'display': lambda *a, **k: None}
with contextlib.redirect_stdout(io.StringIO()):
    exec(compile(src, 'cells', 'exec'), g)
u, ACTB, ACT = g['u'], g['ACTB'], g['ACT']
cols = list(ACTB.values()); cl = u.cluster.values; rows = []
for j in range(4):
    for c in cols:
        a, b = u.loc[cl == j, c], u.loc[cl != j, c]; p1, p0 = a.mean(), b.mean(); d = p1 - p0
        se = np.sqrt(p1 * (1 - p1) / len(a) + p0 * (1 - p0) / len(b))
        p = chi2_contingency([[a.sum(), len(a) - a.sum()], [b.sum(), len(b) - b.sum()]])[1]
        h = 2 * np.arcsin(np.sqrt(p1)) - 2 * np.arcsin(np.sqrt(p0))
        rows.append((f'C{j}', ACT[c.replace('act_', '')], p1 * 100, p0 * 100, d * 100, 1.96 * se * 100, min(p * 88, 1), h))
r = pd.DataFrame(rows, columns=['群', '活動', '本群', '其他', '差', 'CI半寬', 'p_bonf', 'h'])
print(r.round(3).to_string()); print('max CI half', r['CI半寬'].max().round(2), ' n |h|>0.8:', (r.h.abs() > 0.8).sum())
r.to_csv('autoresearch/kmeans_ovr.csv', index=False, encoding='utf-8-sig')
