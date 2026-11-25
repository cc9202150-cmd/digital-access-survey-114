"""Draw importance/importance.png (top groups per variant) from importance/summary.json."""
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
S = json.loads((HERE / 'importance' / 'summary.json').read_text(encoding='utf-8'))
TITLES = {'T1_a': 'T1_a 沒上網（不含 v6）', 'T1_b': 'T1_b 沒上網（含 v6）',
          'T2_a': 'T2_a 行動支付（人口特徵）', 'T2_b': 'T2_b 行動支付（＋網路行為）',
          'T3_a': 'T3_a 跟上科技（人口特徵）', 'T3_b': 'T3_b 跟上科技（＋網路行為）'}
UNIT = {'pr_auc': 'PR-AUC 下降', 'roc_auc': 'ROC-AUC 下降', 'mae': 'MAE 上升'}
BAR, INK, MUTED, GRID, SURFACE = '#2a78d6', '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'
TOP = 10

plt.rcParams.update({'font.family': ['Microsoft JhengHei', 'Microsoft YaHei', 'sans-serif'],
                     'axes.unicode_minus': False})
fig, axes = plt.subplots(3, 2, figsize=(13, 13.5), facecolor=SURFACE)
for ax, key in zip(axes.ravel(), TITLES):
    r = S[key]
    g = r['groups'][:TOP][::-1]
    names, vals, sds = [x['group'] for x in g], [x['drop'] for x in g], [x['sd'] for x in g]
    ax.set_facecolor(SURFACE)
    ax.barh(names, vals, height=0.6, color=BAR, xerr=sds, error_kw=dict(ecolor=MUTED, lw=1, capsize=0))
    vmax = max(v + s for v, s in zip(vals, sds))
    for y, (v, s) in enumerate(zip(vals, sds)):
        ax.text(v + s + vmax * 0.015, y, f'{v:.3f}', va='center', fontsize=8.5, color=MUTED)
    ax.set_xlim(min(0, min(vals)) * 1.1, vmax * 1.18)
    ax.set_title(f"{TITLES[key]}　{r['metric'].upper().replace('_', '-')} {r['cv_base']:.3f}",
                 loc='left', fontsize=11.5, color=INK, fontweight='bold')
    ax.set_xlabel(f"打亂該組變項後的 {UNIT[r['metric']]}", fontsize=9, color=MUTED)
    ax.tick_params(axis='y', labelsize=9.5, colors=INK, length=0)
    ax.tick_params(axis='x', labelsize=8, colors=MUTED)
    ax.grid(axis='x', color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ('top', 'right', 'left'):
        ax.spines[s].set_visible(False)
    ax.spines['bottom'].set_color(GRID)
fig.suptitle('各任務最佳模型的特徵重要性（分組 permutation importance，5 折交叉驗證，wei2 加權；細線＝各折標準差）',
             fontsize=12.5, color=INK, x=0.01, ha='left', y=0.995)
fig.tight_layout(rect=(0, 0, 1, 0.98))
out = HERE / 'importance' / 'importance.png'
fig.savefig(out, dpi=160, facecolor=SURFACE)
print(out)
