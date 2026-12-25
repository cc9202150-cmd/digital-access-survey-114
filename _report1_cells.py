# ===== cell 1 =====
import warnings, logging; warnings.filterwarnings('ignore'); logging.getLogger('matplotlib.font_manager').setLevel(logging.ERROR)
import numpy as np, pandas as pd, pyreadstat
import matplotlib.pyplot as plt, matplotlib as mpl, seaborn as sns
from pathlib import Path

mpl.rcParams['font.sans-serif'] = ['WenQuanYi Zen Hei', 'Microsoft JhengHei', 'PingFang TC', 'Noto Sans CJK TC', 'Arial Unicode MS']
mpl.rcParams['axes.unicode_minus'] = False
mpl.rcParams.update({'figure.dpi': 110, 'savefig.dpi': 150, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.color': '#e6e5e0', 'grid.linewidth': 0.6, 'axes.axisbelow': True,
                     'axes.edgecolor': '#8a8984', 'axes.labelcolor': '#52514e', 'xtick.color': '#52514e', 'ytick.color': '#52514e',
                     'axes.titleweight': 'bold', 'axes.titlesize': 12})
PAL = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#6250d6', '#e34948']
BLUE = PAL[0]
SEQ = sns.light_palette('#1f5fae', as_cmap=True)
DIV = sns.blend_palette(['#c2410c', '#f0efec', '#1f5fae'], as_cmap=True)

DATA = Path('..')          # 原始資料所在資料夾
OUT = Path('.'); FIG = OUT / 'figures'; FIG.mkdir(exist_ok=True)
def save(fig, name):
    fig.savefig(FIG / f'{name}.png', bbox_inches='tight', facecolor='white')
    plt.show()

raw, meta = pyreadstat.read_sav(DATA / 'data114_1.sav')
csv = pd.read_csv(DATA / 'data114_1.csv', encoding='utf-8-sig', na_values=[' ', ''])
print('SAV 維度:', raw.shape, '｜ CSV 維度:', csv.shape)
print('CSV 與 SAV 內容完全一致:', bool((csv.fillna(-1).values == raw.fillna(-1).values).all()))
LBL = meta.column_names_to_labels
VAL = meta.variable_value_labels

# ===== cell 2 =====
prof = pd.DataFrame({
    '題目': [LBL[c][:38] for c in raw.columns],
    '空白(NaN)': raw.isna().sum(),
    '97': (raw == 97).sum(), '98': (raw == 98).sum(), '998': (raw == 998).sum(),
    '相異值數': raw.nunique(), '最小': raw.min(), '最大': raw.max()})
prof.to_csv(OUT / 'codebook_profile.csv', encoding='utf-8-sig')
prof

# ===== cell 3 =====
dup = raw[raw.duplicated(keep=False)]
print('完全重複的列（含第一次出現）:', len(dup), '｜ 多餘的重複列:', raw.duplicated().sum())
dup[['sample', 'v1', 'v2', 'v3', 'v4', 'v5', 'v7', 'v45', 'wei2']].sort_values(['v1', 'v2', 'v3'])

# ===== cell 4 =====
df = raw.drop_duplicates().reset_index(drop=True).copy()
print('刪除重複後:', df.shape)

# ===== cell 5 =====
chk = {}
chk['v5=2(沒上網) ⇔ v7 空白'] = ((df.v5 == 2) == df.v7.isna()).all()
nonuser_3m = df.v5.eq(2) | df.v7.isin([2, 3, 98])
chk['近3個月未上網 ⇔ v8–v10、v12–v29 空白'] = (nonuser_3m == df.v9.isna()).all()
nonuser_1y = df.v5.eq(2) | df.v7.isin([3, 98])
chk['近1年未上網 ⇔ v11、v30、v31 空白'] = (nonuser_1y == df.v11.isna()).all() and (nonuser_1y == df.v31_1.isna()).all()
chk['v31 已勾「網路申辦(3)」⇔ v32 空白(不需回答原因)'] = (
    df[~nonuser_1y][['v31_1', 'v31_2', 'v31_3']].eq(3).any(axis=1) == df[~nonuser_1y].v32_1.isna()).all()
chk['v36 只問 12–19 歲 (v4∈{1,2})'] = (df.v4.isin([1, 2]) == df.v36.notna()).all()
notwork = df.v39.isin([20, 21, 22, 23, 96, 98])
chk['非就業者 ⇔ v40–v43 空白'] = (notwork == df.v40.isna()).all()
chk['v33 空白 ⇔ 沒上網經驗'] = (df.v5.eq(2) == df.v33.isna()).all()
pd.Series(chk, name='是否成立').to_frame()

# ===== cell 6 =====
MISS = {c: [98] for c in ['v6_1', 'v7', 'v8', 'v9', 'v13', 'v14', 'v15', 'v16', 'v22', 'v28', 'v32_1',
                         'v33', 'v34', 'v35', 'v37', 'v38', 'v39', 'v40', 'v42', 'v43', 'v44', 'area6']}
MISS.update({'v2': [998], 'v3': [998], 'v41': [998], 'area1': [8], 'area3': [8], 'area4': [8], 'area5': [8]})
# 其他題目雖然編碼簿中有 98 選項，但實際資料沒有出現，一併處理
for c in ['v10','v11','v12','v17','v18','v19','v20','v21','v23','v24','v25','v26','v27','v29','v30']:
    MISS[c] = [98]

d = df.copy()
true_missing = {}
for c, codes in MISS.items():
    m = d[c].isin(codes)
    true_missing[c] = int(m.sum())
    d.loc[m, c] = np.nan
# area6: 金馬地區原本空白，是抽樣設計而非缺失 → 類別 9
d['area6'] = np.where(df.area6.isna(), 9, d.area6)
tm = pd.Series(true_missing)
tm = tm[tm > 0].sort_values(ascending=False)
print('含「真正缺失」(拒答/不知道) 的變數：')
(tm.to_frame('筆數').assign(比例=lambda x: (x['筆數'] / len(d)).map('{:.2%}'.format)))

# ===== cell 7 =====
d['age_raw'] = 114 - d.v3          # 民國 114 年調查，年次 → 實歲
g = d.dropna(subset=['age_raw']).groupby('v4').age_raw.agg(['min', 'max', 'median', 'count'])
g.index = [VAL['v4'][i] for i in g.index]
print('年次換算年齡 vs. 自報年齡區間 (v4)：'); display(g)
print('年齡超過 100 歲：', (d.age_raw > 100).sum(), '筆；最大', d.age_raw.max())
print('v34/v35 範圍：', d.v34.min(), d.v34.max(), '/', d.v35.min(), d.v35.max())
print('v41 範圍：', d.v41.min(), d.v41.max())
print('權數為 0 的筆數：', (d.wei2 == 0).sum())
display(df.loc[df.wei2 == 0, ['v1', 'v2', 'v4', 'v45', 'wei', 'wei2']])

# ===== cell 8 =====
agegrp = d.v4.map(VAL['v4'])
order = [VAL['v4'][i] for i in range(1, 11)]
mr = pd.DataFrame({c: d[c].isna().groupby(agegrp).mean() for c in ['v3', 'v34', 'v35', 'v44', 'v37']}).loc[order] * 100
mr.columns = ['v3 出生年次', 'v34 生活滿意度', 'v35 跟上科技自評', 'v44 族群', 'v37 身心障礙']

fig, ax = plt.subplots(figsize=(9, 4.2))
for i, col in enumerate(mr.columns):
    ax.plot(range(10), mr[col], marker='o', ms=6, lw=2, color=PAL[i], label=col)
    ax.annotate(col.split()[0], (9, mr[col].iloc[-1]), xytext=(6, 0), textcoords='offset points', va='center', fontsize=9, color='#52514e')
ax.set_xticks(range(10)); ax.set_xticklabels(order, rotation=30)
ax.set_ylabel('拒答／不知道比例 (%)'); ax.set_title('圖 1　拒答率隨年齡上升：缺失機制為 MAR，而非完全隨機')
ax.legend(frameon=False, ncol=2)
save(fig, 'fig01_missing_by_age')

from scipy.stats import chi2_contingency
for c in ['v34', 'v35', 'v3']:
    t = pd.crosstab(d[c].isna(), d.v4); chi, p, *_ = chi2_contingency(t)
    print(f'{c} 是否缺失 × 年齡組：χ² = {chi:.1f}, p = {p:.2e}')

# ===== cell 9 =====
def mode_by(s, by):
    # 分組眾數補值；若某組全缺失則退回整體眾數
    fill = s.groupby(by).transform(lambda x: x.mode().iloc[0] if x.notna().any() else np.nan)
    return s.fillna(fill).fillna(s.mode().iloc[0])

c = d.copy()
# 缺失旗標（第二次報告建模可作為特徵）
for col in ['v3', 'v34', 'v35', 'v44', 'v2']:
    c[f'{col}_missing'] = d[col].isna().astype(int)

# 年齡
med_age = d.groupby('v4').age_raw.median()
c['age'] = d.age_raw.fillna(d.v4.map(med_age))
c['age_imputed'] = d.age_raw.isna().astype(int)

# 統計區域
for a in ['area1', 'area3', 'area4', 'area5']:
    c[a] = mode_by(d[a], d.v1)
# 教育、族群、身心障礙
c['v38'] = mode_by(d.v38, [d.v4, d.v45])
c['v44'] = mode_by(d.v44, d.v1)
c['v37'] = d.v37.fillna(d.v37.mode().iloc[0])
c['v39'] = d.v39.fillna(96)
# 上網相關，只對「有被問到」的人補
asked_v6 = d.v5.eq(1)
c.loc[asked_v6, 'v6_1'] = mode_by(d.loc[asked_v6, 'v6_1'], d.loc[asked_v6, 'v4'])
c.loc[asked_v6, 'v7'] = mode_by(d.loc[asked_v6, 'v7'], d.loc[asked_v6, 'v4'])
asked_3m = c.v7.eq(1)
for col in ['v8', 'v9', 'v13', 'v14', 'v15', 'v16', 'v22', 'v28']:
    c.loc[asked_3m, col] = mode_by(d.loc[asked_3m, col], d.loc[asked_3m, 'v4'])
asked_32 = d.v32_1.notna() | df.v32_1.eq(98)
c.loc[asked_32, 'v32_1'] = mode_by(d.loc[asked_32, 'v32_1'], d.loc[asked_32, 'v4'])
# v41：同職務中位數
worker = d.v40.notna() | df.v40.eq(98)
c.loc[worker, 'v40'] = d.loc[worker, 'v40'].fillna(96)
c.loc[worker, 'v41'] = d.loc[worker, 'v41'].fillna(d.loc[worker].groupby('v40').v41.transform('median')).fillna(d.v41.median())
# 意見題：不知道保留為類別 98 / 97
c['v33'] = df.v33
c.loc[worker, 'v42'] = df.loc[worker, 'v42']
c.loc[worker, 'v43'] = mode_by(d.loc[worker, 'v43'], d.loc[worker, 'v4'])
print('完成類別變數補值')

# ===== cell 10 =====
ACT = {'v9': '電子郵件', 'v10': '搜尋商品資訊', 'v11': '網購/訂餐叫車', 'v12': '網路販售', 'v13': '下載軟體',
       'v14': '網路百科', 'v15': '健康資訊', 'v16': '網路銀行', 'v17': '行動支付', 'v18': '即時通訊/網路電話',
       'v19': '線上新聞', 'v20': '線上課程', 'v21': '影音/遊戲', 'v22': '雲端儲存', 'v23': '求職',
       'v24': '遠距工作', 'v25': '修圖剪片', 'v26': '社群媒體', 'v27': '社群PO文', 'v28': '發表公共意見',
       'v29': '網路掛號', 'v30': '數位創作'}
act_cols = list(ACT)
ACTB = {k: f'act_{k}' for k in ACT}

for k in act_cols:                                # 1=有 → 1；2=沒有、97=沒工作、跳答 → 0
    c[ACTB[k]] = c[k].eq(1).astype(int)
c['n_activities'] = c[list(ACTB.values())].sum(axis=1)     # 數位活動廣度 0–22

c['internet_user'] = c.v5.eq(1).astype(int)
c['recent_user'] = c.v7.eq(1).astype(int)
c['net_freq'] = c.v8.map({1: 5, 2: 4, 3: 3, 4: 2, 5: 1}).fillna(0)   # 0=近3個月沒上網 … 5=天天且長時間

v6 = c[['v6_1', 'v6_2', 'v6_3', 'v6_4', 'v6_5']]
for code_, name in {1: 'conn_mobile', 2: 'conn_fixed', 3: 'conn_wifi', 4: 'conn_hotspot', 5: 'conn_free'}.items():
    c[name] = v6.eq(code_).any(axis=1).astype(int)
c['home_no_internet'] = c.v6_1.eq(97).astype(int)

v31 = c[['v31_1', 'v31_2', 'v31_3']]
c['gov_notice'] = v31.eq(1).any(axis=1).astype(int)
c['gov_query'] = v31.eq(2).any(axis=1).astype(int)
c['gov_apply'] = v31.eq(3).any(axis=1).astype(int)
c['n_gov'] = c[['gov_notice', 'gov_query', 'gov_apply']].sum(axis=1)

v32 = c[['v32_1', 'v32_2', 'v32_3']]
REASON = {1: '他人代辦', 2: '沒有需求', 3: '偏好親自', 6: '不知如何申辦', 7: '程序太複雜', 8: '沒有憑證', 10: '擔心不安全'}
for code_, name in REASON.items():
    c[f'reason_{code_}'] = v32.eq(code_).any(axis=1).astype(int)

# 工作狀態（將 25 類行業精簡）
c['work_status'] = np.select([c.v39.between(1, 19), c.v39.eq(20), c.v39.eq(21), c.v39.eq(22), c.v39.eq(23)],
                             ['就業', '家管', '學生', '求職中', '退休'], '其他/未知')
c['female'] = c.v45.eq(2).astype(int)
c['age_group'] = c.v4.map(VAL['v4'])
EDU = {1: '不識字', 2: '自修', 3: '小學', 4: '國中', 5: '高中職', 6: '專科', 7: '大學', 8: '研究所'}
c['edu_label'] = c.v38.map(EDU)
c['county'] = c.v1.map(VAL['v1'])
c['region'] = c.area2.map(VAL['area2'])
c['digital_level'] = c.area3.map(VAL['area3'])
print(c[['age', 'n_activities', 'net_freq', 'n_gov']].describe().round(2))

# ===== cell 11 =====
from sklearn.experimental import enable_iterative_imputer  # noqa
from sklearn.impute import KNNImputer, IterativeImputer, SimpleImputer
from sklearn.preprocessing import StandardScaler

aux = ['age', 'female', 'v38', 'net_freq', 'n_activities', 'n_gov', 'internet_user', 'area3', 'home_no_internet']
X = c[aux + ['v34', 'v35']].copy()
mu, sd = X.mean(), X.std()
Z = (X - mu) / sd

res = {}
res['平均數補值'] = SimpleImputer(strategy='mean').fit_transform(X)[:, -2:]
res['KNN (k=10)'] = (KNNImputer(n_neighbors=10, weights='distance').fit_transform(Z) * sd.values + mu.values)[:, -2:]
res['迭代迴歸'] = (IterativeImputer(random_state=0, max_iter=20).fit_transform(Z) * sd.values + mu.values)[:, -2:]
for k in res: res[k] = np.clip(np.round(res[k]), 0, 10)

old = c.v4.eq(10)
rows = []
for k, v in res.items():
    rows.append({'方法': k, 'v35 全體平均': v[:, 1].mean(), 'v35 75歲以上平均': v[old, 1].mean(),
                 'v35 被補值者平均': v[c.v35_missing.eq(1), 1].mean(), 'v34 被補值者平均': v[c.v34_missing.eq(1), 0].mean()})
rows.insert(0, {'方法': '只用觀察值（未補）', 'v35 全體平均': d.v35.mean(), 'v35 75歲以上平均': d.v35[old].mean(),
                'v35 被補值者平均': np.nan, 'v34 被補值者平均': np.nan})
cmp_tbl = pd.DataFrame(rows).set_index('方法').round(2); cmp_tbl

# ===== cell 12 =====
# 交叉驗證：把已知的 v35 隨機遮蔽 10%（依年齡加權，模擬 MAR），看哪個方法還原得最準
rng = np.random.default_rng(42)
obs_idx = np.where(c.v35_missing.eq(0))[0]
p = c.v4.iloc[obs_idx].map(d.v35.isna().groupby(d.v4).mean()).values; p = p / p.sum()
mask = rng.choice(obs_idx, size=int(0.1 * len(obs_idx)), replace=False, p=p)
Zm = Z.copy(); Zm.iloc[mask, -1] = np.nan
truth = X.v35.values[mask]
ev = {}
Xm = X.copy(); Xm.iloc[mask, -1] = np.nan
ev['平均數補值'] = SimpleImputer().fit_transform(Xm)[mask, -1]
ev['KNN (k=10)'] = (KNNImputer(n_neighbors=10, weights='distance').fit_transform(Zm) * sd.values + mu.values)[mask, -1]
ev['迭代迴歸'] = (IterativeImputer(random_state=0, max_iter=20).fit_transform(Zm) * sd.values + mu.values)[mask, -1]
cv = pd.DataFrame({k: {'MAE': np.abs(np.clip(np.round(v), 0, 10) - truth).mean(),
                       'RMSE': np.sqrt(((np.clip(v, 0, 10) - truth) ** 2).mean())} for k, v in ev.items()}).T.round(3)
cv

# ===== cell 13 =====
fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
bins = np.arange(-0.5, 11, 1)
for ax, (k, v) in zip(axes, res.items()):
    ax.hist(d.v35.dropna(), bins=bins, color='#c9c8c2', label='觀察值', rwidth=0.85)
    ax.hist(v[c.v35_missing.eq(1), 1], bins=bins, color=BLUE, label='補值', rwidth=0.85)
    ax.set_title(k); ax.set_xlabel('v35 跟上科技自評 (0–10)')
axes[0].set_ylabel('人數'); axes[0].legend(frameon=False)
fig.suptitle(f'圖 2　三種方法補出的 v35 分布：平均數補值把 {c.v35_missing.sum():,} 人全部補成 6 分', fontweight='bold', y=1.03)
save(fig, 'fig02_imputation_compare')

# ===== cell 14 =====
c['v34_imp'] = res['迭代迴歸'][:, 0]
c['v35_imp'] = res['迭代迴歸'][:, 1]
remaining = c[['age', 'v38', 'v44', 'v37', 'area1', 'area3', 'v34_imp', 'v35_imp', 'net_freq', 'n_activities']].isna().sum()
print('核心分析變數剩餘缺失：', int(remaining.sum()))

# ===== cell 15 =====
def wmean(x, w):
    m = x.notna(); return np.average(x[m], weights=w[m])
def wshare(cat, w):
    return w.groupby(cat).sum() / w.sum()
W = c.wei2

fig, axes = plt.subplots(2, 2, figsize=(13, 8))
def compare_bar(ax, cat, order, title):
    un = cat.value_counts(normalize=True).reindex(order) * 100
    wt = wshare(cat, W).reindex(order) * 100
    x = np.arange(len(order)); bw = 0.4
    ax.bar(x - bw / 2 - 0.01, un, bw, color='#c9c8c2', label='未加權樣本')
    ax.bar(x + bw / 2 + 0.01, wt, bw, color=BLUE, label='加權 (wei2)')
    ax.set_xticks(x); ax.set_xticklabels(order, rotation=30, ha='right'); ax.set_title(title); ax.set_ylabel('%')
compare_bar(axes[0, 0], c.age_group, order, '年齡組')
compare_bar(axes[0, 1], c.edu_label, list(EDU.values()), '教育程度')
compare_bar(axes[1, 0], c.region, ['北部地區', '中部地區', '南部地區', '東部地區', '金馬地區'], '區域')
compare_bar(axes[1, 1], c.v45.map({1: '男性', 2: '女性'}).astype(str), ['男性', '女性'], '性別')
axes[0, 0].legend(frameon=False)
fig.suptitle('圖 3　樣本結構：未加權樣本高估 75 歲以上族群，加權後接近母體', fontweight='bold')
fig.tight_layout(); save(fig, 'fig03_demographics')
print(f"75 歲以上：未加權 {c.v4.eq(10).mean():.1%} → 加權 {wshare(c.v4, W)[10]:.1%}")

# ===== cell 16 =====
fig, axes = plt.subplots(1, 2, figsize=(13, 4.3), gridspec_kw={'width_ratios': [1.4, 1]})
ax = axes[0]
for i, (sx, nm) in enumerate([(1, '男性'), (2, '女性')]):
    s = c[c.v45 == sx]
    r = s.groupby('v4').apply(lambda g: wmean(g.internet_user, g.wei2)) * 100
    ax.plot(range(10), r.values, marker='o', ms=7, lw=2, color=PAL[i], label=nm)
    ax.annotate(nm, (9, r.values[-1]), xytext=(8, 0), textcoords='offset points', va='center', color='#52514e')
ax.set_xticks(range(10)); ax.set_xticklabels(order, rotation=30); ax.set_ylim(0, 105)
ax.set_ylabel('曾上網比例 (%)'); ax.set_title('依年齡與性別（加權）'); ax.legend(frameon=False, loc='lower left')

ax = axes[1]
r = c.groupby('v38').apply(lambda g: wmean(g.internet_user, g.wei2)) * 100
ax.barh([EDU[i] for i in r.index], r.values, color=BLUE, height=0.65)
for y, v in enumerate(r.values): ax.text(v + 1, y, f'{v:.0f}%', va='center', fontsize=9, color='#52514e')
ax.set_xlim(0, 112); ax.set_xlabel('曾上網比例 (%)'); ax.set_title('依教育程度（加權）'); ax.grid(axis='y', visible=False)
fig.suptitle('圖 4　上網率在 65 歲後急遽下降，高齡女性落差最大', fontweight='bold')
fig.tight_layout(); save(fig, 'fig04_internet_by_age_edu')
print(f"全國加權上網率：{wmean(c.internet_user, W):.1%}（未加權 {c.internet_user.mean():.1%}）")

# ===== cell 17 =====
cty = c.groupby('county').apply(lambda g: wmean(g.internet_user, g.wei2) * 100).sort_values()
fig, ax = plt.subplots(figsize=(8, 7))
colors = [PAL[1] if v < cty.median() else BLUE for v in cty.values]
ax.barh(cty.index, cty.values, color=colors, height=0.7)
ax.axvline(wmean(c.internet_user, W) * 100, color='#52514e', ls='--', lw=1)
ax.text(wmean(c.internet_user, W) * 100, len(cty) - 0.3, ' 全國', color='#52514e', fontsize=9)
for y, v in enumerate(cty.values): ax.text(v + 0.3, y, f'{v:.1f}', va='center', fontsize=8, color='#52514e')
ax.set_xlim(cty.min() - 5, 100); ax.set_xlabel('曾上網比例 (%，加權)'); ax.grid(axis='y', visible=False)
ax.set_title('圖 5　各縣市上網率（橘色＝低於中位數）')
save(fig, 'fig05_internet_by_county')

# ===== cell 18 =====
u = c[c.recent_user == 1]
rate = pd.Series({ACT[k]: wmean(u[ACTB[k]], u.wei2) * 100 for k in act_cols}).sort_values()
fig, ax = plt.subplots(figsize=(8, 7))
ax.barh(rate.index, rate.values, color=BLUE, height=0.7)
for y, v in enumerate(rate.values): ax.text(v + 0.8, y, f'{v:.0f}%', va='center', fontsize=9, color='#52514e')
ax.set_xlim(0, 108); ax.set_xlabel('使用比例 (%，近三個月上網者，加權)'); ax.grid(axis='y', visible=False)
ax.set_title('圖 6　即時通訊與社群幾乎人人使用；線上課程、發表意見仍屬少數')
save(fig, 'fig06_activity_rates')

# ===== cell 19 =====
hm = c.groupby('age_group').apply(lambda g: pd.Series({ACT[k]: wmean(g[ACTB[k]], g.wei2) * 100 for k in act_cols})).loc[order]
hm = hm[rate.index[::-1]]
fig, ax = plt.subplots(figsize=(13, 5))
sns.heatmap(hm, cmap=SEQ, annot=True, fmt='.0f', annot_kws={'size': 7.5}, linewidths=1.5, linecolor='white',
            cbar_kws={'label': '使用比例 (%)'}, ax=ax, vmin=0, vmax=100)
ax.set_xlabel(''); ax.set_ylabel(''); plt.xticks(rotation=45, ha='right')
ax.set_title('圖 7　各年齡組的網路活動使用率（全體受訪者，含未上網者，加權）')
save(fig, 'fig07_activity_by_age_heatmap')

# ===== cell 20 =====
fig, axes = plt.subplots(1, 2, figsize=(13, 4.3))
ax = axes[0]
data = [c.loc[(c.v4 == i) & c.v35.notna(), 'v35'] for i in range(1, 11)]
bp = ax.boxplot(data, patch_artist=True, widths=0.55, medianprops={'color': 'white', 'lw': 2},
                whiskerprops={'color': '#8a8984'}, capprops={'color': '#8a8984'}, flierprops={'marker': '.', 'markeredgecolor': '#c9c8c2'})
for b in bp['boxes']: b.set(facecolor=BLUE, edgecolor=BLUE)
ax.set_xticklabels(order, rotation=30); ax.set_ylabel('v35 分數 (0–10，觀察值)'); ax.set_title('依年齡組')
ax = axes[1]
m = c[c.v35.notna()].groupby('v38').apply(lambda g: wmean(g.v35, g.wei2))
ax.plot(range(len(m)), m.values, marker='o', ms=8, lw=2, color=BLUE)
for x, v in enumerate(m.values): ax.text(x, v + 0.25, f'{v:.1f}', ha='center', fontsize=9, color='#52514e')
ax.set_xticks(range(len(m))); ax.set_xticklabels([EDU[i] for i in m.index], rotation=30); ax.set_ylim(0, 10)
ax.set_ylabel('平均分數（加權）'); ax.set_title('依教育程度')
fig.suptitle('圖 8　「能跟上科技」自評：隨年齡下降、隨教育上升', fontweight='bold')
fig.tight_layout(); save(fig, 'fig08_v35_by_age_edu')

# ===== cell 21 =====
t = c[c.v34.notna() & c.v35.notna()]
g = t.groupby('v35').apply(lambda x: pd.Series({'mean': wmean(x.v34, x.wei2), 'n': len(x)}))
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(g.index, g['mean'], marker='o', ms=8, lw=2, color=BLUE)
ax.set_xticks(range(11)); ax.set_xlabel('v35 跟上科技自評'); ax.set_ylabel('v34 生活滿意度平均（加權）'); ax.set_ylim(4, 9)
from scipy.stats import spearmanr
rho, pv = spearmanr(t.v34, t.v35)
ax.set_title(f'圖 9　越能跟上科技，生活滿意度越高（Spearman ρ = {rho:.2f}）')
save(fig, 'fig09_v34_vs_v35')

# ===== cell 22 =====
num = {'年齡': 'age', '女性': 'female', '教育程度': 'v38', '上網頻率': 'net_freq', '數位活動數': 'n_activities',
       '政府網路服務數': 'n_gov', '行動支付': 'act_v17', '網路銀行': 'act_v16', '生活滿意度': 'v34', '跟上科技自評': 'v35',
       '數位發展區(1成熟→4萌動)': 'area3', '家中無法上網': 'home_no_internet'}
corr = c[list(num.values())].rename(columns={v: k for k, v in num.items()}).corr(method='spearman')
fig, ax = plt.subplots(figsize=(9.5, 8))
sns.heatmap(corr, cmap=DIV, vmin=-1, vmax=1, center=0, annot=True, fmt='.2f', annot_kws={'size': 8},
            mask=np.triu(np.ones_like(corr, bool), 1), linewidths=1.5, linecolor='white', square=True, ax=ax,
            cbar_kws={'label': 'Spearman ρ', 'shrink': 0.7})
ax.set_title('圖 10　Spearman 相關矩陣：年齡是數位行為最強的負相關因子')
save(fig, 'fig10_correlation')

# ===== cell 23 =====
def cramers_v(x, y):
    t = pd.crosstab(x, y); chi, p, *_ = chi2_contingency(t)
    n = t.values.sum(); r, k = t.shape
    return np.sqrt(chi / (n * (min(r, k) - 1))), p
cands = {'年齡組': u.v4, '教育程度': u.v38, '工作狀態': u.work_status, '上網頻率': u.net_freq, '性別': u.v45,
         '區域': u.area2, '數位發展區': u.area3, '縣市': u.v1, '樣本來源(手機/市話)': u['sample'], '族群': u.v44, '身心障礙': u.v37}
cv_tbl = pd.DataFrame({k: dict(zip(['Cramér V', 'p 值'], cramers_v(v, u.act_v17))) for k, v in cands.items()}).T.sort_values('Cramér V')
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.barh(cv_tbl.index, cv_tbl['Cramér V'], color=BLUE, height=0.65)
for y, v in enumerate(cv_tbl['Cramér V']): ax.text(v + 0.005, y, f'{v:.2f}', va='center', fontsize=9, color='#52514e')
ax.set_xlabel("Cramér's V"); ax.grid(axis='y', visible=False)
ax.set_title('圖 11　與行動支付使用的關聯強度（近三個月上網者）')
save(fig, 'fig11_cramers_v_mobile_pay')
cv_tbl.style.format({'Cramér V': '{:.3f}', 'p 值': '{:.1e}'})

# ===== cell 24 =====
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
feat = list(ACTB.values()) + ['net_freq']
Xu = u[feat].copy(); Xu['net_freq'] = Xu.net_freq / 5
Xu = Xu.values
ks = range(2, 9); inert, sil = [], []
samp = np.random.default_rng(0).choice(len(Xu), 4000, replace=False)
for k in ks:
    km = KMeans(k, n_init=10, random_state=0).fit(Xu)
    inert.append(km.inertia_); sil.append(silhouette_score(Xu[samp], km.labels_[samp]))
fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
axes[0].plot(list(ks), inert, marker='o', ms=7, lw=2, color=BLUE); axes[0].set_title('手肘法 (SSE)'); axes[0].set_xlabel('群數 k')
axes[1].plot(list(ks), sil, marker='o', ms=7, lw=2, color=PAL[1]); axes[1].set_title('輪廓係數'); axes[1].set_xlabel('群數 k')
fig.suptitle('圖 12　選擇群數', fontweight='bold'); fig.tight_layout(); save(fig, 'fig12_choose_k')
pd.DataFrame({'k': list(ks), 'SSE': np.round(inert, 0), 'silhouette': np.round(sil, 3)}).set_index('k').T

# ===== cell 25 =====
K = 4   # 輪廓係數在 k=2 最高但只區分「多/少」，k=4 在 SSE 轉折處且群體可解釋性較好
km = KMeans(K, n_init=20, random_state=0).fit(Xu)
u = u.assign(cluster=km.labels_)
# 依數位活動數由少到多重新編號，便於閱讀
rank = u.groupby('cluster').n_activities.mean().sort_values().index
u['cluster'] = u.cluster.map({old: new for new, old in enumerate(rank)})
prof = u.groupby('cluster')[list(ACTB.values())].mean().T * 100
prof.index = [ACT[k.replace('act_', '')] for k in prof.index]
prof = prof.loc[rate.index[::-1]]
summary = u.groupby('cluster').agg(人數=('age', 'size'), 平均年齡=('age', 'mean'), 女性比例=('female', 'mean'),
                                    大學以上=('v38', lambda s: (s >= 7).mean()), 平均活動數=('n_activities', 'mean'),
                                    上網頻率=('net_freq', 'mean'), 跟上科技自評=('v35_imp', 'mean'), 生活滿意度=('v34_imp', 'mean'))
summary.round(2)

# ===== cell 26 =====
NAMES = {0: 'C0 基本通訊型', 1: 'C1 資訊瀏覽型', 2: 'C2 消費金融型', 3: 'C3 全方位重度型'}
fig, ax = plt.subplots(figsize=(8, 7.5))
sns.heatmap(prof.rename(columns=NAMES), cmap=SEQ, annot=True, fmt='.0f', annot_kws={'size': 8}, vmin=0, vmax=100,
            linewidths=1.5, linecolor='white', cbar_kws={'label': '群內使用比例 (%)'}, ax=ax)
ax.set_xlabel(''); ax.set_title('圖 13　四種數位使用型態的活動輪廓'); plt.xticks(rotation=0)
save(fig, 'fig13_cluster_profile')

pca = PCA(2, random_state=0).fit(Xu); P = pca.transform(Xu)
fig, ax = plt.subplots(figsize=(8, 6))
sub = np.random.default_rng(1).choice(len(P), 3000, replace=False)
for k in range(K):
    m = u.cluster.values[sub] == k
    ax.scatter(P[sub][m, 0] + np.random.normal(0, .03, m.sum()), P[sub][m, 1] + np.random.normal(0, .03, m.sum()),
               s=10, alpha=.5, color=PAL[k], label=NAMES[k], edgecolors='none')
ax.set_xlabel(f'PC1（解釋 {pca.explained_variance_ratio_[0]:.0%}）'); ax.set_ylabel(f'PC2（解釋 {pca.explained_variance_ratio_[1]:.0%}）')
ax.legend(frameon=False, markerscale=2.5); ax.set_title('圖 14　PCA 投影下的分群結果（隨機抽 3,000 人）')
save(fig, 'fig14_cluster_pca')

# ===== cell 27 =====
ag = pd.crosstab(u.cluster.map(NAMES), u.age_group, normalize='columns').loc[list(NAMES.values()), order] * 100
fig, ax = plt.subplots(figsize=(11, 4.3))
bottom = np.zeros(len(order))
for i, (nm, row) in enumerate(ag.iterrows()):
    ax.bar(range(len(order)), row.values, bottom=bottom, color=PAL[i], label=nm, width=0.75, edgecolor='white', linewidth=1.5)
    bottom += row.values
ax.set_xticks(range(len(order))); ax.set_xticklabels(order, rotation=30); ax.set_ylabel('%'); ax.set_ylim(0, 100)
ax.legend(frameon=False, bbox_to_anchor=(1.01, 1), loc='upper left'); ax.grid(axis='x', visible=False)
ax.set_title('圖 15　各年齡組的使用型態組成：重度型集中在 20–49 歲')
save(fig, 'fig15_cluster_by_age')

# ===== cell 28 =====
from mlxtend.frequent_patterns import apriori, association_rules
basket = u[list(ACTB.values())].astype(bool)
basket.columns = [ACT[k.replace('act_', '')] for k in basket.columns]
# 排除幾乎人人都有的活動，避免產生無資訊的規則
common = basket.mean() > 0.9
print('排除使用率 > 90% 的活動：', list(basket.columns[common]))
fi = apriori(basket.loc[:, ~common], min_support=0.10, use_colnames=True, max_len=3)
rules = association_rules(fi, metric='confidence', min_threshold=0.70)
rules = rules[rules.lift > 1.2].sort_values('lift', ascending=False)
fmt = lambda s: '、'.join(sorted(s))
top = rules.assign(前項=rules.antecedents.map(fmt), 後項=rules.consequents.map(fmt))[['前項', '後項', 'support', 'confidence', 'lift']]
top = top.drop_duplicates(subset=['前項', '後項']).head(15).reset_index(drop=True)
top.round(3)

# ===== cell 29 =====
pairs = pd.DataFrame(index=basket.columns[~common], columns=basket.columns[~common], dtype=float)
B = basket.loc[:, ~common]
for a in B.columns:
    for b in B.columns:
        pairs.loc[a, b] = (B[a] & B[b]).mean() / (B[a].mean() * B[b].mean()) if a != b else np.nan
o = pairs.mean().sort_values(ascending=False).index
fig, ax = plt.subplots(figsize=(10, 8.5))
sns.heatmap(pairs.loc[o, o], cmap=SEQ, annot=True, fmt='.1f', annot_kws={'size': 7}, linewidths=1.2, linecolor='white',
            cbar_kws={'label': 'lift'}, ax=ax, vmin=1, vmax=pairs.max().max())
ax.set_title('圖 16　兩兩活動的 lift：數值越大代表越常一起出現'); ax.set_xlabel(''); ax.set_ylabel('')
save(fig, 'fig16_lift_matrix')

# ===== cell 30 =====
c['cluster'] = np.nan
c.loc[u.index, 'cluster'] = u.cluster
keep_orig = [col for col in df.columns if col not in ['v6_2', 'v6_3', 'v6_4', 'v6_5', 'v31_2', 'v31_3', 'v32_2', 'v32_3']]
derived = ['age', 'age_imputed', 'age_group', 'female', 'edu_label', 'county', 'region', 'digital_level', 'work_status',
           'internet_user', 'recent_user', 'net_freq', 'conn_mobile', 'conn_fixed', 'conn_wifi', 'conn_hotspot', 'conn_free',
           'home_no_internet'] + list(ACTB.values()) + ['n_activities', 'gov_notice', 'gov_query', 'gov_apply', 'n_gov'] + \
          [f'reason_{k}' for k in REASON] + ['v34_imp', 'v35_imp', 'v2_missing', 'v3_missing', 'v34_missing', 'v35_missing', 'v44_missing', 'cluster']
clean = c[keep_orig + derived]
clean.to_csv(OUT / 'data114_1_clean.csv', index=False, encoding='utf-8-sig')

dict_rows = [{'欄位': k, '說明': LBL.get(k, '')} for k in keep_orig]
desc = {'age': '年齡（114-出生年次；拒答者以 v4 區間中位數補）', 'age_imputed': '年齡是否為補值', 'female': '女性=1',
        'internet_user': '曾上網=1 (v5)', 'recent_user': '近三個月上網=1 (v7)', 'net_freq': '上網頻率 0(近3月未上網)–5(天天長時間)',
        'n_activities': '22 項網路活動使用數', 'n_gov': '政府網路服務接觸數 0–3', 'v34_imp': '生活滿意度（迭代迴歸補值）',
        'v35_imp': '跟上科技自評（迭代迴歸補值）', 'cluster': 'K-means 使用型態 0–3（僅近三個月上網者）', 'home_no_internet': '家中無法上網=1'}
for k in derived:
    dict_rows.append({'欄位': k, '說明': desc.get(k, ACT.get(k.replace('act_', ''), k) if k.startswith('act_') else
                                              REASON.get(int(k.split('_')[1]), '') + '（未網路申辦原因）' if k.startswith('reason_') else '衍生欄位')})
pd.DataFrame(dict_rows).to_csv(OUT / 'data114_1_clean_dictionary.csv', index=False, encoding='utf-8-sig')
print('輸出：', clean.shape, '→ data114_1_clean.csv')
