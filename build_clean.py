"""Rebuild data/data114_1_clean.csv from the raw SPSS file.

Ported from report1_data_analysis (cells 1, 4, 6, 7, 9, 10, 11, 14, 30) with the
plotting and exploration removed. Logic is unchanged except:
  * paths point at ../release
  * the K-means `cluster` column is not rebuilt (it is a forbidden feature for
    every modelling task, so it is not needed here).
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pyreadstat
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer

warnings.filterwarnings('ignore')
HERE = Path(__file__).resolve().parent
RAW = HERE.parent / 'release' / 'data114_1.sav'
OUT = HERE / 'data'
OUT.mkdir(exist_ok=True)

raw, meta = pyreadstat.read_sav(RAW)
LBL = meta.column_names_to_labels
VAL = meta.variable_value_labels

# cell 4: drop exact duplicates
df = raw.drop_duplicates().reset_index(drop=True).copy()

# cell 6: special codes -> NaN, per question
MISS = {c: [98] for c in ['v6_1', 'v7', 'v8', 'v9', 'v13', 'v14', 'v15', 'v16', 'v22', 'v28', 'v32_1',
                         'v33', 'v34', 'v35', 'v37', 'v38', 'v39', 'v40', 'v42', 'v43', 'v44', 'area6']}
MISS.update({'v2': [998], 'v3': [998], 'v41': [998], 'area1': [8], 'area3': [8], 'area4': [8], 'area5': [8]})
for c in ['v10', 'v11', 'v12', 'v17', 'v18', 'v19', 'v20', 'v21', 'v23', 'v24', 'v25', 'v26', 'v27', 'v29', 'v30']:
    MISS[c] = [98]
d = df.copy()
for c, codes in MISS.items():
    d.loc[d[c].isin(codes), c] = np.nan
d['area6'] = np.where(df.area6.isna(), 9, d.area6)

# cell 7
d['age_raw'] = 114 - d.v3


# cell 9: conditional imputation
def mode_by(s, by):
    fill = s.groupby(by).transform(lambda x: x.mode().iloc[0] if x.notna().any() else np.nan)
    return s.fillna(fill).fillna(s.mode().iloc[0])


c = d.copy()
for col in ['v3', 'v34', 'v35', 'v44', 'v2']:
    c[f'{col}_missing'] = d[col].isna().astype(int)
med_age = d.groupby('v4').age_raw.median()
c['age'] = d.age_raw.fillna(d.v4.map(med_age))
c['age_imputed'] = d.age_raw.isna().astype(int)
for a in ['area1', 'area3', 'area4', 'area5']:
    c[a] = mode_by(d[a], d.v1)
c['v38'] = mode_by(d.v38, [d.v4, d.v45])
c['v44'] = mode_by(d.v44, d.v1)
c['v37'] = d.v37.fillna(d.v37.mode().iloc[0])
c['v39'] = d.v39.fillna(96)
asked_v6 = d.v5.eq(1)
# DEVIATION from report1: Q6 is asked of everyone (non-users answer it before skipping to Q34).
# report1 imputed v6_1 only for internet users, so "v6_1 missing" meant "non-user" (496 rows,
# 100% non-users), which leaks the T1 target. Impute it for all respondents instead.
c['v6_1'] = mode_by(d.v6_1, d.v4)
c.loc[asked_v6, 'v7'] = mode_by(d.loc[asked_v6, 'v7'], d.loc[asked_v6, 'v4'])
asked_3m = c.v7.eq(1)
for col in ['v8', 'v9', 'v13', 'v14', 'v15', 'v16', 'v22', 'v28']:
    c.loc[asked_3m, col] = mode_by(d.loc[asked_3m, col], d.loc[asked_3m, 'v4'])
asked_32 = d.v32_1.notna() | df.v32_1.eq(98)
c.loc[asked_32, 'v32_1'] = mode_by(d.loc[asked_32, 'v32_1'], d.loc[asked_32, 'v4'])
worker = d.v40.notna() | df.v40.eq(98)
c.loc[worker, 'v40'] = d.loc[worker, 'v40'].fillna(96)
c.loc[worker, 'v41'] = (d.loc[worker, 'v41']
                        .fillna(d.loc[worker].groupby('v40').v41.transform('median'))
                        .fillna(d.v41.median()))
c['v33'] = df.v33
c.loc[worker, 'v42'] = df.loc[worker, 'v42']
c.loc[worker, 'v43'] = mode_by(d.loc[worker, 'v43'], d.loc[worker, 'v4'])

# cell 10: derived features
ACT = {'v9': '電子郵件', 'v10': '搜尋商品資訊', 'v11': '網購/訂餐叫車', 'v12': '網路販售', 'v13': '下載軟體',
       'v14': '網路百科', 'v15': '健康資訊', 'v16': '網路銀行', 'v17': '行動支付', 'v18': '即時通訊/網路電話',
       'v19': '線上新聞', 'v20': '線上課程', 'v21': '影音/遊戲', 'v22': '雲端儲存', 'v23': '求職',
       'v24': '遠距工作', 'v25': '修圖剪片', 'v26': '社群媒體', 'v27': '社群PO文', 'v28': '發表公共意見',
       'v29': '網路掛號', 'v30': '數位創作'}
ACTB = {k: f'act_{k}' for k in ACT}
for k in ACT:
    c[ACTB[k]] = c[k].eq(1).astype(int)
c['n_activities'] = c[list(ACTB.values())].sum(axis=1)
c['internet_user'] = c.v5.eq(1).astype(int)
c['recent_user'] = c.v7.eq(1).astype(int)
c['net_freq'] = c.v8.map({1: 5, 2: 4, 3: 3, 4: 2, 5: 1}).fillna(0)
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
for code_ in REASON:
    c[f'reason_{code_}'] = v32.eq(code_).any(axis=1).astype(int)
c['work_status'] = np.select([c.v39.between(1, 19), c.v39.eq(20), c.v39.eq(21), c.v39.eq(22), c.v39.eq(23)],
                             ['就業', '家管', '學生', '求職中', '退休'], '其他/未知')
c['female'] = c.v45.eq(2).astype(int)
c['age_group'] = c.v4.map(VAL['v4'])
EDU = {1: '不識字', 2: '自修', 3: '小學', 4: '國中', 5: '高中職', 6: '專科', 7: '大學', 8: '研究所'}
c['edu_label'] = c.v38.map(EDU)
c['county'] = c.v1.map(VAL['v1'])
c['region'] = c.area2.map(VAL['area2'])
c['digital_level'] = c.area3.map(VAL['area3'])

# cell 11 + 14: iterative-regression imputation of v34 / v35 (kept for descriptive use only;
# these columns use internet_user and n_activities as inputs, so they are blocked as model features)
aux = ['age', 'female', 'v38', 'net_freq', 'n_activities', 'n_gov', 'internet_user', 'area3', 'home_no_internet']
X = c[aux + ['v34', 'v35']].copy()
mu, sd = X.mean(), X.std()
imp = IterativeImputer(random_state=0, max_iter=20).fit_transform((X - mu) / sd) * sd.values + mu.values
imp = np.clip(np.round(imp[:, -2:]), 0, 10)
c['v34_imp'], c['v35_imp'] = imp[:, 0], imp[:, 1]

# cell 30: export
keep_orig = [col for col in df.columns if col not in ['v6_2', 'v6_3', 'v6_4', 'v6_5', 'v31_2', 'v31_3', 'v32_2', 'v32_3']]
derived = ['age', 'age_imputed', 'age_group', 'female', 'edu_label', 'county', 'region', 'digital_level', 'work_status',
           'internet_user', 'recent_user', 'net_freq', 'conn_mobile', 'conn_fixed', 'conn_wifi', 'conn_hotspot', 'conn_free',
           'home_no_internet'] + list(ACTB.values()) + ['n_activities', 'gov_notice', 'gov_query', 'gov_apply', 'n_gov'] + \
          [f'reason_{k}' for k in REASON] + ['v34_imp', 'v35_imp', 'v2_missing', 'v3_missing', 'v34_missing',
                                             'v35_missing', 'v44_missing']
clean = c[keep_orig + derived]
clean.to_csv(OUT / 'data114_1_clean.csv', index=False, encoding='utf-8-sig')
print('wrote', clean.shape, '->', OUT / 'data114_1_clean.csv')
