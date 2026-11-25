# GA feature-group selection report (11-25 18:02:33)

NSGA-II over feature groups (objectives: CV score of a fixed fast model, number of groups). selection = 3x5-fold CV on unseen splits; confirm = 2x5-fold with the current best/ model, subset vs all features (gain > 0 = subset better).

## T1_a (pr_auc, evaluator hgb#920)

- trials 5357 (unique subsets 469), 11 groups
- **best** (7 groups): selection 0.7872 +/- 0.0091; confirm gain +0.0034
- **lean** (4 groups): selection 0.7824; confirm gain -0.0026
  - groups: 工作內容（就業者）, 年齡, 教育程度, 跟上科技自評 v35
- promotion candidate: True; run.py: T1_a exp 20: DISCARD  pr_auc=0.7872  best_before=0.7858642243110784  (3.6s)

| groups | cols | search | selection | SE |
|---:|---:|---:|---:|---:|
| 1 | 2 | 0.5799 | 0.5805 | 0.0074 |
| 2 | 7 | 0.7280 | 0.7294 | 0.0102 |
| 3 | 9 | 0.7756 | 0.7776 | 0.0092 |
| 4 | 13 | 0.7802 | 0.7824 | 0.0092 |
| 5 | 15 | 0.7833 | 0.7844 | 0.0092 |
| 6 | 17 | 0.7845 | 0.7864 | 0.0092 |
| 7 | 18 | 0.7854 | 0.7872 | 0.0091 |
| 11 | 34 | 0.7830 | 0.7854 | 0.0092 |

## T1_b (pr_auc, evaluator hgb#400)

- trials 7088 (unique subsets 765), 12 groups
- **best** (6 groups): selection 0.9223 +/- 0.0046; confirm gain +0.0011
- **lean** (4 groups): selection 0.9199; confirm gain -0.0009
  - groups: 家中連網方式 v6, 年齡, 教育程度, 跟上科技自評 v35
- promotion candidate: False

| groups | cols | search | selection | SE |
|---:|---:|---:|---:|---:|
| 1 | 7 | 0.7551 | 0.7565 | 0.0086 |
| 2 | 12 | 0.8910 | 0.8925 | 0.0054 |
| 3 | 14 | 0.9121 | 0.9126 | 0.0045 |
| 4 | 16 | 0.9185 | 0.9199 | 0.0047 |
| 5 | 18 | 0.9205 | 0.9213 | 0.0046 |
| 6 | 22 | 0.9216 | 0.9223 | 0.0046 |
| 8 | 35 | 0.9222 | 0.9223 | 0.0045 |
| 12 | 41 | 0.9215 | 0.9218 | 0.0046 |

## T2_a (roc_auc, evaluator hgb#705)

- trials 8128 (unique subsets 726), 11 groups
- **best** (7 groups): selection 0.8228 +/- 0.0031; confirm gain +0.0002
- **lean** (5 groups): selection 0.8206; confirm gain -0.0023
  - groups: 工作內容（就業者）, 年齡, 性別, 教育程度, 跟上科技自評 v35
- promotion candidate: False

| groups | cols | search | selection | SE |
|---:|---:|---:|---:|---:|
| 1 | 5 | 0.7577 | 0.7584 | 0.0034 |
| 2 | 9 | 0.7969 | 0.7981 | 0.0037 |
| 3 | 11 | 0.8109 | 0.8113 | 0.0037 |
| 4 | 13 | 0.8177 | 0.8185 | 0.0033 |
| 5 | 14 | 0.8196 | 0.8206 | 0.0032 |
| 6 | 15 | 0.8214 | 0.8221 | 0.0033 |
| 7 | 17 | 0.8222 | 0.8228 | 0.0031 |
| 8 | 29 | 0.8224 | 0.8219 | 0.0027 |
| 9 | 31 | 0.8226 | 0.8224 | 0.0028 |
| 11 | 34 | 0.8210 | 0.8217 | 0.0026 |

## T2_b (roc_auc, evaluator hgb#191)

- trials 2234 (unique subsets 1540), 37 groups
- **best** (14 groups): selection 0.8893 +/- 0.0028; confirm gain +0.0019
- **lean** (9 groups): selection 0.8877; confirm gain +0.0003
  - groups: 工作內容（就業者）, 年齡, 政府網路服務, 活動：社群PO文, 活動：網購/訂餐叫車, 活動：網路掛號, 活動：網路銀行, 活動：電子郵件, 跟上科技自評 v35
- promotion candidate: False

| groups | cols | search | selection | SE |
|---:|---:|---:|---:|---:|
| 1 | 1 | 0.7952 | 0.7955 | 0.0031 |
| 2 | 6 | 0.8439 | 0.8442 | 0.0028 |
| 3 | 11 | 0.8680 | 0.8681 | 0.0026 |
| 4 | 12 | 0.8765 | 0.8765 | 0.0024 |
| 5 | 14 | 0.8813 | 0.8807 | 0.0026 |
| 6 | 15 | 0.8841 | 0.8837 | 0.0026 |
| 7 | 16 | 0.8857 | 0.8853 | 0.0026 |
| 8 | 17 | 0.8866 | 0.8865 | 0.0026 |
| 9 | 21 | 0.8874 | 0.8877 | 0.0026 |
| 10 | 22 | 0.8883 | 0.8883 | 0.0026 |
| 11 | 26 | 0.8891 | 0.8887 | 0.0028 |
| 12 | 27 | 0.8891 | 0.8889 | 0.0028 |
| 13 | 29 | 0.8893 | 0.8891 | 0.0028 |
| 14 | 33 | 0.8897 | 0.8893 | 0.0028 |
| 15 | 36 | 0.8898 | 0.8892 | 0.0028 |
| 37 | 79 | 0.8881 | 0.8873 | 0.0030 |

## T3_a (mae, evaluator hgb#236)

- trials 7967 (unique subsets 324), 10 groups
- **best** (5 groups): selection 1.2661 +/- 0.0073; confirm gain -0.0031
- **lean** (3 groups): selection 1.2716; confirm gain -0.0154
  - groups: 年齡, 教育程度, 生活滿意度 v34
- promotion candidate: False

| groups | cols | search | selection | SE |
|---:|---:|---:|---:|---:|
| 1 | 2 | 1.4261 | 1.4257 | 0.0056 |
| 2 | 7 | 1.2944 | 1.2959 | 0.0076 |
| 3 | 9 | 1.2674 | 1.2716 | 0.0075 |
| 4 | 13 | 1.2598 | 1.2663 | 0.0074 |
| 5 | 14 | 1.2596 | 1.2661 | 0.0073 |
| 10 | 32 | 1.2637 | 1.2671 | 0.0074 |

## T3_b (mae, evaluator hgb#279)

- trials 1741 (unique subsets 1407), 38 groups
- **best** (15 groups): selection 1.2279 +/- 0.0073; confirm gain +0.0007
- **lean** (6 groups): selection 1.2325; confirm gain -0.0060
  - groups: 健康影響上網 v33, 工作內容（就業者）, 年齡, 未網路申辦原因, 生活滿意度 v34, 網路活動總數
- promotion candidate: False

| groups | cols | search | selection | SE |
|---:|---:|---:|---:|---:|
| 3 | 8 | 1.2487 | 1.2475 | 0.0072 |
| 4 | 16 | 1.2408 | 1.2409 | 0.0079 |
| 5 | 20 | 1.2357 | 1.2375 | 0.0080 |
| 6 | 21 | 1.2293 | 1.2325 | 0.0071 |
| 7 | 26 | 1.2262 | 1.2320 | 0.0069 |
| 9 | 35 | 1.2251 | 1.2301 | 0.0066 |
| 11 | 31 | 1.2243 | 1.2302 | 0.0072 |
| 12 | 35 | 1.2238 | 1.2308 | 0.0073 |
| 14 | 38 | 1.2229 | 1.2284 | 0.0072 |
| 15 | 39 | 1.2218 | 1.2279 | 0.0073 |
| 38 | 81 | 1.2295 | 1.2300 | 0.0069 |
