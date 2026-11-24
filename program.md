# Auto research 守則（給執行實驗的 agent）

你的任務：在不作弊的前提下，提升 6 個任務變體的交叉驗證分數。

## 任務變體

| 變體 | 預測什麼 | 主要分數 | 特徵範圍 |
|---|---|---|---|
| T1_a | 沒上網（1 = 沒上網） | PR-AUC ↑ | 人口特徵＋自評（v34、v35） |
| T1_b | 同上 | PR-AUC ↑ | T1_a ＋ v6 家中連網方式 |
| T2_a | 是否用行動支付（近三月上網者） | ROC-AUC ↑ | 人口特徵＋自評 |
| T2_b | 同上 | ROC-AUC ↑ | T2_a ＋ v6 ＋ 其他網路行為（不含行動支付本身） |
| T3_a | 能跟上科技 v35（0–10，只用有回答者） | MAE ↓ | 人口特徵＋v34 |
| T3_b | 同上 | MAE ↓ | T3_a ＋ v6 ＋ 網路行為 |

每個變體能看到哪些欄位，由 `prepare.py` 決定；`X` 裡只會有允許的欄位。

## 規則

1. **只能修改 `trains/<任務>_<變體>.py`。** 不可修改 `prepare.py`、`run.py`、`build_clean.py`、`data/`。
2. **一次只改一件事**，並用 `--desc` 寫清楚改了什麼。
3. 執行：`../.venv/Scripts/python.exe run.py cv T1 a --desc "..."`
   - `KEEP`：分數進步超過門檻，runner 已自動把檔案複製到 `best/`。執行 `git add -A && git commit -m "<變體>: <desc>"`。
   - `DISCARD` / `CRASH` / `TIMEOUT`：執行 `cp best/<變體>.py trains/<變體>.py` 還原，再試下一個想法。
4. **不准碰測試集。** 不可執行 `run.py final`，除非使用者明確要求。
5. **禁止的作弊方式：** 讀取 `data/` 的檔案、用其他方式取得目標或權數、根據交叉驗證的折別寫死規則、為了分數刻意過度調參同一個隨機種子。
6. 進步門檻：T1/T2 至少 +0.002；T3 MAE 至少 −0.01。未達門檻就不保留，即使分數略好。
7. 每次實驗限時 180 秒（runner 會強制終止）。

## 預算與停止

- 每個變體最多 30 次實驗（看 `results.tsv` 的 `exp` 欄）。
- 連續 8 次沒有 KEEP，就停止該變體。
- 建議順序：T1_a → T1_b → T2_a → T2_b → T3_a → T3_b。

## 建議嘗試的方向（大致依序）

1. 樹模型：`HistGradientBoostingClassifier/Regressor`、`lightgbm`（已安裝）、`RandomForest`。
2. 類別不平衡（T1）：`class_weight`、`scale_pos_weight`。PR-AUC 不受門檻影響，不需要調門檻。
3. 訓練時是否使用 `w_train`（`wei2`）作為 sample weight。
4. 特徵工程：年齡分段或交互作用（年齡 × 性別、年齡 × 教育）；`v2` 鄉鎮做 target encoding（只能在 `fit_predict` 內用訓練資料計算）。
5. 超參數：學習率、樹數、深度、葉節點數、正則化。
6. 多模型平均（ensemble）。

## 完成後

用 `run.py status` 列出各變體最佳分數，並在 `results.tsv` 的基礎上寫一段摘要：哪些改動有效、哪些無效、比基準線進步多少。
