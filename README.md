# 114 年數位近用調查：機器學習期末報告程式

用數位發展部「114 年數位近用調查」預測三件事（是否沒上網、是否用行動支付、自評能否跟上科技），並用 K-means 把上網者分成四種使用型態。這裡是報告使用的程式、實驗紀錄與結果。

## 資料不在這裡

原始資料與清理後的逐筆資料**沒有上傳**。請自行向中央研究院調查研究專題中心 SRDA 申請（計畫編號 AE010022），再把 `data114_1.sav` 與 `data114_1.csv` 放進 `release/`。

## 報告步驟與程式對照

| 步驟 | 程式 | 報告章節 | 結果 |
|---|---|---|---|
| 1 資料清理 | [build_clean.py](build_clean.py) | 第 2 章 | 產生 `data/data114_1_clean.csv`（不公開） |
| 2 固定評分規則 | [prepare.py](prepare.py)、[run.py](run.py) | 第 3、4 章 | 切分、欄位白名單、評分、保留門檻 |
| 3 手動迴圈 | [program.md](program.md)、[trains/](trains)、[xp.sh](xp.sh) | 第 5 章 | [results.tsv](results.tsv) |
| 4 自動搜尋 | [search.py](search.py)、[models.py](models.py) | 第 6 章 | [search_runs/report.md](search_runs/report.md) |
| 5 檢驗 | [sig_test.py](sig_test.py)、[run.py](run.py) | 第 7 章 | [sig_runs/](sig_runs)、[final_results.tsv](final_results.tsv) |
| 6 解釋模型 | [importance.py](importance.py)、[ga_select.py](ga_select.py) | 第 8、9 章 | [importance/](importance)、[ga_runs/report.md](ga_runs/report.md) |
| 7 使用者分群 | [kmeans_radar.py](kmeans_radar.py)、[kmeans_ovr.py](kmeans_ovr.py)、[kmeans_tests.py](kmeans_tests.py)、[kmeans_boot.py](kmeans_boot.py) | 第 10 章 | [kmeans_ovr.csv](kmeans_ovr.csv) |

六個最終模型在 [best/](best)。`_report1_cells.py` 是第一次報告的分析程式，分群程式會呼叫它來準備資料。

## 重現

資料夾名稱必須是 `autoresearch`，並和 `release/` 放在同一層：

```
專案資料夾/
├── .venv/
├── release/        ← data114_1.sav、data114_1.csv
└── autoresearch/   ← 本 repo
```

```powershell
git clone https://github.com/cc9202150-cmd/digital-access-survey-114.git autoresearch
python -m venv .venv
.venv\Scripts\python -m pip install -r autoresearch\requirements.txt
.venv\Scripts\python autoresearch\build_clean.py
.venv\Scripts\python autoresearch\prepare.py
```

分群程式要在專案資料夾執行，例如 `.venv\Scripts\python autoresearch\kmeans_boot.py`。使用 Python 3.12。

`run.py final` 會用測試集評分，只應在模型定案後執行一次，請勿用它調整模型。
