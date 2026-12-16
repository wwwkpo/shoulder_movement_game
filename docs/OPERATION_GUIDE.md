# 操作說明

課間肩部伸展體感遊戲：從安裝、玩遊戲、錄資料、檢查資料到訓練模型的完整操作步驟。

指令都在**專案根目錄**執行。下文的 `python` 指專案用的環境：
- 用 conda：先 `conda activate stream`
- 或直接寫完整路徑，例如 `~/miniconda3/envs/stream/bin/python`

---

## 目錄

1. [第一次安裝（新電腦）](#1-第一次安裝新電腦)
2. [開始前的場地準備](#2-開始前的場地準備)
3. [玩遊戲](#3-玩遊戲)
4. [錄製訓練資料](#4-錄製訓練資料)
5. [錄完檢查](#5-錄完檢查)
6. [修正資料：排除與重算](#6-修正資料排除與重算)
7. [訓練與評估模型](#7-訓練與評估模型)
8. [跑測試](#8-跑測試)
9. [檔案位置與備份](#9-檔案位置與備份)
10. [常見問題](#10-常見問題)

---

## 1. 第一次安裝（新電腦）

### 1.1 下載程式

```bash
git clone https://github.com/wwwkpo/shoulder_movement_game.git
cd shoulder_movement_game
```

已經有的話更新：

```bash
git pull
```

### 1.2 建 Python 環境（建議 Python 3.11）

```bash
conda create -n stream python=3.11 -y
conda activate stream
pip install -r requirements.txt
```

- Mac 若 `import xgboost` 失敗：`brew install libomp`
- 若 mediapipe 匯入時出現 numpy 相關錯誤：`pip install "numpy<2"`

### 1.3 下載姿勢模型檔（不在 git 裡）

macOS / Linux：

```bash
mkdir -p models
curl -o models/pose_landmarker_full.task \
  "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task"
```

Windows（PowerShell）：

```powershell
mkdir models
Invoke-WebRequest `
  -Uri "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task" `
  -OutFile "models/pose_landmarker_full.task"
```

### 1.4 確認環境

```bash
for f in tests/test_*.py; do python "$f"; done
```

每個檔最後印 `OK` 或 `全部通過` 就沒問題（詳見 [§8](#8-跑測試)）。

### 1.5 搬資料（要訓練 / 評估才需要）

`data/raw/` 與 `models/*.joblib` 不在 GitHub 上。從舊電腦用雲端硬碟或隨身碟複製整個 `data/raw/`
（包含 `.orig.csv` 備份、`_excluded.csv` 排除紀錄、影片），放到同樣位置。模型檔不用搬，重新訓練即可（[§7](#7-訓練與評估模型)）。

---

## 2. 開始前的場地準備

| 項目 | 要求 |
|---|---|
| 鏡頭 | 筆電放桌上、正對人；Mac 第一次使用要在「系統設定 → 隱私權與安全性 → 相機」允許終端機 / IDE |
| 鏡頭編號 | 預設開 0 號；開到 iPhone 或外接鏡頭時，把 `config.py` 的 `CAMERA_INDEX` 改成 1 |
| 光線 | 室內開燈、避免背光（窗戶在人背後）。光線不足時鏡頭會自動降 FPS，跳躍容易漏判 |
| 站位 | 正面面對鏡頭、離鏡頭約 2 公尺、站在畫面中央 |
| 入鏡範圍 | 肩膀、手肘、髖部要在所有動作中都入鏡（舉 180° 時手肘不出上緣、蹲下時髖部不出下緣）；手腕、膝蓋、腳踝出畫面沒關係 |
| 服裝 | 上衣與背景顏色有對比較好辨識 |

---

## 3. 玩遊戲

最簡單的方式是開選單，用滑鼠或方向鍵選「開始遊戲」：

```bash
python main.py
```

選單裡的「選擇玩家與設定」可以輸入玩家代號（4 格英數）、選分類器、開關記錄 / 錄影 / 鏡像；
設定會記住，下次開啟沿用。玩完會直接顯示這局的結算，之後可在「排行與回顧」看歷史成績、重播影片。
打包好的執行檔（見 README「打包執行檔」）開起來就是這個選單。

終端機指令照舊可用，選單底部也會顯示目前設定對應的指令：

```bash
python main.py --mode game
```

| 用途 | 指令 |
|---|---|
| 記錄結果到 `outputs/`（指定玩家代號） | `python main.py --mode game --log --player A` |
| 試玩除錯：另存逐幀特徵與影片（判不到時可看是哪幾幀出問題） | `python main.py --mode game --log --save-video --player A` |
| 改用機器學習模型判定 | `python main.py --mode game --classifier ml --model models/ml_rf_500.joblib` |
| 規則法 + ML 混合判定（選用；最終演算法是規則法 v2.1，見 docs/ALGORITHM_HISTORY.md） | `python main.py --mode game --classifier hybrid` |
| 即時分類（除錯，看每個視窗判成什麼） | `python main.py --mode classify` |
| 只看骨架 | `python main.py --mode viewer` |
| 用影片代替鏡頭（跳過取景檢查） | `python main.py --mode game --video 影片.mp4 --skip-framing-check` |

**流程**：取景檢查（和錄製相同：自然站立，畫面框線變綠並維持 1.5 秒）→ 自然站立校正 3 秒 → 一回合 20 題、每題限時 4 秒 → 結果畫面。
取景沒過通常是站太近：往後退到 180° 舉手時手肘也在畫面內。站太近時 MediaPipe 會在手舉過頭時把手臂放錯位置，180° 會判不到。

**動作**（手臂一律從身體側面舉起、一次只舉一隻手、手臂打直）：
左手 / 右手 45°、90°、135°、180°，蹲下，跳躍（原地連續小跳）。

| 按鍵 | 功能 |
|---|---|
| `q` / `Esc` | 離開 |
| `m` | 切換鏡像 |
| 空白鍵 | 暫停 / 繼續 |
| `r` | 再玩一次（結果畫面） |
| `b` | 回選單（從選單開始的遊戲，結果畫面） |
| `c` | 重新校正（classify 模式） |

---

## 4. 錄製訓練資料

### 4.1 標準錄製（每位受試者一次，約 9 分鐘）

```bash
python tools/record.py --subject S2 --save-video
```

- `--subject`：受試者代號（S1、S2…）。**同一個人每次都用同一個代號**，留一人交叉驗證靠它分組。
- `--save-video`：同時存原始影片，抽查與日後重算特徵都需要，**一律加上**。
- 內容：10 種動作各 10 次（順序打亂）＋ 6 段無動作腳本各 10 秒。

### 4.2 錄製流程

1. **取景檢查**：自然站立，畫面會用紅 / 綠框與青色線提示：
   - 上方青線：預估舉 180° 時手肘的最高點，要在畫面內
   - 下方青線：預估蹲下時髖部的最低點，要在畫面內
   - 依紅字提示往後退、站到中央或調整鏡頭；連續合格 1.5 秒自動進入下一步
2. **校正**：自然站立不動 3 秒（髖部要看得到）。終端機會印出實測 FPS；低於 20 會提醒補光。
3. **倒數 3 秒後開始**。每個試次：
   - **準備（1.5 秒）**：畫面顯示提示與目標角度參考線，開始擺姿勢
   - **保持（2 秒）**：維持姿勢不動（這段才是訓練資料）
   - **休息（1.5 秒）**：放下手、回到站姿
4. **無動作腳本**：依畫面提示做自然站立、原地走動、身體小幅晃動、抓頭整理頭髮、調整站姿、手臂自然擺動，各 10 秒。

**動作要領**
- 手臂從身體**側面**舉起，手臂打直，對準畫面上的參考線
- 一次只舉一隻手，另一隻手自然下垂
- 保持階段開始前就要舉到位（舉太慢那次資料會不準，可以按 `x` 重錄）
- 跳躍：保持期間原地連續小跳

| 按鍵 | 功能 |
|---|---|
| `x` | 這次做錯 / 出畫面 → 作廢並重錄（休息時按也算這次） |
| 空白鍵 | 暫停；繼續時這次作廢重錄 |
| `m` | 切換鏡像 |
| `q` / `Esc` | 結束並存檔（已錄的都會保留） |

錄製中畫面出現**紅字「出畫面」**（肩 / 手肘超出畫面太多）時，那次按 `x` 重錄，必要時往後退。

### 4.3 部分錄製 / 補錄

| 用途 | 指令 |
|---|---|
| 只錄某些動作（例如補錄 135° / 180°） | `python tools/record.py --subject S1 --save-video --labels left_135 left_180 right_135 right_180 --skip-none` |
| 每種動作改錄 5 次 | `python tools/record.py --subject S2 --save-video --trials 5` |
| 只錄無動作腳本 | `python tools/record.py --subject S2 --save-video --none-only` |
| 不錄無動作腳本 | 加 `--skip-none` |

動作代號：`left_45` `left_90` `left_135` `left_180` `right_45` `right_90` `right_135` `right_180` `squat` `jump`。

補錄會存成同一位受試者的另一個檔案，訓練時自動合併，不用手動處理。
補錄前若要把舊的同類資料剔除，見 [§6.1](#61-事後排除不能用的試次)。

### 4.4 輸出檔案（`data/raw/`）

| 檔案 | 內容 |
|---|---|
| `{受試者}_{時間}_frames.csv` | 逐幀特徵與標記 |
| `{受試者}_{時間}_trials.csv` | 每個試次的起訖時間、是否作廢、實測平均肩角 |
| `{受試者}_{時間}_video.mp4` | 原始影片（`--save-video`） |

---

## 5. 錄完檢查

```bash
python tools/spot_check.py
```

報告分三段：

1. **目標角度 vs 實測平均肩角**：各側舉類別的實測平均與誤差。正常範圍約 45° → 35–45、90° → 80–95、135° → 120–135、180° → 150–170。
2. **實測角度落在其他等級的試次**：優先看影片確認（常見原因：舉太晚、舉錯角度）。
3. **保持期間肩 / 手肘出畫面 > 20% 的試次**：取景問題，資料不可信。

另外會隨機抽 20% 試次存到 `data/spot_check.csv`，附影片時間點（`video_time_s`）。
打開影片跳到該時間看動作是否正確，在 `ok` 欄填 `Y` / `N`。

確認有問題的試次用 [§6.1](#61-事後排除不能用的試次) 排除。

---

## 6. 修正資料：排除與重算

### 6.1 事後排除不能用的試次

不改原始 CSV，排除紀錄另存成 `*_excluded.csv`，可隨時還原。

```bash
# 依類別排除（必須指定 --subject 或 --session）
python tools/exclude.py --subject S1 --labels left_135 left_180 --reason "站太近"

# 依試次編號排除（trial_id 看 spot_check 報告）
python tools/exclude.py --session S1_20261207_193910 --trials 39 --reason "舉太晚"

# 查看目前所有排除紀錄
python tools/exclude.py --list

# 還原
python tools/exclude.py --subject S1 --labels left_135 --restore
```

### 6.2 用影片重算特徵

特徵計算或有效幀規則改版後，用錄製影片重新算，不必重錄（需要有存影片）：

```bash
python tools/reprocess.py                                   # data/raw 底下全部
python tools/reprocess.py data/raw/S1_20261207_164300_frames.csv   # 單一 session
```

- 第一次會把原檔備份成 `*_frames.orig.csv`、`*_trials.orig.csv`；之後每次都從備份重算，可重複執行
- 排除紀錄不受影響
- 每個 session 約需數分鐘（重跑整段影片的姿勢偵測）

---

## 7. 訓練與評估模型

```bash
# 規則法 / LR / RF / XGBoost，留一人交叉驗證，比較 500 與 1000ms 視窗，並存模型
python tools/train_eval.py --save-models
```

| 用途 | 指令 |
|---|---|
| 只跑某些方法 | `python tools/train_eval.py --methods rule rf` |
| 只跑某個視窗長度 | `python tools/train_eval.py --window-ms 500` |
| 過渡實驗（舉手 / 放下途中當 none 訓練） | `python tools/train_eval.py --transition-none` |
| 混合策略比較（規則法 + ML，含相對 baseline 差值與判錯歸因） | `python tools/train_eval.py --hybrid --save-models` |

- 機器學習的留一人交叉驗證**至少需要 2 位受試者**（只有 1 位時可先跑 `--methods rule`）
- 結果在 `outputs/eval_時間/`：`report.md`（含成功標準檢查）、`summary.csv`、混淆矩陣、各類別 F1、特徵重要度
- `--save-models` 會把模型存到 `models/ml_{方法}_{視窗}.joblib`，遊戲用 `--classifier ml --model ...` 載入

---

## 8. 跑測試

全部（macOS / Linux）：

```bash
for f in tests/test_*.py; do python "$f"; done
```

Windows（PowerShell）：

```powershell
Get-ChildItem tests\test_*.py | ForEach-Object { python $_.FullName }
```

單一檔案：`python tests/test_rule.py`。
每個檔最後印 `OK` 或 `全部通過` 為通過；`test_ml.py` 會實際訓練小模型，約 20 秒。

---

## 9. 檔案位置與備份

| 位置 | 內容 | 在 git 裡？ | 備份方式 |
|---|---|---|---|
| `data/raw/*.csv` | 錄製的逐幀 / 試次資料、`.orig` 備份、排除紀錄 | 否 | 雲端硬碟 |
| `data/raw/*.mp4` | 錄製影片（常超過 GitHub 100MB 上限） | 否 | 雲端硬碟 |
| `models/pose_landmarker_full.task` | MediaPipe 姿勢模型 | 否 | 重新下載（[§1.3](#13-下載姿勢模型檔不在-git-裡)） |
| `models/*.joblib` | 訓練好的分類模型 | 否 | 重新訓練 |
| `outputs/` | 遊戲紀錄、評估報告 | 否 | 需要的報告自行保存 |
| `config.py` | 所有門檻與參數 | 是 | — |

---

## 10. 常見問題

| 狀況 | 處理 |
|---|---|
| 找不到模型檔 | 依 [§1.3](#13-下載姿勢模型檔不在-git-裡) 下載到 `models/` |
| 畫面黑的 / 開到別的鏡頭 | 改 `config.py` 的 `CAMERA_INDEX`（0 → 1）；Mac 檢查相機權限 |
| 取景檢查一直不合格 | 依紅字：「上方空間不足」往後退；「下方空間不足」往後退或鏡頭往下；「左右空間不足」站到中央 |
| 校正失敗：有效幀不足 | 肩膀、髖部要入鏡；畫面中只留一個人 |
| 校正失敗：身體晃動太大 | 校正那 3 秒站穩不動 |
| 終端機提醒 FPS 太低 | 開燈補光、避免背光；關掉其他使用鏡頭的程式 |
| 畫面顯示「Step back (shoulders not visible)」 | 肩膀不在畫面內或被遮住，往後退 |
| 中文字變成問號 / 方塊 | 系統缺中文字型；在 `config.py` 的 `FONT_CANDIDATES` 加入本機中文字型路徑 |
| 錄製中一直出現紅字「出畫面」 | 站太近，往後退；這次按 `x` 重錄 |
| 抽查發現某次動作做錯 | `tools/exclude.py --session ... --trials ...` 排除（[§6.1](#61-事後排除不能用的試次)） |
| `train_eval.py` 顯示「至少需要 2 位受試者」 | 機器學習的留一人交叉驗證至少要 2 位受試者；只有 1 位時可先跑 `--methods rule` |
