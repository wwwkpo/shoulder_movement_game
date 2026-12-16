# 課間肩部伸展體感遊戲

課程「影像辨識應用及動作辨識導論」期末專題。
用筆電 Webcam + MediaPipe Pose 辨識手臂側舉角度與全身動作，做成「依提示做出指定伸展姿勢」的體感遊戲。

---

> 完整操作步驟（安裝、玩遊戲、錄資料、檢查、訓練、常見問題）見 [docs/OPERATION_GUIDE.md](docs/OPERATION_GUIDE.md)。
> 最終演算法（規則法 v2.1：S4 盲測定案 v2，S1 試玩後小修）與完整的演算法變動過程見 [docs/ALGORITHM_HISTORY.md](docs/ALGORITHM_HISTORY.md)。
> 系統報告（流程、特徵與參數依據、結果與案例解讀、介面）見 [docs/REPORT.md](docs/REPORT.md)。

## 環境需求

- Python 3.10+
- 套件：`pip install -r requirements.txt`
- 模型檔：`models/pose_landmarker_full.task`（需自行下載）

### 下載模型檔

```bash
mkdir models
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

---

## 快速開始

```bash
# 街機風主選單（預設）：開始遊戲 / 即時分類練習 / 骨架除錯 / 排行與回顧 / 選擇玩家與設定
python main.py

# 直接開排行與回顧（歷史成績、關卡結算、影片重播）
python main.py --mode review

# 以下終端機指令照舊可用（選單底部會顯示目前設定對應的指令）
# 遊戲模式（主功能）
python main.py --mode game

# 遊戲 + 記錄結果到 outputs/（指定玩家代號）
python main.py --mode game --log --player A

# 即時分類模式（除錯用）
python main.py --mode classify

# 骨架 viewer 模式
python main.py --mode viewer

# 使用影片檔代替 Webcam
python main.py --mode game --video assets/sample.mp4
```

### 選單操作

滑鼠點選或鍵盤操作：`↑↓` 選擇、`Enter` 確定、`1–6` 直接選、`Esc` 返回 / 離開。

| 畫面 | 內容 |
|------|------|
| 標題 | 玩家、最高分、局數；底部顯示對應的終端機指令 |
| 選擇玩家與設定 | 街機式 4 格名字輸入（英數）、分類器（規則法 / ML / 混合）、記錄成績、錄影、鏡像、略過取景檢查；存到 `settings.json` |
| 排行與回顧 | 每局分數、20 題對錯方塊、評等；`Tab` 切換依分數 / 日期排序 |
| 關卡結算 | 評等（S/A/B/C）、各動作正確率、逐題反應時間或錯判 |
| 重播 | 播放錄下的遊戲影片，每題跳出 GOOD! / MISS!；`←→` 跳題、`空白` 暫停、`,` `.` 逐幀、`1–3` 速度 |

遊戲中的字卡為了站在 2–3 公尺外也看得清楚：題目（火柴人圖示＋放大的動作名稱）在左卡、剩餘秒數與能量條在右卡，
畫面中間（四角取景框內）不放任何東西，留給玩家看自己的動作；答對 / 答錯時右卡變綠 / 朱紅、取景框同色。
20 題結束後顯示和選單相同的「關卡結算」畫面。

從選單開始遊戲時，結果畫面按 `b`（或 `q`）回選單，並直接顯示剛玩完那局的結算。
選單預設開啟「記錄成績」和「錄影」，排行與重播才有資料。

### 通用按鍵

| 按鍵 | 功能 |
|------|------|
| `q` / `Esc` | 離開 |
| `m` | 切換鏡像顯示 |
| 空白鍵 | 暫停 / 繼續 |
| `c` | 重新校正（classify 模式） |
| `r` | 再玩一次（game 模式 RESULT 畫面） |

---

## 遊戲說明

1. **校正**：自然站立 3 秒，系統記錄基準姿勢
2. **倒數**：3 秒倒數
3. **20 題提示**：螢幕顯示目標動作，需在 4 秒內完成
   - 10 種動作（左右各 45°/90°/135°/180° 側舉、蹲下、跳躍）各出 2 次
   - 連續 3 個視窗（500ms/窗）判定相同動作 → 確認成功
4. **結果畫面**：顯示總分、各題反應時間；按 `r` 再玩

### 支援動作（11 類）

| 類別 | 說明 |
|------|------|
| `left_45` / `right_45` | 左/右手肩關節外展 ~45° |
| `left_90` / `right_90` | 左/右手肩關節外展 ~90° |
| `left_135` / `right_135` | 左/右手肩關節外展 ~135° |
| `left_180` / `right_180` | 左/右手肩關節外展 ~180°（垂直） |
| `squat` | 蹲下（髖部下降） |
| `jump` | 跳躍（髖部上升後下落） |
| `none` | 無動作（站立、走動…） |

---

## 輸出 CSV（`--log`）

執行遊戲時加 `--log`，會在 `outputs/` 產生三個 CSV（加 `--save-video` 另存 `game_video_*.mp4`，30 FPS 依實際時間寫入）：

- `frame_features_YYYYmmdd_HHMMSS.csv`：校正後逐幀特徵，含 `target`、`valid`、`out_of_frame`、`video_frame`（影片幀編號），查偵測問題用。

遊戲開始前會先做取景檢查（同錄製工具）；用 `--video` 測試時加 `--skip-framing-check`。

### `game_results_YYYYmmdd_HHMMSS.csv`

| 欄位 | 說明 |
|------|------|
| `player` | 玩家代號（`--player` 參數） |
| `round_id` | 局次（每次按 r 遞增） |
| `prompt_idx` | 題目編號（0–19） |
| `target` | 目標類別 |
| `result` | `correct` 或 `timeout` |
| `predicted` | 實際判定類別 |
| `reaction_time_s` | 反應時間（秒）；逾時留空 |
| `prompt_start_ms` | 題目開始時間戳（毫秒） |

### `window_features_YYYYmmdd_HHMMSS.csv`

逐視窗特徵，**格式即機器學習訓練資料格式**：

| 欄位 | 說明 |
|------|------|
| `timestamp_ms` | 視窗時間戳 |
| `target` | 當前目標（PROMPT 中填入，其他狀態留空） |
| `pred` | 規則法預測類別 |
| `prob` | 預測機率 |
| `confirmed` | 是否為判定成立的視窗（0/1） |
| `{feature}_{stat}` × 70 | 視窗特徵（14 種特徵 × 5 統計量） |

---

## 專案結構

```
stretch_game/
├── main.py              # 主入口（menu / review / viewer / classify / game）
├── app.py               # 街機風主選單迴圈（鍵盤、滑鼠、畫面切換）
├── menu_ui.py           # 選單畫面繪製（標題、設定、排行、結算、重播疊圖）
├── game_hud.py          # 遊戲中的字卡（街機風、遠距離可讀、畫面中間淨空）
├── menu_settings.py     # 選單設定 ↔ 終端機參數
├── review.py            # 讀 outputs/ 的成績紀錄（拆局、統計、題目 ↔ 影片幀）
├── replay.py            # 遊戲影片重播
├── game.py              # 遊戲狀態機（COUNTDOWN → PROMPT → FEEDBACK → WAIT_NEUTRAL → RESULT）
├── logger.py            # CSV 記錄器（game_results + window_features）
├── judge.py             # 連續視窗判定（連續 N 次相同預測 → 確認）
├── window.py            # 滑動視窗（500ms 長度、200ms stride，70 維特徵）
├── calibration.py       # 站立校正 + EMA 基準更新
├── features.py          # 逐幀特徵計算（肩角、髖高、膝角等）
├── pose.py              # MediaPipe Pose 封裝
├── source.py            # Webcam / 影片檔統一介面
├── ui.py                # 骨架繪製、HUD、PIL 中文文字
├── config.py            # 所有可調參數（門檻、視窗長度、字型路徑等）
├── classifiers/
│   ├── base.py          # 分類器抽象介面
│   ├── rule.py          # 規則法分類器（jump > squat > 手臂 > none）
│   └── ml.py            # M6 ML 分類器（載入 .joblib 模型包）
├── tools/
│   ├── latency.py       # 從 CSV 計算各類別判定延遲
│   ├── record.py        # M6 錄製工具（提示＋參考線＋自動標記）
│   ├── dataset.py       # M6 逐幀 → 視窗資料集
│   ├── spot_check.py    # M6 人工抽查清單、角度對照
│   └── train_eval.py    # M6 四方法 LOSO 比較
├── tests/               # 62 個單元測試（無需鏡頭）
│   ├── test_features.py
│   ├── test_window.py
│   ├── test_rule.py
│   ├── test_judge.py
│   ├── test_calibration.py
│   └── test_game.py
├── assets/fonts/        # 選單點陣字 Press Start 2P（OFL 授權）
├── packaging/           # PyInstaller 打包設定與腳本
├── models/              # MediaPipe Pose 模型檔（不進版控）
└── outputs/             # CSV 輸出目錄（自動建立）
```

## 打包執行檔

```bash
# macOS：產出 dist/StretchGame.app
bash packaging/build_mac.sh
```

```bat
:: Windows：產出 dist\StretchGame\StretchGame.exe（整個資料夾一起複製）
packaging\build_windows.bat
```

- PyInstaller 只能在哪個系統打包就產出哪個系統的版本；沒有 Windows 電腦時，可在 GitHub Actions 手動執行 `build` workflow（`.github/workflows/build.yml`），同時產出兩個版本。
- 打包版的成績、影片、設定存到「文件/StretchGame」（開發時存在專案的 `outputs/`）。
- macOS 第一次開啟會要求鏡頭權限；被 Gatekeeper 擋下時在 Finder 對 App 按右鍵 → 打開。

---

## 執行測試

共 62 個測試，全部無需 Webcam：

```bash
python -X utf8 tests/test_features.py
python -X utf8 tests/test_window.py
python -X utf8 tests/test_rule.py
python -X utf8 tests/test_judge.py
python -X utf8 tests/test_calibration.py
python -X utf8 tests/test_game.py
```

---

## 分類器架構

目前使用規則法（`classifiers/rule.py`），判斷優先順序：

```
jump → squat → 手臂舉起（左/右 × 45/90/135/180°）→ none
```

`classifiers/base.py` 定義統一介面，之後可直接接入機器學習分類器（`classifiers/ml.py`），使用 `window_features` CSV 訓練，無需修改其他程式碼。

---

## 常用參數（`config.py`）

| 參數 | 預設 | 說明 |
|------|------|------|
| `WINDOW_MS` | 500 | 滑動視窗長度（毫秒） |
| `CONFIRM_WINDOWS` | 3 | 連續幾個視窗才確認 |
| `GAME_PROMPT_MS` | 4000 | 每題時間限制（毫秒） |
| `ARM_RAISED_MIN` | 30 | 肩角最小值才算舉起（度） |
| `ARM_SPIKE_DEG` | 60 | 視窗內肩角與中位數差超過此值的幀視為偵測閃跳、不列入統計（None 關閉） |
| `JUMP_ARM_MAX` | 120 | 任一手肩角超過此值時不判跳躍（手舉過頭肩膀會抬起） |
| `CAMERA_INDEX` | 0 | Webcam 編號 |

---

## 資料錄製與機器學習（M6）

本機一律使用 conda `stream` 環境（下列 `python` 指 `~/miniconda3/envs/stream/bin/python`）。

```bash
# 1. 錄製：每位受試者 10 種動作 × 10 次 + 無動作腳本 60 秒（約 9 分鐘）
python tools/record.py --subject S1 --save-video
#    開始前會做取景檢查：自然站立，只需肩、手肘、髖部在所有動作中都入鏡（約站 2 公尺）：
#    肩膀上方留 180° 舉手時手肘的空間、髖部下方留蹲下的空間（略超出 0.5 個肩寬以內也算合格）；
#    手腕 / 膝蓋 / 腳踝出畫面沒關係。
#    連續合格 1.5 秒才進入校正；錄製中肩 / 手肘出畫面超過 0.5 個肩寬才顯示紅字（蹲下、跳躍只看肩膀）
#    x = 作廢目前試次並重錄；空白鍵 = 暫停（繼續時本次重錄）；q = 存檔結束

# 2. 抽查：目標角度 vs 實測角度，抽 20% 試次對照影片
python tools/spot_check.py

# （選用）特徵或有效幀規則改了之後，用錄製影片重算逐幀特徵，不必重錄
#    寫回原位，原檔第一次會備份成 *_frames.orig.csv / *_trials.orig.csv（可重複執行）
#    舊檔沒有 video_frame 欄時用髖部高度自動對齊影片；對不上就停下來不寫檔
python tools/reprocess.py

# （選用）錄完才發現不能用的試次：事後排除，不改原始 CSV（另存 *_excluded.csv，可還原）
python tools/exclude.py --subject S1 --labels left_135 left_180 right_135 right_180 --reason "站太近"
python tools/exclude.py --list
python tools/exclude.py --subject S1 --labels left_135 --restore

# 3. 評估：規則法 / LR / RF / XGBoost，留一人交叉驗證，比較 500 與 1000ms 視窗
python tools/train_eval.py --save-models

# 3b. 過渡實驗：ML 另跑 {method}_tr，把舉手 / 放下途中的視窗當 none 訓練
python tools/train_eval.py --transition-none

# 4. 遊戲改用 ML 模型（視窗長度自動跟著模型）
python main.py --mode game --classifier ml --model models/ml_rf_500.joblib

# 規則法 + ML 混合（選用；最終演算法是規則法 v2.1，見 docs/ALGORITHM_HISTORY.md）
python tools/train_eval.py --hybrid --save-models
python main.py --mode game --classifier hybrid
```

- 影片（`--save-video`）固定 30 FPS、依每幀實際時間戳補幀寫入，錄製途中相機降幀播放速度也正確；`frames.csv` 的 `video_frame` 欄是該幀在影片中的幀編號，`out_of_frame` 欄記錄出畫面的關節。影片常超過 GitHub 100MB 上限，不要 commit。
- 錄製只存逐幀特徵（`data/raw/*_frames.csv`），`tools/dataset.py` 離線切視窗；同一份錄製可比較不同視窗長度。
- 視窗完全落在「保持」階段才標記為該動作；擺姿勢、放下的過渡視窗不當訓練資料，但會用來模擬即時判定（試次命中率、判定延遲）。
- 過渡實驗（`--transition-none`）：測試集不變，只多了訓練資料；報告會列出 `_tr` 與原方法的差值。`transition_false_rate`（手還在動卻判成動作的比例）下降是收穫，試次命中率下降、判定延遲變長是代價。保持開始前 `TRANSITION_MARGIN_MS`（300ms）內的視窗不算過渡，避免把已經舉到位的畫面標成 none。過渡視窗數量約為無動作腳本的 4 倍，所以訓練權重會分兩層調整：每個類別總權重相同，none 類別內部過渡與腳本各佔 `TRANSITION_NONE_SHARE`（預設 0.5）。
- 評估輸出在 `outputs/eval_時間/`：`summary.csv`、`report.md`（含成功標準檢查）、混淆矩陣、各類別 F1、各測試者 F1、特徵重要度、決策樹門檻（`tree_rules_*.txt`，和人工規則比較）。

---

## 開發進度

| 里程碑 | 內容 | 狀態 |
|--------|------|------|
| M0 | 環境、MediaPipe、基本骨架顯示 | ✅ 完成 |
| M1 | 逐幀特徵計算、除錯畫面 | ✅ 完成 |
| M2 | 站立校正、滑動視窗、規則分類 | ✅ 完成 |
| M3 | 連續視窗判定機制、overlay | ✅ 完成 |
| M4 | 遊戲狀態機、完整 UI | ✅ 完成 |
| M5 | CSV 輸出、自我驗收 | ✅ 完成 |
| M6 | 錄製工具、ML 分類器（LR / RF / XGBoost）、留一人交叉驗證評估 | 🔧 程式完成，待錄資料 |

---

## 授課課程

影像辨識應用及動作辨識導論
