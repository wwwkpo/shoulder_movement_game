# 課間肩部伸展體感遊戲

課程「影像辨識應用及動作辨識導論」期末專題。
用筆電 Webcam + MediaPipe Pose 辨識手臂側舉角度與全身動作，做成「依提示做出指定伸展姿勢」的體感遊戲。

---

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
3. **20 題提示**：螢幕顯示目標動作，需在 3 秒內完成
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

執行遊戲時加 `--log`，會在 `outputs/` 產生兩個 CSV：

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
| `{feature}_{stat}` × 65 | 視窗特徵（13 種特徵 × 5 統計量） |

---

## 專案結構

```
stretch_game/
├── main.py              # 主入口（viewer / classify / game 三種模式）
├── game.py              # 遊戲狀態機（COUNTDOWN → PROMPT → FEEDBACK → WAIT_NEUTRAL → RESULT）
├── logger.py            # CSV 記錄器（game_results + window_features）
├── judge.py             # 連續視窗判定（連續 N 次相同預測 → 確認）
├── window.py            # 滑動視窗（500ms 長度、200ms stride，65 維特徵）
├── calibration.py       # 站立校正 + EMA 基準更新
├── features.py          # 逐幀特徵計算（肩角、髖高、膝角等）
├── pose.py              # MediaPipe Pose 封裝
├── source.py            # Webcam / 影片檔統一介面
├── ui.py                # 骨架繪製、HUD、PIL 中文文字
├── config.py            # 所有可調參數（門檻、視窗長度、字型路徑等）
├── classifiers/
│   ├── base.py          # 分類器抽象介面
│   └── rule.py          # 規則法分類器（jump > squat > 手臂 > none）
├── tools/
│   └── latency.py       # 從 CSV 計算各類別判定延遲
├── tests/               # 62 個單元測試（無需鏡頭）
│   ├── test_features.py
│   ├── test_window.py
│   ├── test_rule.py
│   ├── test_judge.py
│   ├── test_calibration.py
│   └── test_game.py
├── models/              # MediaPipe Pose 模型檔（不進版控）
└── outputs/             # CSV 輸出目錄（自動建立）
```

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
| `GAME_PROMPT_MS` | 3000 | 每題時間限制（毫秒） |
| `ARM_RAISED_MIN` | 30 | 肩角最小值才算舉起（度） |
| `CAMERA_INDEX` | 0 | Webcam 編號 |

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

---

## 授課課程

影像辨識應用及動作辨識導論
