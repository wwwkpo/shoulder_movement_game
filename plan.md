# 課間 3 分鐘肩部伸展體感遊戲 — 開發計畫（規則法雛型 + 機器學習）

> 給 Claude Code 的執行計畫。依里程碑順序實作，每個里程碑完成後跑測試並停下來，
> 列出「需要使用者用 Webcam 實測確認的項目」，等使用者回報後再進行下一個。

## 進度總覽（2026-12-04 更新）

| 里程碑 | 內容 | 程式 | 需 Webcam 實測的項目 |
|---|---|---|---|
| M0–M1 | 環境、骨架、逐幀特徵 | ✅ | 骨架與角度顯示 |
| M2 | 校正、滑動視窗、規則分類 | ✅ | 11 類逐一做、無動作腳本不誤判 |
| M3 | 連續視窗判定、延遲量測 | ✅ | 0.5 / 1 秒視窗延遲 ≤ 1.5 秒 |
| M4 | 遊戲狀態機與畫面 | ✅（字型、版面已修） | 遊戲畫面（字型修正後尚未用鏡頭確認） |
| M5 | CSV 輸出 | ✅ | 5 人各玩一回合（≥ 17/20、≤ 1.5 秒） |
| M6 | 錄製工具、ML 分類器、四方法比較、過渡實驗 | ✅ | **錄製工具尚未用鏡頭跑過；5 人資料未錄** |

實測結果請記在這張表（或另開紀錄檔），目前 repo 裡沒有 M2–M5 的實測紀錄。

- 單元測試：7 個測試檔全部通過（含 `tests/test_ml.py` 合成 3 位受試者完整流程）
- 合成資料上的指標只代表流程能跑通，不能當成果；真正的比較要等 5 人資料
- 本機環境：conda `stream`（Python 3.11.11、numpy 1.26.4、scikit-learn 1.9.1、xgboost 3.4.2）；
  安裝新套件前先 dry-run，numpy 須維持 1.26.4（mediapipe 依賴的 tensorflow 2.15 需要 numpy 1.x）

## 0. 背景與範圍

課程「影像辨識應用及動作辨識導論」期中專題。用筆電 Webcam + MediaPipe Pose 辨識手臂側舉角度與全身動作，做成「依提示做出指定伸展姿勢」的體感遊戲。

**範圍：先做規則法雛型確認遊戲能正常運作（M2–M5），再加機器學習（M6）。** 依期中提案比較四種方法：規則法、Logistic Regression、Random Forest、XGBoost（不做深度學習）。原計畫不做 XGBoost，M6 依提案改為納入。

使用情境：
- 單人、正面拍攝、室內光線充足；筆電放桌上，人退後約 2 公尺；肩、手肘、髖部入鏡即可（手腕 / 膝 / 腳踝可出畫面）
- 一回合 20 個提示，每個提示限時 4 秒（原提案 3 秒；S1 試玩後放寬，見 docs/ALGORITHM_HISTORY.md）
- 手臂一律由身體側面舉起（側舉）、一次只舉一隻手；不做前舉（正面拍攝時 2D 角度會縮短）

### 11 個類別

| label | 說明 |
|---|---|
| `left_45` `left_90` `left_135` `left_180` | 左手側舉（受試者本人的左手） |
| `right_45` `right_90` `right_135` `right_180` | 右手側舉 |
| `squat` | 蹲下 |
| `jump` | 跳躍 |
| `none` | 無動作（站立、走動、晃動、抓頭、調整站姿、手臂自然擺動） |

肩角定義：上臂（肩→肘）與軀幹（肩→髖）的夾角。

### 驗收標準（雛型階段）
- 一回合 20 個提示，至少正確判定 17 個
- 姿勢到位後 ≤ 1.5 秒完成判定
- 輸出逐題結果 CSV 與視窗特徵 CSV

## 1. 環境與課程程式碼慣例

- Python：使用 `pip install mediapipe` 能成功的版本（3.10–3.12 最保險；3.13 + mediapipe 0.10.32 也已測過可安裝）
- 套件：見 `requirements.txt`（mediapipe、opencv-python、numpy、pandas、pillow；M6 加 scikit-learn、xgboost、joblib、matplotlib）
- 本機開發一律用 conda `stream` 環境：`~/miniconda3/envs/stream/bin/python`（沒有 pytest，測試直接 `python tests/test_xxx.py`）
- 模型檔：`models/pose_landmarker_full.task`（和課程 W2 同一個；FPS 不夠可換 `pose_landmarker_lite.task`）。
  沒有的話從 MediaPipe 官方下載：
  `https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task`
- **沿用課程寫法**：
  - W2：MediaPipe **Tasks API**，`vision.PoseLandmarker`，`RunningMode.VIDEO`，`landmarker.detect_for_video(mp_image, timestamp_ms)`。不要改用舊版 `mp.solutions.pose`。
  - W4：三點夾角用向量內積 + `np.arccos(np.clip(...))`，長度乘積 ≤ 1e-12 時回傳 None。
  - W1/W3：路徑用 `pathlib`，CSV 用 `encoding="utf-8-sig"`、`newline=""`。

## 2. 架構原則（不可違反）

1. **規則法與之後的模型吃同一份「視窗特徵」**。規則法不得直接讀 landmarks，只能讀 `window.py` 產生的特徵 dict。
2. **分類器統一介面**：`classifiers/base.py`
   ```python
   class Classifier:
       def predict(self, window_features: dict) -> tuple[str, float]:  # (label, prob)
   ```
   規則法沒有機率，先固定回傳 1.0。之後的 `classifiers/ml.py` 實作同一介面，由 `config.CLASSIFIER = "rule" | "ml"` 切換。
3. **輸入來源可切換 Webcam / 影片檔**（`--video path`），方便重複測試，也是 Demo 備案。
4. **時間一律用 timestamp_ms**，視窗長度、間隔、延遲都用毫秒計算，不寫死幀數（筆電實際 FPS 可能不到 30）。
5. **所有門檻、參數放 `config.py`**，程式內不寫魔術數字。

### 目錄結構

```
stretch_game/
├── plan.md
├── requirements.txt
├── config.py          # ✅ 所有參數（M6 加錄製、ML、字型候選清單）
├── source.py          # ✅ Webcam / 影片輸入，回傳 (frame, timestamp_ms)
├── pose.py            # ✅ PoseLandmarker 包裝，回傳 (33,4) [x_px, y_px, z, visibility]
├── features.py        # ✅ 正規化、夾角、逐幀特徵
├── ui.py              # ✅ 骨架、角度標示、遊戲 HUD、中文字型（快取、置中）
├── main.py            # ✅ viewer / classify / game；--classifier rule|ml
├── calibration.py     # ✅ M2 站立校正 + EMA 基準更新
├── window.py          # ✅ M2 滑動視窗與統計（可指定視窗長度）
├── classifiers/
│   ├── __init__.py    # ✅ make_classifier()
│   ├── base.py        # ✅ M2 統一介面
│   ├── rule.py        # ✅ M2 規則法
│   └── ml.py          # ✅ M6 載入 .joblib 模型包
├── judge.py           # ✅ M3 連續視窗確認
├── game.py            # ✅ M4 遊戲狀態機
├── logger.py          # ✅ M5 CSV 輸出
├── tools/
│   ├── latency.py     # ✅ M3 判定延遲
│   ├── record.py      # ✅ M6 錄製工具（提示＋參考線＋自動標記）
│   ├── dataset.py     # ✅ M6 逐幀 → 視窗資料集（含過渡視窗標記）
│   ├── spot_check.py  # ✅ M6 目標 vs 實測角度、20% 抽查清單
│   ├── reprocess.py   # ✅ M6 用錄製影片重算逐幀特徵（規則改了不必重錄）
│   ├── exclude.py     # ✅ M6 事後排除 / 還原試次（*_excluded.csv，不改原始 CSV）
│   └── train_eval.py  # ✅ M6 四方法 LOSO 比較、過渡實驗
├── data/raw/          # M6 錄製資料（進版控，交付物「標記資料集」）
├── models/            # .task / .joblib 模型檔（不進版控）
├── outputs/           # 執行輸出（不進版控）
└── tests/             # ✅ 7 個測試檔全部通過
    ├── test_features.py
    ├── test_window.py
    ├── test_rule.py
    ├── test_calibration.py
    ├── test_judge.py
    ├── test_game.py
    └── test_ml.py     # M6
```

## 3. 已完成部分（M0、M1）— 先驗證再往下

開始前先執行 `python tests/test_features.py`，應全部通過。

已確定的設計（後續程式要遵守）：
- **座標**：`pose.py` 已把 MediaPipe 的正規化 x/y 乘回像素。16:9 畫面直接用正規化座標算夾角會失真。
- **正規化**：原點＝髖部中心、單位＝肩寬（像素）、y 往上為正、x 往**受試者本人左邊**為正（用左右肩相對位置決定方向，因此鏡像與否不影響特徵）。
- **偵測一律對未翻轉的原始影格做**；顯示時才鏡像。繪圖順序：骨架畫在原始影格 → 翻轉 → 文字最後畫。
- **visibility**：必要關鍵點（左右肩）任一 < `VISIBILITY_THRESHOLD`，或超出畫面邊緣超過 `OUT_OF_FRAME_TOLERANCE`（0.5 肩寬）時該幀無效
  （略出畫面時 MediaPipe 外插的位置通常還準，例如 180° 時手肘稍微超過上緣，肩角仍對；選用點同一個容許量），畫面提示 “Step back (shoulders-elbows-hips)”。
  選用關鍵點（腕、膝、踝）看不到或出畫面時該幀仍有效，相關特徵為 NaN（手腕 → 肘角、手腕位置；膝 / 踝 → 膝角、`hip_ankle_height`）。
  視窗統計略過 NaN；整窗都缺 → NaN。規則法遇到肘角 NaN 時只看肩角（不檢查手肘打直）；LR 先補中位數並加缺值指示欄，RF / XGBoost 直接處理 NaN。
- 逐幀特徵 `FEATURE_NAMES`（12 個）：
  `L/R_shoulder_angle`、`L/R_elbow_angle`、`L/R_knee_angle`、`L/R_wrist_dx`、`L/R_wrist_dy`（手腕相對同側肩膀，dx 往身體外側為正）、`hip_ankle_height`、`torso_tilt`
- `raw`：`hip_y_px`、`shoulder_width_px`、`shoulder_y_px`（給校正與跳躍/蹲下判斷用）
- **手肘看不到**（蹲下時垂著的手掉出下緣）：該側肩角、肘角為 NaN，該幀仍有效；規則法視為該手沒舉，蹲下靠 `shoulder_rise` 判斷。錄製時蹲下 / 跳躍不因手肘出畫面跳紅字。
- **髖部看不到**（站太近、蹲下時髖部掉出畫面下緣）：該幀仍有效；肩角的軀幹方向改用影像垂直線，膝角 / `hip_ankle_height` / `torso_tilt` / `hip_y_px` 為 NaN。校正（站立）時髖部仍須看得到。

**已知限制（重要）**：髖部中心是正規化原點，所以正規化後「髖部高度」永遠是 0，跳躍/蹲下必須和「站立校正基準」比較（見 M2）。另外正面拍攝時蹲下的膝蓋是往鏡頭方向彎，**2D 膝角不一定明顯變小**，蹲下判斷要以髖部高度為主、膝角為輔。

## 4. 里程碑

### M2 — 站立校正、滑動視窗、規則分類

**calibration.py**
- 開局請使用者自然站立 `CALIBRATION_SEC = 3` 秒，收集有效幀
- 基準值取中位數：`base_hip_y_px`、`base_shoulder_width_px`、`base_hip_ankle_height`
- 有效幀少於期望幀數的 60% → 校正失敗，要求重來
- 校正後每幀加兩個特徵：`hip_rise = (base_hip_y_px - hip_y_px) / base_shoulder_width_px`、`shoulder_rise`（肩膀中心，同樣定義），往上為正；兩個基準都做 EMA 更新

**window.py**
- 以 timestamp 維護緩衝；每 `WINDOW_STRIDE_MS = 200` 產生一個視窗，長度 `WINDOW_MS`（可設 500 或 1000，預設 1000）
- 視窗內有效幀比例 < `MIN_VALID_RATIO = 0.7` → 該視窗無效（回傳 None，不送分類）
- 對 14 個逐幀特徵（12 + `hip_rise` + `shoulder_rise`）各算 `mean`、`std`、`max`、`min`、`delta`（末幀 − 首幀），
  欄位名格式 `{feature}_{stat}`，例如 `L_shoulder_angle_mean`，共 70 維；欄位順序固定，存成 `WINDOW_FEATURE_NAMES`

**classifiers/rule.py**（門檻全部放 config；以下是最終 v2 的值，完整變動過程見 docs/ALGORITHM_HISTORY.md）
判斷優先順序：jump → squat → 手臂 → none
1. `jump`：`shoulder_rise_max > JUMP_SHOULDER_RISE = 0.15` 且 `shoulder_rise_max - shoulder_rise_min > JUMP_SHOULDER_RANGE = 0.10`（肩膀上升且有起落）；
   沒有肩膀基準時退回 `hip_rise_max > JUMP_RISE = 0.25` 且 `hip_rise` 起伏 `> JUMP_RANGE = 0.35`。
   改看肩膀的原因（S1）：小跳時髖部只起伏約 0.2–0.25 肩寬，原本的起伏門檻 0.35 永遠達不到（跳躍視窗 recall 0）；
   髖部基準也較會漂移（右 90° 時 hip_rise 中位數就有 0.15）。跳躍視窗肩膀最高點中位數 0.2、起伏 0.16，
   其他標記動作肩膀最高點 p99 只有 0.11。改後跳躍視窗 recall 0 → 0.77，整體 macro-F1 0.80 → 0.885，無動作誤判率不變；
   跳躍試次（連續 3 窗判定）命中 10/10、平均延遲 867ms。
   註：train_eval.simulate_trials 原本沒跳過作廢 / 排除的試次，已修正（視窗帶 trial_discarded 欄）
2. `squat`（v2，`SQUAT_MODE = "shoulder"`）：`shoulder_rise_mean < SQUAT_SHOULDER_DROP = -0.3`；肩膀基準沒有時退回 `hip_rise_mean < SQUAT_DROP = -0.3`。
   v1 是「看髖部、髖部看不到才看肩膀」：S3 髖部基準漂移 → 舉手誤觸蹲下，S2 蹲得淺（髖 −0.24、肩 −0.55）→ 漏判；改後 S1–S3 蹲下 F1 0.52 → 0.86
3. 手臂（左右各自判斷）：
   - 舉起條件：`shoulder_angle_mean >= ARM_RAISED_MIN = 30` 且 `elbow_angle_mean >= ELBOW_STRAIGHT_MIN = 110`（v2；v1 為 140）且 `shoulder_angle_std <= ARM_STABLE_STD = 12`（維持住才算）
     - 肘角 NaN（手腕看不到）或肩角 `>= ELBOW_CHECK_MAX_ANGLE`（= 145°，180° 等級）時不檢查手肘：手舉到頭頂時手腕貼近 / 超出上緣，MediaPipe 會放錯位置。S1 補錄時 180° 手臂打直，肘角卻只量到 58–155°，改後左 / 右 180° 視窗 recall 0.74 / 0.57 → 0.93 / 1.00，無動作誤判 5 → 7（/221）
   - 兩手同時舉起 → `none`（遊戲規定一次一隻手；另一手門檻 `OTHER_ARM_RAISED_MIN = 40`）
   - 角度分級：取最接近者，分界 `67.5 / 112.5 / 145`
4. 其他 → `none`

**main.py 擴充**：`--mode viewer`（現有 M1 畫面）、`--mode classify`（加上校正流程，畫面顯示即時預測 label 與目前視窗統計）

**測試**：
- `test_window.py`：用合成時間序列驗證視窗切法、統計值、無效視窗、時間戳記非均勻（模擬 FPS 20）時視窗長度仍正確
- `test_rule.py`：用 `tests/test_features.py` 的 `make_pose()` 產生合成序列，驗證 11 類都能分對；兩手同舉 → none；手臂移動中（std 大）→ none

**需使用者實測**：`python main.py --mode classify`，11 類逐一做，確認預測正確；照 §5 的無動作腳本做一遍，確認不會被誤判。

### M3 — 判定機制

**judge.py**
- 連續 `CONFIRM_WINDOWS = 3` 個有效視窗預測同一類、且 `prob > PROB_THRESHOLD = 0.7` → 判定成立，回傳 `(label, confirm_ts)`
- 無效視窗會打斷連續計數
- 提供 `reset()`，換題時呼叫

**延遲量測**：`main.py --mode classify --log` 輸出每個視窗的 `(ts, pred, prob, confirmed)`；寫一個 `tools/latency.py` 讀 CSV，計算「單一視窗第一次預測為某類」到「該類判定成立」的時間。

**測試**：`test_judge.py`（連續計數、中斷、機率不足、reset）

**需使用者實測**：0.5 秒和 1 秒兩種視窗的判定延遲都要 ≤ 1.5 秒。

### M4 — 遊戲

**game.py 狀態機**
```
CALIBRATE → COUNTDOWN(3s) → PROMPT(4s) → FEEDBACK(1s) → WAIT_NEUTRAL → PROMPT ... → RESULT
```
- 20 個提示：10 個動作類別（不含 none）各 2 次，打亂順序，且不連續出現同一類
- PROMPT：
  - 只有判定為**目標類別**才算成功並結束該題（舉到 135° 途中經過 45°、90° 是正常的，不能因為先判到 90° 就判錯）
  - 期間判定成立的非目標類別記錄下來；逾時則該題失敗，`predicted` 記錄出現最多次的非目標類別（沒有則記 `none`）
- WAIT_NEUTRAL：等 judge 判到 `none`（最多 2 秒）再出下一題，避免上一題姿勢延續；換題時 `judge.reset()`
- `reaction_time` = 判定成立時間 − 提示出現時間

**畫面（ui.py 擴充）**
- 側舉提示：在對應肩膀畫目標角度參考線。起點＝肩膀，方向＝肩→髖單位向量往身體外側旋轉目標角度，長度＝上臂＋前臂長度（從當前 landmarks 算）。人側傾時參考線會跟著轉。
- 蹲下/跳躍提示：只顯示文字
- 顯示提示文字、倒數條、目前分數、題號；判定成功/失敗的回饋
- 中文顯示：cv2.putText 不支援中文，用 PIL 繪製。字型路徑放 config：Windows `C:/Windows/Fonts/msjh.ttc`、macOS `/System/Library/Fonts/PingFang.ttc`；找不到字型就退回英文
- 鏡像顯示時參考線與文字位置要正確（參考 `ui.draw_angle_labels` 的做法）

**RESULT 畫面**：總分、正確率、平均反應時間、各類別錯誤次數；按 r 再玩、q 離開

**入口**：`python main.py --mode game`

**測試**：`test_game.py` 用假的 judge 事件序列驅動狀態機（不需鏡頭），驗證：成功、逾時、途經其他角度不判錯、WAIT_NEUTRAL 逾時、提示序列平衡且不連續重複

### M5 — 輸出與自我驗收

**logger.py**，輸出到 `outputs/`，檔名帶時間：
- `game_results_YYYYmmdd_HHMMSS.csv`：`player, round_id, prompt_idx, target, result(correct/timeout), predicted, reaction_time_s, prompt_start_ms`
- `window_features_YYYYmmdd_HHMMSS.csv`：`timestamp_ms, target(遊戲中的目標，非遊戲時空白), pred, prob, confirmed, *WINDOW_FEATURE_NAMES`
  — **這份格式就是之後機器學習的訓練資料格式**，欄位順序必須和 `WINDOW_FEATURE_NAMES` 一致
- 遊戲開始前可輸入玩家代號（`--player A`）

**需使用者實測**：5 位組員各玩一回合，記錄是否 ≥ 17/20、判定 ≤ 1.5 秒；所有失敗案例整理成「規則法失效案例」（之後說明為何需要機器學習）。

### M6 — 資料錄製與機器學習（S1–S4 完成；最終演算法＝規則法 v2.1，見 docs/ALGORITHM_HISTORY.md）

**tools/record.py**（錄製）
- 錄製前取景檢查（`framing.py`）：肩膀上方留「上臂長 × 1.1」（180° 時手肘不出畫面）、髖部下方留「肩寬 × 1.5」（蹲下時髖部不出畫面）、左右各留一個上臂長（預估位置超出邊緣 0.5 肩寬以內都算合格，與逐幀判定一致），連續合格 1.5 秒才校正。
  起因：S1 第一次錄製站太近（只拍到脖子到小腿），135°/180°/蹲下資料幾乎全壞，需重錄。
  原本要求腳踝入鏡、手腕不出畫面需站約 3 公尺太麻煩，改為只要求必要關鍵點（肩、肘、髖；之後髖部也改為選用，見蹲下改看肩膀），約 2 公尺即可
- 錄製中逐幀記錄出畫面的關節（`out_of_frame`）並顯示紅字；影片固定 30 FPS、依實際時間戳補幀寫入（`TimedVideoWriter`），並記錄 `video_frame`
  （S1 實測只有 15 FPS，原本影片標成 30 FPS 導致播放快兩倍；改用校正時實測 FPS 後，S4 錄製中又從 15 降到 9 FPS，影片快約 1.6 倍 → 改成依時間戳寫入）
- 校正 → 倒數 → 每個試次：準備 `RECORD_PREP_MS = 1500` → 保持 `RECORD_HOLD_MS = 2000` → 休息 `RECORD_REST_MS = 1500`
- 10 種動作各 `RECORD_TRIALS_PER_LABEL = 10` 次，打亂且不連續重複；之後依 §5 腳本錄無動作 6 段 × 10 秒
- 保持階段自動標記為目標類別；`x` 作廢重錄、空白鍵暫停（本次重錄）；`--save-video` 存原始影片供抽查
- 錄製期間與遊戲相同做髖部基準 EMA 更新，讓 hip_rise 與即時判定一致
- 輸出 `data/raw/{受試者}_{時間}_frames.csv`（逐幀）與 `_trials.csv`（試次起訖、作廢、實測平均肩角）

**tools/dataset.py**（離線切視窗）：只存逐幀，離線切成任意視窗長度，同一份錄製可比較 500 / 1000ms。
視窗完全落在同一試次的保持段（或無動作腳本）才標記；其餘為過渡視窗，保留給即時判定模擬。

**tools/spot_check.py**：各側舉類別目標角度 vs 實測平均肩角、角度落在其他等級的試次、隨機抽 20% 試次清單（含影片時間點）。

**tools/reprocess.py**：用錄製影片重跑 MediaPipe 重算逐幀特徵，標記沿用原 CSV；hip_rise 基準取 intro 站立幀中位數並照錄製規則 EMA 更新；試次的 hold_frames / 實測角度重算。舊檔（無 video_frame）用髖部像素高度自動對齊影片幀（開頭、結尾都要對得上）。原檔備份為 `.orig.csv`。

**tools/exclude.py**：事後排除錄完才發現不能用的試次（依受試者 / session + 類別或 trial_id），紀錄存在 `*_excluded.csv`；`dataset.load_trials()` 讀取時套用（discarded=1、excluded=1），reprocess 讀原始標記時不套用，所以重算不會蓋掉。`--restore` 還原、`--list` 查看。
S1（`S1_20261207_164300`）的 135° / 180° 因站太近、手肘被放錯位置而排除（影片與 CSV 保留，待其他受試者錄完後用 LOSO 比較加入與否）。

**tools/train_eval.py**（四方法比較）
- 規則法 / LR / RF / XGBoost，留一人交叉驗證（每位受試者輪流當測試者）
- 視窗層級：Macro-F1、漏判率、誤判率、相鄰容忍準確率、推論時間、混淆矩陣、各類別 F1、各測試者 F1
- 試次層級（模擬 judge）：試次命中率、判定延遲（保持開始 → 判定成立）、無動作每分鐘誤觸發
- 特徵重要度（RF、XGB）、深度 4 決策樹門檻（`tree_rules_*.txt`，和人工規則比較）
- `report.md` 自動檢查成功標準：Macro-F1 ≥ 0.80、漏判 / 誤判低於規則法、延遲 ≤ 1.5 秒
- XGBoost 用 `tree_method="exact"`：預設 hist 的切點貼在資料群邊緣，新受試者角度偏 4° 就會判錯
- 訓練權重 `sample_weights()`：每類總權重相同；none 內部過渡 / 腳本比例由 `TRANSITION_NONE_SHARE` 控制

**過渡實驗**（`--transition-none`）：每個 ML 方法另跑 `{method}_tr`，把舉手 / 放下途中的視窗當 none 訓練，
教模型「手還在動不算」（對應規則法的肩角 std 條件）。測試集不變；新指標 `transition_false_rate`。
保持開始前 `TRANSITION_MARGIN_MS = 300` 內的視窗不算過渡；過渡視窗數量約為腳本的 4 倍，
none 內部預設各佔一半權重（`TRANSITION_NONE_SHARE = 0.5`）。

**遊戲切換**：`python main.py --mode game --classifier ml --model models/ml_rf_500.joblib`，視窗長度自動跟著模型。

**混合判斷**（`classifiers/hybrid.py`，`--classifier hybrid`）：conf / veto / gate 三種「規則法 + ML」組合，
`train_eval.py --hybrid` 用 LOSO 比較，並輸出相對規則法的差值（`baseline_delta.csv`、`per_class_delta_*`、
`per_subject_*`）與規則法判錯歸因（`rescue_*.csv`）。正式方法由 `select_method()` 預先定好的標準選：
試次命中 > 規則法、無動作誤觸 ≤ 規則法、過渡誤判 ≤ 規則法 + 0.05。

**S1–S3 結果（2026-12-13）**：單獨 ML 都沒贏規則法（RF 視窗 F1 0.838 最高但試次命中 0.60）；
混合 conf（XGB，500ms）試次命中 0.775 → 0.822、延遲 666 → 455 ms、無動作誤觸 1.71 → 1.03 次／分，
但過渡誤判 0.41 → 0.62 未過標準 → **正式邏輯維持規則法**，conf 為候選，待第 4 位受試者或試玩確認。
提升幾乎都來自 S3（髖部基準漂移造成規則法舉手誤觸蹲下）。
資料備註：S3 原檔 subject 欄誤寫 S2，已修正（原檔 *.orig.csv）；S2 影片有模糊處理，無法用影片重算。

**規則法 v2 與 S4 盲測（2026-12-14）**：只用 S1–S3 開發 v2（蹲下改看肩膀、手肘門檻 140 → 110；S1–S3 試次命中 0.775 → 0.857）。
凍結 4 個候選（rule v1 / v2、混合 conf v1 / v2）與決策規則後在 S4 盲測：試次命中 0.90 / 0.91 / 0.91 / 0.91，
全部平手（差 ≤ 3 試次）→ 依預先定好的順序選 **規則法 v2**。四人 LOSO：v2 試次命中 0.870、macro-F1 0.901（v1 0.805 / 0.849）。

**需使用者實測**：
1. `python main.py --mode game` 確認遊戲畫面（中文、參考線、下方提示是否擋到身體）
2. `python tools/record.py --subject S1 --save-video` 先錄一位，確認提示、參考線、存檔正常
3. 5 位受試者錄完 → `python tools/spot_check.py` 抽查 → `python tools/train_eval.py --transition-none --save-models`
4. 依 `report.md` 決定遊戲用規則法或 ML（備案 2：ML 未優於規則法則維持規則法）；`TRANSITION_NONE_SHARE` 可試 0.25 / 0.5 / 0.75

## 5. 「無動作」測試腳本（每人 1 分鐘）

| 時間 | 動作 | 容易被誤判成 |
|---|---|---|
| 0–10 秒 | 自然站立 | 基準 |
| 10–20 秒 | 原地走動 | 跳躍 |
| 20–30 秒 | 身體小幅晃動 | 蹲下、跳躍 |
| 30–40 秒 | 抓頭、整理頭髮 | 135°、180° 側舉 |
| 40–50 秒 | 調整站姿 | 蹲下 |
| 50–60 秒 | 手臂自然擺動 | 45° 側舉 |

## 6. 給 Claude Code 的工作規則

- **GitHub Repo**：`https://github.com/wwwkpo/shoulder_movement_game.git`（固定，每次 push 都推到這裡）
- 依 M2 → M6 順序；每個里程碑完成後：跑 `tests/` 全部測試 → 列出改了哪些檔案 → 列出需要使用者 Webcam 實測的項目 → **停下來等回報**
- 沒有鏡頭可用時，以合成資料單元測試 + `--video` 模式驗證；不要假設實測結果
- 不更動 `features.py` 的座標約定與 `FEATURE_NAMES` 既有順序（可以往後新增）
- 新參數一律加到 `config.py` 並附中文註解
- 程式註解用繁體中文，畫面文字用中文（PIL），除錯畫面可用英文
- ML 分類器一律實作 `classifiers/base.py` 介面；規則法與 ML 吃同一份視窗特徵（`WINDOW_FEATURE_NAMES`）
- 本機執行用 conda `stream` 環境；不要用 `conda install` 動到 numpy（見進度總覽）

## 7. 尚未完成

- S5 錄製（S1–S4 已完成），可當第二位盲測者，也是 v2.1（S1 試玩後的修正）的獨立驗證
- S3 抽查標出的 14 個角度偏離、4 個手肘出畫面試次，看影片確認後決定是否排除
- 實測紀錄（每人一回合 ≥ 17/20、≤ 1.5 秒；用 `--log --save-video`，S1：v2 10/20 → v2.1 17/20、系統延遲中位數 0.8 秒，已達標；其他受試者待試玩）、Demo 影片、書面報告
- 附加功能（提案範圍外，有時間再做）：30° 細分、雙手組合動作、自動調整速度、音效與成績圖表
