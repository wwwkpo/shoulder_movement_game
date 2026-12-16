"""集中管理所有可調整的參數。之後的規則門檻、視窗長度、判定參數也都放這裡。"""
import sys
from pathlib import Path

# 打包成執行檔（PyInstaller）時：唯讀資源（models、字型）在 sys._MEIPASS，
# 輸出與設定寫到使用者的「文件/StretchGame」；開發時兩者都是專案目錄。
FROZEN = getattr(sys, "frozen", False)
BASE_DIR = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
USER_DIR = Path.home() / "Documents" / "StretchGame" if FROZEN else BASE_DIR

# ---------- 輸入 ----------
CAMERA_INDEX = 0            # 筆電內建鏡頭通常是 0，外接的試 1
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720
CAMERA_FPS = 30
VIDEO_FPS = 30               # 錄製影片固定 FPS（tools/record.py 依實際時間戳補幀；不可低於相機 FPS）
# Windows 開鏡頭很慢或打不開時改成 True（改用 DirectShow）
USE_DSHOW_ON_WINDOWS = False

# ---------- 骨架模型 ----------
# 和 W2 用的同一個 .task 模型檔；FPS 太低可以換 pose_landmarker_lite.task
MODEL_PATH = BASE_DIR / "models" / "pose_landmarker_full.task"
MIN_POSE_DETECTION_CONFIDENCE = 0.5
MIN_POSE_PRESENCE_CONFIDENCE = 0.5
MIN_TRACKING_CONFIDENCE = 0.5

# ---------- 特徵 ----------
# 關鍵點 visibility 低於此值就視為「沒拍到」，該幀不計算特徵
VISIBILITY_THRESHOLD = 0.5
# 腳踝專用門檻（筆電鏡頭俯角導致腳踝 confidence 偏低，單獨放寬）
ANKLE_VISIBILITY_THRESHOLD = 0.2
# 關鍵點超出畫面邊緣在「此值 × 肩寬」以內仍採用 MediaPipe 外插的位置（略出畫面通常還準）
OUT_OF_FRAME_TOLERANCE = 0.5
# 肩寬（像素）小於此值視為偵測異常，避免除以極小值
MIN_SHOULDER_WIDTH_PX = 20

# ---------- 顯示 ----------
MIRROR_DISPLAY = True       # 畫面左右翻轉像照鏡子；只影響顯示，不影響偵測
WINDOW_NAME = "Stretch Game"

# ---------- 輸出 ----------
OUTPUT_DIR = USER_DIR / "outputs"
SETTINGS_PATH = USER_DIR / "settings.json"   # 選單設定（玩家、分類器、記錄…）

# ---------- 校正（M2） ----------
CALIBRATION_SEC = 3          # 站立校正收集秒數
# 有效幀比例低於此值 → 校正失敗，要求重來
CALIBRATION_MIN_VALID_RATIO = 0.6
# v2.1 肩角閃跳過濾（window.py）：視窗內與中位數差 > ARM_SPIKE_DEG 的幀，該側手臂特徵不列入統計；None＝不過濾
ARM_SPIKE_DEG = 60
ARM_SPIKE_MIN_FRAMES = 3     # 視窗內有肩角的幀少於此數時不過濾（中位數不可靠）
ARM_SPIKE_MAX_SHARE = 1 / 3  # 閃跳幀超過此比例時不過濾（兩群差不多多 → 分不出哪邊是錯的，交給 std 判斷）
# 校正期間 hip_y_px 標準差 / 肩寬 超過此值 → 沒站穩，要求重來
CALIBRATION_MAX_HIP_STD_RATIO = 0.1

# ---------- 滑動視窗（M2） ----------
WINDOW_MS = 500            # 視窗長度（毫秒）
WINDOW_STRIDE_MS = 200       # 每隔多久輸出一個視窗（毫秒）
MIN_VALID_RATIO = 0.7        # 視窗內有效幀比例低於此值 → 該視窗無效

# ---------- 規則分類器門檻（M2） ----------
# 跳躍
JUMP_RISE = 0.25             # hip_rise_max 超過此值才算跳起來
JUMP_RANGE = 0.35            # hip_rise_max - hip_rise_min 超過此值才算跳起落下
# 以上兩個是沒有肩膀基準時的後備；平常用肩膀上升判斷跳躍（classifiers/rule.py _jump）
JUMP_SHOULDER_RISE = 0.15    # shoulder_rise_max 超過此值（肩膀比站立高 0.15 肩寬）
JUMP_SHOULDER_RANGE = 0.10   # shoulder_rise_max - min 超過此值（視窗內有起落）
# v2.1：任一手肩角最大值超過此值 → 不判跳躍。手舉過頭時肩膀會跟著抬起（S1 試玩舉 180° 途中
# shoulder_rise_max 0.16–0.17 → 誤判 jump）；錄製資料中真實跳躍視窗手臂最大肩角 p99 = 73°。None＝不檢查
JUMP_ARM_MAX = 120
# 蹲下
SQUAT_DROP = -0.3            # hip_rise_mean 低於此值（髖部比站立低 0.3 個肩寬）
SQUAT_SHOULDER_DROP = -0.3   # 髖部整窗看不到時：shoulder_rise_mean 低於此值也算蹲下
# v2（2026-12-14，只用 S1–S3 掃描決定）：蹲下改看肩膀。v1 只看髖部時，S3 髖部基準漂移→舉手誤觸蹲下、
# S2 蹲得淺（髖 −0.24、肩 −0.55）→漏判；改後 S1–S3 蹲下 F1 0.52 → 0.86、試次命中 0.775 → 0.832
SQUAT_MODE = "shoulder"      # "hip"（v1：看髖部，看不到才看肩膀）| "shoulder" | "both" | "either"（classifiers/rule.py）
# 手臂判定
ARM_RAISED_MIN = 30          # 肩角 >= 此值才算舉起（主手）
OTHER_ARM_RAISED_MIN = 40    # 「另一隻手」門檻：只用於「兩手同舉→none」判斷，防止身體傾斜誤觸發
# v2：140 → 110。140 時手腕位置不準 / 手臂略彎就判失敗（S1–S3 規則法判錯主因之一）；
# 掃 90–140：90/100/110 試次命中同為 0.857（140 為 0.832），取最保守的 110；完全不檢查則誤觸 1.71 → 2.74 次／分
ELBOW_STRAIGHT_MIN = 110     # 肘角 >= 此值才算手臂打直
ARM_STABLE_STD = 12          # 肩角 std <= 此值才算維持住（不是在移動中）
# 角度分界（45/90/135/180 四級）
ARM_ANGLE_BOUNDARIES = (67.5, 112.5, 145.0)
# 肩角 >= 此值（180° 等級）時不檢查手肘打直：手舉到頭頂時手腕常被放錯位置，肘角不可信
ELBOW_CHECK_MAX_ANGLE = ARM_ANGLE_BOUNDARIES[2]

# 規則法 v1（S1–S3 ML 階段的 baseline，commit b89b0e5）的門檻快照：
# RuleClassifier(RULE_V1) 永遠重現 v1，不受上面門檻之後調整影響（train_eval 方法名 rule_v1）
RULE_V1 = {
    "JUMP_RISE": 0.25, "JUMP_RANGE": 0.35, "JUMP_SHOULDER_RISE": 0.15, "JUMP_SHOULDER_RANGE": 0.10,
    "JUMP_ARM_MAX": None,
    "SQUAT_MODE": "hip", "SQUAT_DROP": -0.3, "SQUAT_SHOULDER_DROP": -0.3,
    "ARM_RAISED_MIN": 30, "OTHER_ARM_RAISED_MIN": 40, "ELBOW_STRAIGHT_MIN": 140, "ARM_STABLE_STD": 12,
    "ARM_ANGLE_BOUNDARIES": (67.5, 112.5, 145.0), "ELBOW_CHECK_MAX_ANGLE": 145.0,
}

# ---------- classify 模式監控（M2） ----------
# 當前肩寬與校正基準相差超過此比例 → 提示「請回到原位」且不輸出預測
SHOULDER_WIDTH_DRIFT_RATIO = 0.25

# ---------- 字型（classify 模式中文 HUD；M4 遊戲畫面沿用） ----------
# 依序嘗試，取第一個存在的字型檔（ui.py 載入一次後快取）；全部找不到時 put_text_pil 退回英文
# 新版 macOS 的蘋方不在 /System/Library/Fonts，所以後面接黑體、冬青黑體、Arial Unicode
FONT_CANDIDATES = [
    "C:/Windows/Fonts/msjh.ttc",                          # Windows 微軟正黑體
    "C:/Windows/Fonts/msyh.ttc",                          # Windows 微軟雅黑
    "/System/Library/Fonts/PingFang.ttc",                 # macOS 蘋方（舊版路徑）
    "/System/Library/Fonts/STHeiti Medium.ttc",           # macOS 黑體
    "/System/Library/Fonts/Hiragino Sans GB.ttc",         # macOS 冬青黑體
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
    "/Library/Fonts/Arial Unicode.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",  # Linux
]

# 粗體中文字型（標題、題目；找不到時退回上面的一般字型）
FONT_BOLD_CANDIDATES = [
    "C:/Windows/Fonts/msjhbd.ttc",                        # Windows 微軟正黑體 粗體
    "C:/Windows/Fonts/msyhbd.ttc",                        # Windows 微軟雅黑 粗體
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
]
# 數字與英文標籤字型（等寬數字，畫面上的分數、秒數、角度用）；找不到時退回中文字型
FONT_NUM_CANDIDATES = [
    "C:/Windows/Fonts/bahnschrift.ttf",                   # Windows DIN 風格（可變粗細）
    "C:/Windows/Fonts/segoeuib.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "/System/Library/Fonts/SFNSMono.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
]
# 選單的街機風點陣字（只有英數；中文仍用上面的粗體）。OFL 授權，隨程式附在 assets/fonts/
PIXEL_FONT_PATH = BASE_DIR / "assets" / "fonts" / "PressStart2P-Regular.ttf"

# ---------- 判定機制（M3） ----------
# 連續 N 個有效視窗相同預測 → 判定成立
CONFIRM_WINDOWS = 3
# 機率需超過此門檻才計入連續計數（規則法固定 1.0；ML 分類器用）
PROB_THRESHOLD = 0.7
# 判定成立後在畫面顯示大字提示的持續時間（毫秒）
CONFIRM_DISPLAY_MS = 1000

# ---------- 遊戲（M4） ----------
GAME_COUNTDOWN_MS = 3000     # 開局倒數長度（毫秒）
GAME_PROMPT_MS = 4000        # 每題時間限制（毫秒）。3000 → 4000：S1 試玩反應 1.1–1.4 s + 舉手 0.7 s + 確認 0.9 s ≈ 2.9 s，3 s 太緊
GAME_FEEDBACK_MS = 1000      # 成功/逾時回饋顯示時間（毫秒）
GAME_WAIT_NEUTRAL_MS = 2000  # 等待回到中立姿勢的最長時間（毫秒）

# ---------- 自動基準更新（M4） ----------
# 每幀在預測為 none 且站穩時，以 EMA 緩慢修正 base_hip_y_px
# alpha = 1 - exp(-dt / BASELINE_UPDATE_TAU)，不受 FPS 影響
BASELINE_UPDATE_TAU = 15.0        # EMA 時間常數（秒）：~50s 修正 95%
BASELINE_UPDATE_MAX_STD = 0.05    # 視窗內 hip_rise std 超過此值 → 不更新（身體晃動中）
BASELINE_UPDATE_MAX_OFFSET = 0.3  # 視窗 hip_rise_mean 絕對值超過此值 → 不更新（蹲下/跳躍）

# ---------- 分類器切換（預留給 M6 ML 分類器） ----------
CLASSIFIER = "rule"          # "rule"（最終：規則法 v2.1；v2 由 S4 盲測定案，S1 試玩後小修）| "ml" | "hybrid"

# ---------- 資料錄製（M6，tools/record.py） ----------
DATA_DIR = BASE_DIR / "data"           # 錄製資料根目錄（raw/ 底下放逐幀 CSV）
RECORD_TRIALS_PER_LABEL = 10           # 每種動作每人錄幾次
RECORD_PREP_MS = 1500                  # 提示出現 → 開始保持（擺到位的時間，此段不當訓練資料）
RECORD_HOLD_MS = 2000                  # 保持姿勢時間（此段視窗標記為目標類別）
RECORD_REST_MS = 1500                  # 放下休息時間（不當訓練資料）
RECORD_NONE_SEGMENT_MS = 10000         # 無動作腳本每段長度（6 段共 60 秒）
# 無動作腳本：(代號, 畫面提示)；依序錄製，全部標記為 none
RECORD_NONE_SCRIPT = [
    ("stand",        "自然站立"),
    ("walk",         "原地走動"),
    ("sway",         "身體小幅晃動"),
    ("scratch_head", "抓頭、整理頭髮"),
    ("adjust",       "調整站姿"),
    ("arm_swing",    "手臂自然擺動"),
]

# ---------- 機器學習（M6，classifiers/ml.py、tools/train_eval.py） ----------
# --classifier ml 時預設載入的模型檔（由 tools/train_eval.py --save-models 產生）
ML_MODEL_PATH = BASE_DIR / "models" / "ml_rf_500.joblib"
ML_RANDOM_STATE = 42                   # 模型隨機種子（讓結果可重現）

# ---------- 混合判斷（classifiers/hybrid.py，--classifier hybrid） ----------
# 混合判斷（選用）。最終演算法是規則法 v2（CLASSIFIER = "rule"）：S4 盲測時 rule v2、混合 conf
# 試次命中 0.91 平手（差 ≤ 3 試次），依預先定好的規則選較簡單的規則法（docs/ALGORITHM_HISTORY.md）
HYBRID_STRATEGY = "conf"               # "conf" | "veto" | "gate"
HYBRID_CONF = 0.6                      # conf 策略：ML 機率低於此值時退回規則法
HYBRID_MODEL_PATH = BASE_DIR / "models" / "ml_xgb_500.joblib"   # 混合用的基底 ML 模型
# 過渡視窗（舉手途中 prep、放下 rest）當 none 訓練時，prep 視窗需在保持開始前至少這麼久結束，
# 避免把「已經舉到位、只是還沒進入保持」的視窗標成 none
TRANSITION_MARGIN_MS = 300
# 過渡視窗當 none 時，none 類別內「過渡視窗」佔的權重比例（其餘給無動作腳本）。
# 過渡視窗數量約為腳本的 4 倍，不調整的話 none 幾乎只代表「手在動、手放下」，
# 抓頭、走動等腳本行為會被稀釋。0.5 = 兩者各佔 none 類別一半的權重。
TRANSITION_NONE_SHARE = 0.5

# ---------- 取景檢查（錄製前，framing.py） ----------
# S1 第一次錄製時人站太近：舉手出畫面上緣、腳踝與蹲下的膝蓋出畫面下緣，135°/180°/蹲下資料幾乎全壞
FRAMING_MARGIN = 0.02          # 畫面四邊保留的邊界（佔寬 / 高的比例）
FRAMING_HEADROOM_RATIO = 1.1   # 肩膀上方需留「上臂長 × 此倍數」的空間（180° 側舉時手肘不出畫面）
FRAMING_SQUAT_DROP_SW = 1.5    # 髖部下方需留「肩寬 × 此倍數」的空間（蹲下時髖部不出畫面）
FRAMING_OK_MS = 1500           # 取景連續合格這麼久才開始校正
