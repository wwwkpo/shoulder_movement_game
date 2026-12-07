"""逐幀特徵計算：正規化、三點夾角、相對位置。

規則法和之後的機器學習模型都用這裡算出來的同一份特徵。

座標約定（正規化後）：
- 原點：髖部中心
- 單位：肩寬（像素）
- y 軸：往上為正（影像座標是往下為正，這裡翻過來比較直覺）
- x 軸：往受試者本人的「左邊」為正；用左右肩的相對位置決定方向，
        所以畫面有沒有鏡像翻轉都不影響特徵。

必要 / 選用關鍵點：
- 必要（REQUIRED_POINTS）：左右肩。任一看不到或「出畫面太多」→ 該幀無效
  （肩寬是正規化單位、肩膀高度是蹲下的後備判斷，少了就什麼都算不了）。
- 選用（OPTIONAL_POINTS）：手肘、手腕、髖、膝蓋、腳踝。看不到或出畫面時該幀仍有效，
  只把相關特徵設為 NaN（手肘 → 同側肩角、肘角；手腕 → 肘角、手腕位置；
  膝 / 腳踝 → 膝角、髖到腳踝高度）。
  手肘看不到通常是蹲下時垂著的手掉出畫面下緣：手臂特徵 NaN，蹲下仍可用肩膀高度判斷。
  這樣人站約 2 公尺、舉 180° 時手腕出畫面上緣、腳踝出下緣都不影響判定。
- 髖部看不到（例如站太近、蹲下時髖部掉出畫面下緣）：
  肩角的軀幹方向改用影像垂直線（正面站立時軀幹接近垂直），
  膝角、髖到腳踝高度、軀幹側傾、raw 的 hip_y_px 為 NaN；
  蹲下改看 raw 的 shoulder_y_px（校正後成為 shoulder_rise，見 calibration.py）。

出畫面容許量（OUT_OF_FRAME_TOLERANCE，單位肩寬）：
  關鍵點略出畫面時 MediaPipe 外插的位置通常還準（例如 180° 時手肘稍微超過上緣，
  肩角仍算得對），所以只有超出邊緣超過「容許量 × 肩寬」才當作看不到；
  S1 那種手腕遠在畫面外、位置用猜的情況才排除。visibility 不足一律當作看不到。
"""
import math

import numpy as np

import config
from pose import (
    L_ANKLE, L_ELBOW, L_HIP, L_KNEE, L_SHOULDER, L_WRIST,
    R_ANKLE, R_ELBOW, R_HIP, R_KNEE, R_SHOULDER, R_WRIST,
)

REQUIRED_POINTS = {
    "L_shoulder": L_SHOULDER, "R_shoulder": R_SHOULDER,
}
OPTIONAL_POINTS = {
    "L_elbow": L_ELBOW, "R_elbow": R_ELBOW,
    "L_wrist": L_WRIST, "R_wrist": R_WRIST,
    "L_hip": L_HIP, "R_hip": R_HIP,
    "L_knee": L_KNEE, "R_knee": R_KNEE,
    "L_ankle": L_ANKLE, "R_ankle": R_ANKLE,
}
NAN = float("nan")

# 特徵欄位順序固定，CSV 與之後的模型都依這個順序
FEATURE_NAMES = [
    "L_shoulder_angle", "R_shoulder_angle",
    "L_elbow_angle", "R_elbow_angle",
    "L_knee_angle", "R_knee_angle",
    "L_wrist_dx", "L_wrist_dy",      # 手腕相對同側肩膀；dx 往身體外側為正
    "R_wrist_dx", "R_wrist_dy",
    "hip_ankle_height",               # 髖部中心到腳踝中心的高度（蹲下會變小）
    "torso_tilt",                     # 軀幹相對垂直線的側傾角度，往本人左側為正
]


def calculate_angle(a, vertex, c):
    """三點夾角（度），以 vertex 為頂點。沿用 W4 的算法，改成通用版本。"""
    v1 = a - vertex
    v2 = c - vertex
    length_product = np.linalg.norm(v1) * np.linalg.norm(v2)
    if length_product <= 1e-12:
        return None
    cosine = np.dot(v1, v2) / length_product
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))


def out_of_frame_tolerance_px(landmarks) -> float:
    """出畫面容許量（像素）= OUT_OF_FRAME_TOLERANCE × 肩寬。"""
    sw = float(np.linalg.norm(landmarks[L_SHOULDER, :2] - landmarks[R_SHOULDER, :2]))
    return config.OUT_OF_FRAME_TOLERANCE * sw


def _unavailable(landmarks, points: dict, threshold, frame_size) -> list[str]:
    """visibility 不足，或（給 frame_size 時）超出畫面邊緣超過容許量的關鍵點名稱。"""
    ankle_threshold = config.ANKLE_VISIBILITY_THRESHOLD
    tol = out_of_frame_tolerance_px(landmarks) if frame_size is not None else 0.0
    out = []
    for name, idx in points.items():
        th = ankle_threshold if "ankle" in name else threshold
        x, y, vis = landmarks[idx, 0], landmarks[idx, 1], landmarks[idx, 3]
        off = frame_size is not None and not (-tol <= x <= frame_size[0] + tol
                                              and -tol <= y <= frame_size[1] + tol)
        if vis < th or off:
            out.append(name)
    return out


def check_visibility(landmarks, threshold=None, frame_size=None):
    """回傳看不到（或出畫面太多）的「必要」關鍵點名稱；空清單代表該幀可用。"""
    threshold = config.VISIBILITY_THRESHOLD if threshold is None else threshold
    return _unavailable(landmarks, REQUIRED_POINTS, threshold, frame_size)


def compute_frame_features(landmarks, frame_size=None):
    """
    輸入：pose.PoseEstimator.detect() 的 (33, 4) 陣列（像素座標）
          frame_size：(寬, 高)；給的話，超出畫面邊緣超過容許量的關鍵點視為看不到
    輸出：(features, raw, missing)
      features: dict，鍵為 FEATURE_NAMES；必要關鍵點不足時為 None；
                選用關鍵點看不到時對應特徵為 NaN
      raw:      之後校正/判定會用到的原始量（髖部 / 肩膀像素高度、肩寬像素；
                髖部看不到時 hip_y_px 為 NaN）
      missing:  看不到的「必要」關鍵點清單
    """
    missing = check_visibility(landmarks, frame_size=frame_size)
    if missing:
        return None, None, missing
    opt_missing = set(_unavailable(landmarks, OPTIONAL_POINTS,
                                   config.VISIBILITY_THRESHOLD, frame_size))

    p = landmarks[:, :2]  # 只用 2D 像素座標
    shoulder_w = float(np.linalg.norm(p[L_SHOULDER] - p[R_SHOULDER]))
    if shoulder_w < config.MIN_SHOULDER_WIDTH_PX:
        return None, None, ["shoulder_width_too_small"]

    has_hips = not ({"L_hip", "R_hip"} & opt_missing)
    shoulder_c = (p[L_SHOULDER] + p[R_SHOULDER]) / 2
    # 髖部看不到時，以肩膀中心當原點（只影響相對位置的基準，手腕特徵是相對肩膀，不受影響）
    hip_c = (p[L_HIP] + p[R_HIP]) / 2 if has_hips else shoulder_c
    ankle_c = (p[L_ANKLE] + p[R_ANKLE]) / 2

    # 受試者「左邊」在影像中的 x 方向（+1 或 -1）
    left_dir = 1.0 if p[L_SHOULDER][0] >= p[R_SHOULDER][0] else -1.0

    def norm(pt):
        """像素座標 -> 正規化座標（原點髖部中心、單位肩寬、y 往上、x 往本人左邊）。"""
        return np.array([(pt[0] - hip_c[0]) * left_dir / shoulder_w,
                         (hip_c[1] - pt[1]) / shoulder_w])

    def angle(i, j, k):
        return calculate_angle(p[i], p[j], p[k])

    def opt_angle(i, j, k, needs):
        """選用關鍵點的夾角：needs 任一看不到 → NaN；退化（長度 0）也 → NaN。"""
        if any(n in opt_missing for n in needs):
            return NAN
        a = angle(i, j, k)
        return NAN if a is None else a

    f = {}
    # 肩角 = 上臂（肩→肘）與軀幹（肩→髖）的夾角；髖部看不到時軀幹方向用影像垂直往下；
    # 手肘看不到 → NaN
    def shoulder_angle(el, sh, hip, el_name):
        if el_name in opt_missing:
            return NAN
        if has_hips:
            a = angle(el, sh, hip)
        else:
            a = calculate_angle(p[el], p[sh], p[sh] + np.array([0.0, shoulder_w]))
        return NAN if a is None else a

    f["L_shoulder_angle"] = shoulder_angle(L_ELBOW, L_SHOULDER, L_HIP, "L_elbow")
    f["R_shoulder_angle"] = shoulder_angle(R_ELBOW, R_SHOULDER, R_HIP, "R_elbow")
    f["L_elbow_angle"] = opt_angle(L_SHOULDER, L_ELBOW, L_WRIST, ["L_elbow", "L_wrist"])
    f["R_elbow_angle"] = opt_angle(R_SHOULDER, R_ELBOW, R_WRIST, ["R_elbow", "R_wrist"])
    f["L_knee_angle"] = opt_angle(L_HIP, L_KNEE, L_ANKLE, ["L_hip", "L_knee", "L_ankle"])
    f["R_knee_angle"] = opt_angle(R_HIP, R_KNEE, R_ANKLE, ["R_hip", "R_knee", "R_ankle"])

    # 手腕相對同側肩膀；左手往外 = 正規化 x 的 +，右手往外 = 正規化 x 的 -
    l_rel = norm(p[L_WRIST]) - norm(p[L_SHOULDER])
    r_rel = norm(p[R_WRIST]) - norm(p[R_SHOULDER])
    if "L_wrist" in opt_missing:
        f["L_wrist_dx"] = f["L_wrist_dy"] = NAN
    else:
        f["L_wrist_dx"], f["L_wrist_dy"] = float(l_rel[0]), float(l_rel[1])
    if "R_wrist" in opt_missing:
        f["R_wrist_dx"] = f["R_wrist_dy"] = NAN
    else:
        f["R_wrist_dx"], f["R_wrist_dy"] = float(-r_rel[0]), float(r_rel[1])

    f["hip_ankle_height"] = (NAN if not has_hips or {"L_ankle", "R_ankle"} & opt_missing
                             else float((ankle_c[1] - hip_c[1]) / shoulder_w))

    if has_hips:
        torso = norm(shoulder_c)  # 髖部中心 -> 肩膀中心（髖部中心是原點）
        f["torso_tilt"] = float(math.degrees(math.atan2(torso[0], torso[1])))
    else:
        f["torso_tilt"] = NAN

    raw = {
        "hip_y_px": float(hip_c[1]) if has_hips else NAN,   # 跳躍/蹲下要跟「站立校正基準」比
        "shoulder_width_px": shoulder_w,
        "shoulder_y_px": float(shoulder_c[1]),               # 髖部看不到時改看肩膀下降
    }
    return f, raw, []
