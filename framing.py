"""取景檢查：確認受試者站的位置讓所有動作都拍得到。

S1 第一次錄製時人站太近，畫面只拍到脖子到小腿：
- 舉 135° / 180° 時手腕超出畫面上緣 → MediaPipe 用猜的，手肘角度、肩角全錯
- 站立時腳踝已在畫面外；蹲下時膝蓋掉出下緣，追蹤器之後數秒都抓不回來

check_framing()：站立姿勢下預估各動作需要的空間（錄製前用）
  1. 腳踝在畫面內（膝蓋在腳踝上方，蹲下時也不會出畫面）
  2. 肩膀上方留有「手臂長 × FRAMING_HEADROOM_RATIO」→ 180° 側舉不出上緣
  3. 肩膀左右各留一個手臂長 → 90° 側舉不出左右邊
out_of_frame()：逐幀列出超出畫面的關鍵點（錄製中提醒按 x 重錄）

landmarks 為 pose.py 的像素座標 (33, 4)，未翻轉；鏡像不影響結果。
"""
from dataclasses import dataclass, field

import numpy as np

import config
from pose import (
    L_ANKLE, L_ELBOW, L_HIP, L_KNEE, L_SHOULDER, L_WRIST,
    R_ANKLE, R_ELBOW, R_HIP, R_KNEE, R_SHOULDER, R_WRIST,
)

KEYPOINTS = {
    "L_shoulder": L_SHOULDER, "R_shoulder": R_SHOULDER,
    "L_elbow": L_ELBOW, "R_elbow": R_ELBOW,
    "L_wrist": L_WRIST, "R_wrist": R_WRIST,
    "L_hip": L_HIP, "R_hip": R_HIP,
    "L_knee": L_KNEE, "R_knee": R_KNEE,
    "L_ankle": L_ANKLE, "R_ankle": R_ANKLE,
}


@dataclass
class FramingResult:
    ok: bool
    problems: list[str] = field(default_factory=list)   # 中文提示，給畫面顯示
    hand_top_y: float = 0.0     # 預估 180° 側舉時手的最高點（像素 y）
    ankle_y: float = 0.0        # 兩腳踝中較低者（像素 y）
    arm_len: float = 0.0        # 手臂長（肩→肘→腕，像素）


def arm_length(lm: np.ndarray) -> float:
    """左右手臂長（肩→肘 + 肘→腕）的平均，像素。"""
    lens = []
    for sh, el, wr in [(L_SHOULDER, L_ELBOW, L_WRIST), (R_SHOULDER, R_ELBOW, R_WRIST)]:
        lens.append(np.linalg.norm(lm[el, :2] - lm[sh, :2]) + np.linalg.norm(lm[wr, :2] - lm[el, :2]))
    return float(np.mean(lens))


def check_framing(lm: np.ndarray, width: int, height: int) -> FramingResult:
    """站立姿勢下檢查取景；回傳是否合格與要怎麼調整。"""
    mx, my = config.FRAMING_MARGIN * width, config.FRAMING_MARGIN * height
    arm = arm_length(lm)
    sh_y = min(lm[L_SHOULDER, 1], lm[R_SHOULDER, 1])
    hand_top = sh_y - arm * config.FRAMING_HEADROOM_RATIO
    ankle_y = max(lm[L_ANKLE, 1], lm[R_ANKLE, 1])
    sh_xs = (lm[L_SHOULDER, 0], lm[R_SHOULDER, 0])
    left_reach, right_reach = min(sh_xs) - arm, max(sh_xs) + arm

    problems = []
    if ankle_y > height - my:
        problems.append("腳踝沒入鏡：請往後退，或把鏡頭往下調")
    if hand_top < my:
        problems.append("上方空間不足（手舉高會出畫面）：請往後退")
    if left_reach < mx or right_reach > width - mx:
        problems.append("左右空間不足（手側舉會出畫面）：請站到畫面中央或往後退")
    return FramingResult(ok=not problems, problems=problems,
                         hand_top_y=float(hand_top), ankle_y=float(ankle_y), arm_len=arm)


def out_of_frame(lm: np.ndarray, width: int, height: int) -> list[str]:
    """回傳超出畫面範圍的關鍵點名稱（12 個主要關節）。"""
    out = []
    for name, idx in KEYPOINTS.items():
        x, y = lm[idx, 0], lm[idx, 1]
        if x < 0 or x > width or y < 0 or y > height:
            out.append(name)
    return out


def draw_framing_guide(display, result: FramingResult, mirrored: bool) -> None:
    """在（已翻轉的）畫面上畫取景參考：預估舉手最高點、腳踝位置、邊界框。"""
    import cv2
    import ui
    h, w = display.shape[:2]
    mx, my = int(config.FRAMING_MARGIN * w), int(config.FRAMING_MARGIN * h)
    color = ui.GREEN if result.ok else ui.RED
    cv2.rectangle(display, (mx, my), (w - mx, h - my), color, 2)
    top = int(result.hand_top_y)
    if 0 <= top < h:
        cv2.line(display, (0, top), (w, top), ui.CYAN, 2)
    ui.put_text(display, "hand top (180 deg)", (10, max(18, top - 6)), ui.CYAN, 0.5, 1)
    ank = int(result.ankle_y)
    if 0 <= ank < h:
        cv2.line(display, (0, ank), (w, ank), ui.CYAN, 2)
    ui.put_text(display, "ankle", (10, min(h - 6, ank - 6)), ui.CYAN, 0.5, 1)
