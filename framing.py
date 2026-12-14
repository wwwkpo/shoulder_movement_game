"""取景檢查：確認受試者站的位置讓所有動作都拍得到。

要求肩、手肘、髖在所有動作中都入鏡（WATCH_POINTS）。逐幀判定只把肩膀當必要點
（features.REQUIRED_POINTS），手肘 / 髖出畫面時改用後備特徵（手臂特徵 NaN、蹲下看肩膀），
但那是補救；正常錄製 / 遊戲時仍應讓這些點入鏡，資料才完整。
手腕、膝蓋、腳踝是選用的，出畫面只會讓相關特徵變 NaN，不影響判定。
所以不用拍到全身，人站約 2 公尺、畫面拍到「頭頂上方到大腿」即可。

check_framing()：站立姿勢下預估各動作需要的空間（錄製 / 遊戲前用）
  與逐幀判定一致，預估位置超出邊緣在容許量（OUT_OF_FRAME_TOLERANCE × 肩寬）以內都算合格
  1. 上方：肩膀上方留「上臂長 × FRAMING_HEADROOM_RATIO」→ 180° 側舉時手肘不出上緣
  2. 下方：髖部下方留「肩寬 × FRAMING_SQUAT_DROP_SW」→ 蹲下時髖部不出下緣
  3. 左右：肩膀左右各留一個上臂長 → 90° 側舉時手肘不出左右邊
out_of_frame()：逐幀列出超出畫面的關鍵點；錄製中只在肩 / 手肘超出容許量
                （= 手臂特徵不可信，見 features.OUT_OF_FRAME_TOLERANCE）時提醒按 x 重錄

landmarks 為 pose.py 的像素座標 (33, 4)，未翻轉；鏡像不影響結果。
"""
from dataclasses import dataclass, field

import numpy as np

import config
from features import OPTIONAL_POINTS, out_of_frame_tolerance_px
from pose import L_ELBOW, L_HIP, L_SHOULDER, R_ELBOW, R_HIP, R_SHOULDER

# 錄製中出畫面要提醒的點：肩、手肘（手臂動作靠這 4 點；蹲下時髖部出畫面有後備判斷）
WATCH_POINTS = {
    "L_shoulder": L_SHOULDER, "R_shoulder": R_SHOULDER,
    "L_elbow": L_ELBOW, "R_elbow": R_ELBOW,
}


@dataclass
class FramingResult:
    ok: bool
    problems: list[str] = field(default_factory=list)   # 中文提示，給畫面顯示
    elbow_top_y: float = 0.0    # 預估 180° 側舉時手肘的最高點（像素 y）
    squat_hip_y: float = 0.0    # 預估蹲下時髖部的最低點（像素 y）
    upper_arm: float = 0.0      # 上臂長（肩→肘，像素）


def upper_arm_length(lm: np.ndarray) -> float:
    """左右上臂長（肩→肘）的平均，像素。"""
    return float(np.mean([np.linalg.norm(lm[el, :2] - lm[sh, :2])
                          for sh, el in [(L_SHOULDER, L_ELBOW), (R_SHOULDER, R_ELBOW)]]))


def check_framing(lm: np.ndarray, width: int, height: int) -> FramingResult:
    """站立姿勢下檢查取景；回傳是否合格與要怎麼調整。"""
    mx, my = config.FRAMING_MARGIN * width, config.FRAMING_MARGIN * height
    arm = upper_arm_length(lm)
    shoulder_w = float(np.linalg.norm(lm[L_SHOULDER, :2] - lm[R_SHOULDER, :2]))
    sh_y = min(lm[L_SHOULDER, 1], lm[R_SHOULDER, 1])
    elbow_top = sh_y - arm * config.FRAMING_HEADROOM_RATIO
    hip_y = max(lm[L_HIP, 1], lm[R_HIP, 1])
    squat_hip = hip_y + shoulder_w * config.FRAMING_SQUAT_DROP_SW
    sh_xs = (lm[L_SHOULDER, 0], lm[R_SHOULDER, 0])
    left_reach, right_reach = min(sh_xs) - arm, max(sh_xs) + arm
    tol = out_of_frame_tolerance_px(lm)

    problems = []
    if elbow_top < my - tol:
        problems.append("上方空間不足（手舉高時手肘會出畫面）：請往後退")
    if squat_hip > height - my + tol:
        problems.append("下方空間不足（蹲下時髖部會出畫面）：請往後退，或把鏡頭往下調")
    if left_reach < mx - tol or right_reach > width - mx + tol:
        problems.append("左右空間不足（手側舉會出畫面）：請站到畫面中央或往後退")
    return FramingResult(ok=not problems, problems=problems, elbow_top_y=float(elbow_top),
                         squat_hip_y=float(squat_hip), upper_arm=arm)


def out_of_frame(lm: np.ndarray, width: int, height: int,
                 include_optional: bool = False, tolerant: bool = False) -> list[str]:
    """回傳超出畫面範圍的關鍵點名稱；預設只看 WATCH_POINTS（肩、手肘）。

    tolerant=True：超出邊緣在容許量（OUT_OF_FRAME_TOLERANCE × 肩寬）以內不算。
    """
    points = {**WATCH_POINTS, **(OPTIONAL_POINTS if include_optional else {})}
    tol = out_of_frame_tolerance_px(lm) if tolerant else 0.0
    out = []
    for name, idx in points.items():
        x, y = lm[idx, 0], lm[idx, 1]
        if x < -tol or x > width + tol or y < -tol or y > height + tol:
            out.append(name)
    return out


def draw_framing_guide(display, result: FramingResult, mirrored: bool) -> None:
    """在（已翻轉的）畫面上畫取景參考：預估舉手時手肘最高點、蹲下時髖部最低點、邊界框。"""
    import cv2
    import ui
    h, w = display.shape[:2]
    mx, my = int(config.FRAMING_MARGIN * w), int(config.FRAMING_MARGIN * h)
    color = ui.GREEN if result.ok else ui.RED
    cv2.rectangle(display, (mx, my), (w - mx, h - my), color, 2)
    top = int(result.elbow_top_y)
    if 0 <= top < h:
        cv2.line(display, (0, top), (w, top), ui.CYAN, 2)
    ui.put_text(display, "elbow top (180 deg)", (10, max(18, top - 6)), ui.CYAN, 0.5, 1)
    low = int(result.squat_hip_y)
    if 0 <= low < h:
        cv2.line(display, (0, low), (w, low), ui.CYAN, 2)
    ui.put_text(display, "hip (squat)", (10, min(h - 6, low - 6)), ui.CYAN, 0.5, 1)


class FramingGate:
    """取景檢查關卡：站好且連續合格 FRAMING_OK_MS 才放行（錄製工具與遊戲共用）。

    用法：每幀呼叫 feed(display, landmarks, ts, mirrored)，回傳 True 表示已通過。
    skip=True 時直接放行（--skip-framing-check，例如用影片測試）。
    """

    def __init__(self, skip: bool = False):
        self.done = skip
        self._ok_since = None

    def feed(self, display, landmarks, ts: int, mirrored: bool) -> bool:
        if self.done:
            return True
        import ui
        h, w = display.shape[:2]
        if landmarks is None:
            self._ok_since = None
            msgs = ["偵測不到人：請站到鏡頭前（上半身到髖部入鏡）"]
        else:
            res = check_framing(landmarks, w, h)
            draw_framing_guide(display, res, mirrored)
            msgs = res.problems or ["取景 OK，請保持不動…"]
            if res.ok:
                self._ok_since = ts if self._ok_since is None else self._ok_since
                if ts - self._ok_since >= config.FRAMING_OK_MS:
                    self.done = True
                    print("取景 OK，開始校正。")
            else:
                self._ok_since = None
        ui.put_text_pil(display, "取景檢查：請自然站立", (w // 2, 50), ui.CYAN, 40, center=True)
        for i, m in enumerate(msgs):
            color = ui.GREEN if m.startswith("取景 OK") else ui.RED
            ui.put_text_pil(display, m, (w // 2, h - ui.BOTTOM_MSG_OFFSET - 50 * (len(msgs) - 1 - i)),
                            color, 32, center=True)
        return self.done
