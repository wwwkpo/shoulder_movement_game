"""規則法分類器。

判斷優先順序：jump → squat → 手臂 → none
所有門檻都在 config.py，程式內不寫魔術數字。

predict() 介面符合 classifiers/base.py，機率固定回傳 1.0。

手腕是選用關鍵點：視窗內手腕都看不到時肘角為 NaN，此時不檢查「手肘打直」，
只用肩角判斷（肩角只靠肩→肘，手腕出畫面不影響）。
肩角已達 180° 等級（>= ELBOW_CHECK_MAX_ANGLE）時也不檢查：手舉到頭頂時手腕常貼近
或超出畫面上緣，MediaPipe 會把手腕放錯位置（S1 補錄：手臂打直但肘角只量到 58–155°）。
explain() 回傳各條件的實際值與是否通過，方便實測時顯示在畫面上調門檻。
"""
import math

import config
from classifiers.base import Classifier


def _jump(wf: dict) -> tuple[bool, list[str]]:
    """跳躍判斷與說明。

    以肩膀上升（shoulder_rise）判斷：跳起時肩膀和髖部一起上升，但肩膀的訊號更乾淨
    （S1：跳躍視窗肩膀最高點中位數 0.2、起伏 0.16 肩寬；其他動作 p95 起伏 ≤ 0.08，
    只有無動作 0.22，最高點則都 ≤ 0.11）。髖部基準較易漂移（右 90° 時 hip_rise 中位數就有 0.15），
    且 S1 小跳只有 0.25 肩寬左右，原本的髖部起伏門檻 0.35 幾乎永遠達不到。
    沒有肩膀基準（舊資料）時退回髖部規則。
    """
    sh_max = wf.get("shoulder_rise_max", float("nan"))
    if not math.isnan(sh_max):
        sh_range = sh_max - wf.get("shoulder_rise_min", sh_max)
        j1 = sh_max > config.JUMP_SHOULDER_RISE
        j2 = sh_range > config.JUMP_SHOULDER_RANGE
        return j1 and j2, [
            f"shoulder_rise_max={sh_max:.3f} > {config.JUMP_SHOULDER_RISE} {'✓' if j1 else '✗'}",
            f"shoulder_rise_range={sh_range:.3f} > {config.JUMP_SHOULDER_RANGE} {'✓' if j2 else '✗'}",
        ]
    rise_max = wf.get("hip_rise_max", 0.0)
    rise_range = rise_max - wf.get("hip_rise_min", 0.0)
    j1 = rise_max > config.JUMP_RISE
    j2 = rise_range > config.JUMP_RANGE
    return j1 and j2, [
        f"(no shoulder) hip_rise_max={rise_max:.3f} > {config.JUMP_RISE} {'✓' if j1 else '✗'}",
        f"hip_rise_range={rise_range:.3f} > {config.JUMP_RANGE} {'✓' if j2 else '✗'}",
    ]


def _squat(wf: dict) -> tuple[bool, str]:
    """蹲下判斷與說明。髖部整窗都看不到（hip_rise_mean 為 NaN）時改看肩膀下降。"""
    hip = wf.get("hip_rise_mean", 0.0)
    if not math.isnan(hip):
        ok = hip < config.SQUAT_DROP
        return ok, f"hip_rise_mean={hip:.3f} < {config.SQUAT_DROP} {'✓' if ok else '✗'}"
    sh = wf.get("shoulder_rise_mean", float("nan"))
    ok = (not math.isnan(sh)) and sh < config.SQUAT_SHOULDER_DROP
    return ok, (f"hip n/a → shoulder_rise_mean={sh:.3f} < {config.SQUAT_SHOULDER_DROP} "
                f"{'✓' if ok else '✗'}")


def _elbow_ok(elb_mean: float, ang_mean: float = 0.0) -> bool:
    """肘角夠直；NaN（手腕看不到）或肩角已達 180° 等級時視為通過。"""
    return (math.isnan(elb_mean) or ang_mean >= config.ELBOW_CHECK_MAX_ANGLE
            or elb_mean >= config.ELBOW_STRAIGHT_MIN)


def _angle_grade(angle: float) -> int:
    """把肩角映射到 45/90/135/180 四級（取最接近的分界）。"""
    boundaries = config.ARM_ANGLE_BOUNDARIES  # (67.5, 112.5, 157.5)
    if angle < boundaries[0]:
        return 45
    elif angle < boundaries[1]:
        return 90
    elif angle < boundaries[2]:
        return 135
    else:
        return 180


class RuleClassifier(Classifier):

    def predict(self, window_features: dict) -> tuple[str, float]:
        """
        回傳 (label, 1.0)。
        label 為 11 個類別之一：
            left_45/90/135/180、right_45/90/135/180、squat、jump、none
        """
        label = self._classify(window_features)
        return label, 1.0

    # ------------------------------------------------------------------ #
    def explain(self, window_features: dict) -> list[str]:
        """
        回傳各條件的實際值與是否通過的說明字串清單，格式範例：
            ["hip_rise_max=0.12 < 0.25 ✗  (jump 未觸發)",
             "hip_rise_mean=-0.03 > -0.5 ✗  (squat 未觸發)",
             "L_shoulder_angle_mean=87.3 >= 25 ✓",
             "L_elbow_angle_mean=172.1 >= 140 ✓",
             "L_shoulder_angle_std=4.2 <= 12 ✓",
             "=> left_90"]
        """
        wf = window_features
        lines = []

        # --- jump ---
        lines.extend(_jump(wf)[1])

        # --- squat ---
        lines.append(_squat(wf)[1])

        # --- arms ---
        for side, prefix in [("L", "L"), ("R", "R")]:
            ang_mean = wf.get(f"{prefix}_shoulder_angle_mean", 0.0)
            elb_mean = wf.get(f"{prefix}_elbow_angle_mean", 0.0)
            ang_std = wf.get(f"{prefix}_shoulder_angle_std", 999.0)
            c1 = ang_mean >= config.ARM_RAISED_MIN
            c2 = _elbow_ok(elb_mean, ang_mean)
            c3 = ang_std <= config.ARM_STABLE_STD
            if math.isnan(elb_mean):
                elb_txt = "elb=n/a(wrist hidden) ✓"
            elif ang_mean >= config.ELBOW_CHECK_MAX_ANGLE:
                elb_txt = f"elb={elb_mean:.1f}(skip, sh>={config.ELBOW_CHECK_MAX_ANGLE}) ✓"
            else:
                elb_txt = f"elb={elb_mean:.1f}>={config.ELBOW_STRAIGHT_MIN} {'✓' if c2 else '✗'}"
            lines.append(
                f"{prefix}_sh_ang_mean={ang_mean:.1f}>={config.ARM_RAISED_MIN} {'✓' if c1 else '✗'} "
                f"{elb_txt} "
                f"std={ang_std:.1f}<={config.ARM_STABLE_STD} {'✓' if c3 else '✗'}"
            )

        label = self._classify(window_features)
        lines.append(f"=> {label}")
        return lines

    # ------------------------------------------------------------------ #
    def _classify(self, wf: dict) -> str:
        """內部分類邏輯，回傳 label 字串。"""

        # 1. 跳躍
        if _jump(wf)[0]:
            return "jump"

        # 2. 蹲下
        if _squat(wf)[0]:
            return "squat"

        # 3. 手臂
        def arm_raised(prefix: str, threshold: float = config.ARM_RAISED_MIN) -> bool:
            ang_mean = wf.get(f"{prefix}_shoulder_angle_mean", 0.0)
            elb_mean = wf.get(f"{prefix}_elbow_angle_mean", 0.0)
            ang_std = wf.get(f"{prefix}_shoulder_angle_std", 999.0)
            return (ang_mean >= threshold
                    and _elbow_ok(elb_mean, ang_mean)
                    and ang_std <= config.ARM_STABLE_STD)

        l_up = arm_raised("L")
        r_up = arm_raised("R")

        # 兩手同時舉起 → none
        # 「另一隻手」用更高門檻（OTHER_ARM_RAISED_MIN），防止身體傾斜時自然下垂的手被誤判
        if l_up and arm_raised("R", config.OTHER_ARM_RAISED_MIN):
            return "none"
        if r_up and arm_raised("L", config.OTHER_ARM_RAISED_MIN):
            return "none"

        if l_up:
            grade = _angle_grade(wf.get("L_shoulder_angle_mean", 0.0))
            return f"left_{grade}"

        if r_up:
            grade = _angle_grade(wf.get("R_shoulder_angle_mean", 0.0))
            return f"right_{grade}"

        # 4. 其他
        return "none"
