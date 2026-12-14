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

# 可被 RuleClassifier(overrides=...) 覆寫的門檻；沒覆寫就讀 config（例：config.RULE_V1 重現舊版）
PARAM_NAMES = ("JUMP_RISE", "JUMP_RANGE", "JUMP_SHOULDER_RISE", "JUMP_SHOULDER_RANGE", "JUMP_ARM_MAX",
               "SQUAT_MODE", "SQUAT_DROP", "SQUAT_SHOULDER_DROP",
               "ARM_RAISED_MIN", "OTHER_ARM_RAISED_MIN", "ELBOW_STRAIGHT_MIN", "ARM_STABLE_STD",
               "ARM_ANGLE_BOUNDARIES", "ELBOW_CHECK_MAX_ANGLE")
SQUAT_MODES = ("hip", "shoulder", "both", "either")


def _p(p: dict | None, name: str):
    """門檻值：p 有就用 p，否則讀 config。"""
    if p and name in p:
        return p[name]
    return getattr(config, name)


def _jump(wf: dict, p: dict | None = None) -> tuple[bool, list[str]]:
    """跳躍判斷與說明。

    以肩膀上升（shoulder_rise）判斷：跳起時肩膀和髖部一起上升，但肩膀的訊號更乾淨
    （S1：跳躍視窗肩膀最高點中位數 0.2、起伏 0.16 肩寬；其他動作 p95 起伏 ≤ 0.08，
    只有無動作 0.22，最高點則都 ≤ 0.11）。髖部基準較易漂移（右 90° 時 hip_rise 中位數就有 0.15），
    且 S1 小跳只有 0.25 肩寬左右，原本的髖部起伏門檻 0.35 幾乎永遠達不到。
    沒有肩膀基準（舊資料）時退回髖部規則。
    """
    arm_max_t = _p(p, "JUMP_ARM_MAX")
    if arm_max_t is not None:
        arm = [wf.get(f"{s}_shoulder_angle_max", float("nan")) for s in ("L", "R")]
        arm = [a for a in arm if a is not None and not math.isnan(a)]
        if arm and max(arm) > arm_max_t:
            return False, [f"arm max {max(arm):.0f} > {arm_max_t}（手舉過頭，肩膀抬起不算跳） ✗"]
    sh_max = wf.get("shoulder_rise_max", float("nan"))
    if not math.isnan(sh_max):
        sh_range = sh_max - wf.get("shoulder_rise_min", sh_max)
        t1, t2 = _p(p, "JUMP_SHOULDER_RISE"), _p(p, "JUMP_SHOULDER_RANGE")
        j1 = sh_max > t1
        j2 = sh_range > t2
        return j1 and j2, [
            f"shoulder_rise_max={sh_max:.3f} > {t1} {'✓' if j1 else '✗'}",
            f"shoulder_rise_range={sh_range:.3f} > {t2} {'✓' if j2 else '✗'}",
        ]
    rise_max = wf.get("hip_rise_max", 0.0)
    rise_range = rise_max - wf.get("hip_rise_min", 0.0)
    t1, t2 = _p(p, "JUMP_RISE"), _p(p, "JUMP_RANGE")
    j1 = rise_max > t1
    j2 = rise_range > t2
    return j1 and j2, [
        f"(no shoulder) hip_rise_max={rise_max:.3f} > {t1} {'✓' if j1 else '✗'}",
        f"hip_rise_range={rise_range:.3f} > {t2} {'✓' if j2 else '✗'}",
    ]


def _squat(wf: dict, p: dict | None = None) -> tuple[bool, str]:
    """蹲下判斷與說明。SQUAT_MODE：

    hip       （v1）看髖部下降；髖部整窗看不到時改看肩膀
    shoulder  看肩膀下降；肩膀基準沒有時改看髖部
    both      髖部和肩膀都下降（其中一個量不到就只看另一個）
    either    髖部或肩膀任一下降
    """
    mode = _p(p, "SQUAT_MODE")
    hip_t, sh_t = _p(p, "SQUAT_DROP"), _p(p, "SQUAT_SHOULDER_DROP")
    hip = wf.get("hip_rise_mean", 0.0)
    sh = wf.get("shoulder_rise_mean", float("nan"))
    hip_ok = (not math.isnan(hip)) and hip < hip_t
    sh_ok = (not math.isnan(sh)) and sh < sh_t
    txt = (f"[{mode}] hip_rise_mean={hip:.3f}<{hip_t} {'✓' if hip_ok else '✗'} "
           f"shoulder_rise_mean={sh:.3f}<{sh_t} {'✓' if sh_ok else '✗'}")
    if mode == "hip":
        ok = hip_ok if not math.isnan(hip) else sh_ok
    elif mode == "shoulder":
        ok = sh_ok if not math.isnan(sh) else hip_ok
    elif mode == "both":
        if math.isnan(hip):
            ok = sh_ok
        elif math.isnan(sh):
            ok = hip_ok
        else:
            ok = hip_ok and sh_ok
    elif mode == "either":
        ok = hip_ok or sh_ok
    else:
        raise ValueError(f"未知的 SQUAT_MODE：{mode}（可用：{SQUAT_MODES}）")
    return ok, txt


def _elbow_ok(elb_mean: float, ang_mean: float = 0.0, p: dict | None = None) -> bool:
    """肘角夠直；NaN（手腕看不到）或肩角已達 180° 等級時視為通過。"""
    return (math.isnan(elb_mean) or ang_mean >= _p(p, "ELBOW_CHECK_MAX_ANGLE")
            or elb_mean >= _p(p, "ELBOW_STRAIGHT_MIN"))


def _angle_grade(angle: float, p: dict | None = None) -> int:
    """把肩角映射到 45/90/135/180 四級（取最接近的分界）。"""
    boundaries = _p(p, "ARM_ANGLE_BOUNDARIES")  # (67.5, 112.5, 145.0)
    if angle < boundaries[0]:
        return 45
    elif angle < boundaries[1]:
        return 90
    elif angle < boundaries[2]:
        return 135
    else:
        return 180


class RuleClassifier(Classifier):
    """overrides：覆寫部分門檻（鍵為 PARAM_NAMES），例如 RuleClassifier(config.RULE_V1)。"""

    def __init__(self, overrides: dict | None = None):
        unknown = set(overrides or {}) - set(PARAM_NAMES)
        if unknown:
            raise ValueError(f"未知的規則法門檻：{sorted(unknown)}")
        self.p = {n: _p(overrides, n) for n in PARAM_NAMES}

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
        lines.extend(_jump(wf, self.p)[1])

        # --- squat ---
        lines.append(_squat(wf, self.p)[1])

        # --- arms ---
        for side, prefix in [("L", "L"), ("R", "R")]:
            ang_mean = wf.get(f"{prefix}_shoulder_angle_mean", 0.0)
            elb_mean = wf.get(f"{prefix}_elbow_angle_mean", 0.0)
            ang_std = wf.get(f"{prefix}_shoulder_angle_std", 999.0)
            c1 = ang_mean >= self.p["ARM_RAISED_MIN"]
            c2 = _elbow_ok(elb_mean, ang_mean, self.p)
            c3 = ang_std <= self.p["ARM_STABLE_STD"]
            if math.isnan(elb_mean):
                elb_txt = "elb=n/a(wrist hidden) ✓"
            elif ang_mean >= self.p["ELBOW_CHECK_MAX_ANGLE"]:
                elb_txt = f"elb={elb_mean:.1f}(skip, sh>={self.p['ELBOW_CHECK_MAX_ANGLE']}) ✓"
            else:
                elb_txt = f"elb={elb_mean:.1f}>={self.p['ELBOW_STRAIGHT_MIN']} {'✓' if c2 else '✗'}"
            lines.append(
                f"{prefix}_sh_ang_mean={ang_mean:.1f}>={self.p['ARM_RAISED_MIN']} {'✓' if c1 else '✗'} "
                f"{elb_txt} "
                f"std={ang_std:.1f}<={self.p['ARM_STABLE_STD']} {'✓' if c3 else '✗'}"
            )

        label = self._classify(window_features)
        lines.append(f"=> {label}")
        return lines

    # ------------------------------------------------------------------ #
    def _classify(self, wf: dict) -> str:
        """內部分類邏輯，回傳 label 字串。"""

        # 1. 跳躍
        if _jump(wf, self.p)[0]:
            return "jump"

        # 2. 蹲下
        if _squat(wf, self.p)[0]:
            return "squat"

        # 3. 手臂
        def arm_raised(prefix: str, threshold: float | None = None) -> bool:
            threshold = self.p["ARM_RAISED_MIN"] if threshold is None else threshold
            ang_mean = wf.get(f"{prefix}_shoulder_angle_mean", 0.0)
            elb_mean = wf.get(f"{prefix}_elbow_angle_mean", 0.0)
            ang_std = wf.get(f"{prefix}_shoulder_angle_std", 999.0)
            return (ang_mean >= threshold
                    and _elbow_ok(elb_mean, ang_mean, self.p)
                    and ang_std <= self.p["ARM_STABLE_STD"])

        l_up = arm_raised("L")
        r_up = arm_raised("R")

        # 兩手同時舉起 → none
        # 「另一隻手」用更高門檻（OTHER_ARM_RAISED_MIN），防止身體傾斜時自然下垂的手被誤判
        if l_up and arm_raised("R", self.p["OTHER_ARM_RAISED_MIN"]):
            return "none"
        if r_up and arm_raised("L", self.p["OTHER_ARM_RAISED_MIN"]):
            return "none"

        if l_up:
            grade = _angle_grade(wf.get("L_shoulder_angle_mean", 0.0), self.p)
            return f"left_{grade}"

        if r_up:
            grade = _angle_grade(wf.get("R_shoulder_angle_mean", 0.0), self.p)
            return f"right_{grade}"

        # 4. 其他
        return "none"
