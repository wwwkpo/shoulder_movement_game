"""驗證規則分類器能正確分類 11 個類別，以及邊界情況。

執行：python tests/test_rule.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config
from classifiers.rule import RuleClassifier
from window import SlidingWindow, WINDOW_FEATURE_NAMES
from features import FEATURE_NAMES, compute_frame_features
from calibration import CalibrationResult
from tests.test_features import make_pose


# ------------------------------------------------------------------ #
# 輔助：用合成骨架序列建立視窗特徵

def build_window_features(
    l_arm=10.0, r_arm=10.0, hip_drop=0.0,
    n_frames=30, hip_rise_override=None
) -> dict | None:
    """
    建立 n_frames 幀的合成序列，回傳最後一個有效視窗特徵。
    hip_rise_override：直接指定每幀的 hip_rise 值（模擬跳躍/蹲下）。
    """
    # 建立校正基準
    lm_stand = make_pose()
    _, raw_stand, _ = compute_frame_features(lm_stand)
    calib = CalibrationResult(
        base_hip_y_px=raw_stand["hip_y_px"],
        base_shoulder_width_px=raw_stand["shoulder_width_px"],
        base_hip_ankle_height=0.0,
    )

    win = SlidingWindow()
    # 送足夠幀（WINDOW_MS + 額外 500ms）
    total_ms = config.WINDOW_MS + 500
    dt = total_ms // n_frames
    last_result = None
    for i in range(n_frames):
        ts = i * dt
        lm = make_pose(l_arm=l_arm, r_arm=r_arm, hip_drop=hip_drop)
        feat, raw, missing = compute_frame_features(lm)
        if feat is None:
            r = win.feed(ts, None)
        else:
            feat_with_rise = calib.add_hip_rise(feat, raw)
            # 允許外部覆蓋 hip_rise（模擬跳躍/蹲下）
            if hip_rise_override is not None:
                feat_with_rise = {**feat_with_rise, "hip_rise": hip_rise_override(i, n_frames)}
            r = win.feed(ts, feat_with_rise)
        if r is not None:
            last_result = r
    return last_result


def classify(wf: dict) -> str:
    clf = RuleClassifier()
    label, prob = clf.predict(wf)
    assert prob == 1.0, f"規則法機率應固定 1.0，得到 {prob}"
    return label


# ------------------------------------------------------------------ #
# 測試 1：無動作 → none

def test_none():
    wf = build_window_features(l_arm=10, r_arm=10)
    assert wf is not None
    assert classify(wf) == "none", f"無動作應為 none，得 {classify(wf)}"
    print("ok  無動作 → none")


# ------------------------------------------------------------------ #
# 測試 2：左手四個角度

def test_left_arm_angles():
    for target_deg in (45, 90, 135, 180):
        wf = build_window_features(l_arm=target_deg, r_arm=10)
        assert wf is not None
        label = classify(wf)
        expected = f"left_{target_deg}"
        assert label == expected, f"左手 {target_deg}° 應為 {expected}，得 {label}"
    print("ok  左手 45/90/135/180 分類正確")


# ------------------------------------------------------------------ #
# 測試 3：右手四個角度

def test_right_arm_angles():
    for target_deg in (45, 90, 135, 180):
        wf = build_window_features(l_arm=10, r_arm=target_deg)
        assert wf is not None
        label = classify(wf)
        expected = f"right_{target_deg}"
        assert label == expected, f"右手 {target_deg}° 應為 {expected}，得 {label}"
    print("ok  右手 45/90/135/180 分類正確")


# ------------------------------------------------------------------ #
# 測試 4：兩手同時舉起 → none

def test_both_arms_raised():
    wf = build_window_features(l_arm=90, r_arm=90)
    assert wf is not None
    assert classify(wf) == "none", f"兩手同舉應為 none，得 {classify(wf)}"
    print("ok  兩手同舉 → none")


# ------------------------------------------------------------------ #
# 測試 5：手臂移動中（std 大）→ none

def test_arm_moving_std_too_high():
    """模擬手臂在 30°~150° 之間快速擺動，std 應超過 ARM_STABLE_STD。"""
    calib = CalibrationResult(
        base_hip_y_px=500.0,
        base_shoulder_width_px=100.0,
        base_hip_ankle_height=0.0,
    )
    win = SlidingWindow()
    total_ms = config.WINDOW_MS + 500
    n = 40
    dt = total_ms // n
    last_result = None
    for i in range(n):
        ts = i * dt
        # 肩角在 30~150 之間振盪
        ang = 30.0 + 120.0 * (i % 2)
        lm = make_pose(l_arm=ang, r_arm=10)
        feat, raw, _ = compute_frame_features(lm)
        if feat is not None:
            feat_with_rise = calib.add_hip_rise(feat, raw)
            r = win.feed(ts, feat_with_rise)
        else:
            r = win.feed(ts, None)
        if r is not None:
            last_result = r
    assert last_result is not None
    # std 超過閾值時不應判定為手臂
    assert classify(last_result) == "none", (
        f"手臂擺動中（std 大）應為 none，得 {classify(last_result)}, "
        f"L_shoulder_angle_std={last_result.get('L_shoulder_angle_std', '?'):.2f}"
    )
    print(f"ok  手臂擺動中 → none（L_shoulder_angle_std="
          f"{last_result.get('L_shoulder_angle_std', 0):.2f} > {config.ARM_STABLE_STD}）")


# ------------------------------------------------------------------ #
# 測試 6：跳躍

def test_jump():
    """覆蓋 hip_rise 模擬跳躍上下起伏。"""
    def hip_rise_jump(i, n):
        # 前半段上升（hip_rise > JUMP_RISE），後半段回到 0
        # max = 0.4, min = 0
        half = n // 2
        return 0.4 if i < half else 0.0

    wf = build_window_features(hip_rise_override=hip_rise_jump)
    assert wf is not None
    # hip_rise_max=0.4 > 0.25, range=0.4 > 0.35 → jump
    assert classify(wf) == "jump", (
        f"跳躍應為 jump，得 {classify(wf)}，"
        f"hip_rise_max={wf.get('hip_rise_max', '?')}, "
        f"hip_rise_min={wf.get('hip_rise_min', '?')}"
    )
    print("ok  跳躍 → jump")


# ------------------------------------------------------------------ #
# 測試 7：蹲下

def test_squat():
    """覆蓋 hip_rise 模擬蹲下（hip_rise_mean < SQUAT_DROP=-0.5）。"""
    def hip_rise_squat(i, n):
        return -0.7  # 持續低於 SQUAT_DROP

    wf = build_window_features(hip_rise_override=hip_rise_squat)
    assert wf is not None
    assert classify(wf) == "squat", (
        f"蹲下應為 squat，得 {classify(wf)}，"
        f"hip_rise_mean={wf.get('hip_rise_mean', '?')}"
    )
    print("ok  蹲下 → squat")


# ------------------------------------------------------------------ #
# 測試 8：跳躍優先於手臂

def test_jump_priority_over_arm():
    """同時有跳躍信號和手臂舉起，jump 應優先。"""
    def hip_rise_jump(i, n):
        half = n // 2
        return 0.4 if i < half else 0.0

    # 左手 90°，同時 hip_rise 有跳躍模式
    wf = build_window_features(l_arm=90, hip_rise_override=hip_rise_jump)
    assert wf is not None
    label = classify(wf)
    assert label == "jump", f"跳躍優先於手臂，應為 jump，得 {label}"
    print("ok  跳躍優先於手臂舉起")


# ------------------------------------------------------------------ #
# 測試 9：explain() 回傳格式與最後一行為 => label

def test_explain_format():
    clf = RuleClassifier()
    wf = build_window_features(l_arm=90, r_arm=10)
    assert wf is not None
    lines = clf.explain(wf)
    assert isinstance(lines, list) and len(lines) > 0, "explain() 應回傳非空清單"
    assert lines[-1].startswith("=> "), f"最後一行應以 '=> ' 開頭，得 {lines[-1]!r}"
    # 確認有 ✓ 或 ✗
    all_text = " ".join(lines)
    assert "✓" in all_text or "✗" in all_text, "explain() 應包含 ✓ 或 ✗"
    print(f"ok  explain() 格式正確，共 {len(lines)} 行，結果：{lines[-1]}")


# ------------------------------------------------------------------ #

# ------------------------------------------------------------------ #
# 測試 10：身體傾斜時左手 180° 不誤觸發「兩手同舉」

def test_body_tilt_left_180():
    """左手 180° + 右肩角 27°（身體傾斜）→ left_180，不觸發「兩手同舉」。
    27° < OTHER_ARM_RAISED_MIN=40°，右手不算舉起，結果應為 left_180。
    """
    wf = {
        "hip_rise_max": 0.0, "hip_rise_min": 0.0, "hip_rise_mean": 0.0,
        "L_shoulder_angle_mean": 170.0, "L_shoulder_angle_std": 3.0,
        "L_elbow_angle_mean": 170.0,
        "R_shoulder_angle_mean": 27.0, "R_shoulder_angle_std": 2.0,
        "R_elbow_angle_mean": 170.0,
    }
    label = classify(wf)
    assert label == "left_180", (
        f"左手 180°＋右肩傾斜 27° 應為 left_180，得 {label}\n"
        f"  OTHER_ARM_RAISED_MIN={config.OTHER_ARM_RAISED_MIN}，R=27 < 40 → 不算舉起"
    )
    print("ok  身體傾斜（右肩 27°）時左手 180° → left_180")


# ------------------------------------------------------------------ #
# 測試 11：左手 180° + 右手真正舉起 → none

def test_both_arms_truly_raised_none():
    """左手 180° + 右手 50°（真正舉起）→ none。
    50° >= OTHER_ARM_RAISED_MIN=40°，兩手同舉，結果應為 none。
    """
    wf = {
        "hip_rise_max": 0.0, "hip_rise_min": 0.0, "hip_rise_mean": 0.0,
        "L_shoulder_angle_mean": 170.0, "L_shoulder_angle_std": 3.0,
        "L_elbow_angle_mean": 170.0,
        "R_shoulder_angle_mean": 50.0, "R_shoulder_angle_std": 2.0,
        "R_elbow_angle_mean": 170.0,
    }
    label = classify(wf)
    assert label == "none", (
        f"左手 180°＋右手 50°（真正舉起）應為 none，得 {label}\n"
        f"  OTHER_ARM_RAISED_MIN={config.OTHER_ARM_RAISED_MIN}，R=50 >= 40 → 兩手同舉"
    )
    print("ok  左手 180°＋右手真正舉起（50°）→ none")


def test_wrist_hidden_skips_elbow_check():
    """手腕出畫面（肘角 NaN）：只看肩角，仍判 left_180；explain 顯示 n/a。"""
    wf = build_window_features(l_arm=180.0)
    wf = {**wf, "L_elbow_angle_mean": float("nan")}
    assert classify(wf) == "left_180"
    assert "wrist hidden" in "\n".join(RuleClassifier().explain(wf))
    # 肘角有值且彎曲時仍要拒絕（180° 等級不檢查手肘，改用 135° 驗證）
    wf135 = build_window_features(l_arm=135.0)
    assert classify({**wf135, "L_elbow_angle_mean": float("nan")}) == "left_135"
    assert classify({**wf135, "L_elbow_angle_mean": 90.0}) != "left_135"
    print("ok  手腕看不到 → 跳過手肘打直檢查")


def test_squat_shoulder_fallback():
    """髖部整窗看不到（hip_rise NaN）時用肩膀下降判斷蹲下；髖部看得到時仍以髖部為準。"""
    base = build_window_features()
    nan = float("nan")
    wf = {**base, "hip_rise_mean": nan, "hip_rise_max": nan, "hip_rise_min": nan,
          "shoulder_rise_mean": -0.8}
    assert classify(wf) == "squat"
    assert any("shoulder_rise" in line for line in RuleClassifier().explain(wf))
    assert classify({**wf, "shoulder_rise_mean": -0.1}) == "none"     # 只是站太近
    assert classify({**wf, "shoulder_rise_mean": nan}) == "none"
    # v1（只看髖部）：髖部看得到且沒降 → 肩膀下降不算蹲下
    v1 = RuleClassifier(config.RULE_V1)
    assert v1.predict({**base, "hip_rise_mean": 0.0, "shoulder_rise_mean": -0.8})[0] == "none"
    # 手肘也看不到（肩角 NaN）時一樣判蹲下，不會因為手臂特徵 NaN 出錯
    wf_noarm = {**wf, **{f"{s}_shoulder_angle_{st}": nan for s in "LR"
                         for st in ("mean", "std", "max", "min", "delta")}}
    assert classify(wf_noarm) == "squat"
    assert classify({**wf_noarm, "shoulder_rise_mean": 0.0}) == "none"
    RuleClassifier().explain(wf_noarm)
    print("ok  髖部看不到 → 用 shoulder_rise 判斷蹲下（手肘也看不到時亦然）")

def test_rule_v2_squat_and_elbow():
    """v2：蹲下看肩膀（髖部漂移不誤觸、蹲得淺也抓得到）；手肘門檻 140 → 110。v1 快照不受影響。"""
    base = build_window_features()
    v1 = RuleClassifier(config.RULE_V1)
    v2 = RuleClassifier()
    assert config.SQUAT_MODE == "shoulder" and config.ELBOW_STRAIGHT_MIN == 110
    # S2 型：蹲得淺，髖部只降 −0.24、肩膀降 −0.55 → v1 漏判、v2 判 squat
    shallow = {**base, "hip_rise_mean": -0.24, "shoulder_rise_mean": -0.55}
    assert v1.predict(shallow)[0] == "none" and v2.predict(shallow)[0] == "squat"
    # S3 型：髖部基準漂移（−0.45）但肩膀沒降 → v1 誤觸 squat、v2 不會
    drift = {**base, "hip_rise_mean": -0.45, "shoulder_rise_mean": -0.05}
    assert v1.predict(drift)[0] == "squat" and v2.predict(drift)[0] == "none"
    # 肩膀基準量不到時 v2 退回看髖部
    assert v2.predict({**base, "hip_rise_mean": -0.7, "shoulder_rise_mean": float("nan")})[0] == "squat"
    # 手肘略彎 120°（135° 等級）：v1 不算打直、v2 算
    wf135 = {**build_window_features(l_arm=135.0), "L_elbow_angle_mean": 120.0}
    assert v1.predict(wf135)[0] != "left_135" and v2.predict(wf135)[0] == "left_135"
    # 其他蹲下模式
    both = RuleClassifier({"SQUAT_MODE": "both"})
    either = RuleClassifier({"SQUAT_MODE": "either"})
    assert both.predict(drift)[0] == "none" and either.predict(drift)[0] == "squat"
    try:
        RuleClassifier({"NOPE": 1})
        raise AssertionError("未知門檻應報錯")
    except ValueError:
        pass
    print("ok  rule v2：蹲下看肩膀、手肘 110°；RULE_V1 重現舊版")


def test_no_jump_when_arm_overhead():
    """v2.1：手舉過頭（肩角最大 > JUMP_ARM_MAX）時肩膀抬起不算跳躍；v1 不檢查。"""
    base = build_window_features()
    jumpy = {**base, "shoulder_rise_max": 0.2, "shoulder_rise_min": 0.0}
    assert classify(jumpy) == "jump"
    over = {**jumpy, "L_shoulder_angle_max": 170.0}
    assert classify(over) != "jump"
    assert RuleClassifier(config.RULE_V1).predict(over)[0] == "jump"
    assert any("arm max" in s for s in RuleClassifier().explain(over))
    print("ok  手舉過頭時肩膀抬起不判跳躍（v1 照舊）")


def test_elbow_check_skipped_at_180():
    """肩角達 180° 等級時不檢查手肘（手腕被放錯位置）；135° 以下仍檢查。"""
    wf = build_window_features(l_arm=180.0)
    assert classify({**wf, "L_elbow_angle_mean": 90.0}) == "left_180"
    assert any("skip" in s for s in RuleClassifier().explain({**wf, "L_elbow_angle_mean": 90.0}))
    wf135 = build_window_features(l_arm=135.0)
    assert classify(wf135) == "left_135"
    assert classify({**wf135, "L_elbow_angle_mean": 90.0}) == "none"
    print("ok  180° 等級跳過手肘檢查；135° 仍檢查")

def test_jump_shoulder():
    """有肩膀基準時以 shoulder_rise 判斷跳躍（S1 小跳：肩膀起伏約 0.2 肩寬）。"""
    base = build_window_features()
    wf = {**base, "shoulder_rise_max": 0.25, "shoulder_rise_min": 0.02,
          "hip_rise_max": 0.2, "hip_rise_min": 0.0}          # 髖部規則不會觸發
    assert classify(wf) == "jump"
    assert any("shoulder_rise_max" in s for s in RuleClassifier().explain(wf))
    # 站著晃動 / 聳肩：起伏不夠 → 不算
    assert classify({**wf, "shoulder_rise_min": 0.2}) == "none"
    # 肩膀沒上升到門檻（例如從蹲姿站起來：min 很低但 max 不高）→ 不算
    assert classify({**wf, "shoulder_rise_max": 0.05, "shoulder_rise_min": -1.5}) == "none"
    print("ok  肩膀上升 + 起落 → jump")


# ------------------------------------------------------------------ #

if __name__ == "__main__":
    test_none()
    test_left_arm_angles()
    test_right_arm_angles()
    test_both_arms_raised()
    test_arm_moving_std_too_high()
    test_jump()
    test_squat()
    test_jump_priority_over_arm()
    test_explain_format()
    test_body_tilt_left_180()
    test_both_arms_truly_raised_none()
    test_wrist_hidden_skips_elbow_check()
    test_squat_shoulder_fallback()
    test_elbow_check_skipped_at_180()
    test_jump_shoulder()
    test_rule_v2_squat_and_elbow()
    test_no_jump_when_arm_overhead()
    print("全部通過")
