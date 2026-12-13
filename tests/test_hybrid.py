"""混合判斷（classifiers/hybrid.py）與規則法判錯歸因（train_eval.rule_failure_reason）。"""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import config  # noqa: E402
from classifiers import make_classifier  # noqa: E402
from classifiers.hybrid import HybridClassifier, combine, veto  # noqa: E402
from tools import train_eval  # noqa: E402
from window import WINDOW_FEATURE_NAMES  # noqa: E402

NAN = float("nan")


def wf(**kw) -> dict:
    """預設：雙手放下、身體不動的視窗特徵。"""
    d = {k: 0.0 for k in WINDOW_FEATURE_NAMES}
    for side in ("L", "R"):
        d[f"{side}_shoulder_angle_mean"] = 10.0
        d[f"{side}_elbow_angle_mean"] = 170.0
        d[f"{side}_shoulder_angle_std"] = 1.0
    d.update(kw)
    return d


class TestCombine(unittest.TestCase):

    def test_conf_falls_back_to_rule(self):
        w = wf()
        self.assertEqual(combine("conf", "left_90", "left_135", 0.9, w, conf=0.6), ("left_135", 0.9))
        self.assertEqual(combine("conf", "left_90", "left_135", 0.5, w, conf=0.6), ("left_90", 1.0))

    def test_veto_arm_not_raised(self):
        w = wf(L_shoulder_angle_mean=10.0)
        self.assertEqual(veto("left_45", 0.8, w)[0], "none")
        w = wf(L_shoulder_angle_mean=50.0)
        self.assertEqual(veto("left_45", 0.8, w)[0], "left_45")
        # 量不到肩角（手肘出畫面）→ 不採用手臂判斷
        self.assertEqual(veto("right_90", 0.8, wf(R_shoulder_angle_mean=NAN))[0], "none")
        # 非手臂類別不受影響
        self.assertEqual(veto("jump", 0.8, wf())[0], "jump")
        self.assertEqual(veto("none", 0.8, wf())[0], "none")

    def test_gate_body_rule_first(self):
        w = wf(L_shoulder_angle_mean=100.0)
        self.assertEqual(combine("gate", "squat", "left_90", 0.95, w), ("squat", 1.0))
        self.assertEqual(combine("gate", "jump", "none", 0.95, w), ("jump", 1.0))
        self.assertEqual(combine("gate", "left_90", "left_135", 0.7, w), ("left_135", 0.7))
        self.assertEqual(combine("gate", "none", "right_90", 0.7, w)[0], "none")   # veto

    def test_unknown_strategy(self):
        with self.assertRaises(ValueError):
            combine("nope", "none", "none", 1.0, wf())


class _Const:
    """假模型：永遠輸出固定機率。"""
    def __init__(self, p):
        self.p = np.asarray(p, dtype=float)

    def predict_proba(self, X):
        return np.tile(self.p, (len(X), 1))


class TestHybridClassifier(unittest.TestCase):

    def setUp(self):
        from classifiers.ml import save_bundle
        self.tmp = tempfile.TemporaryDirectory()
        bundle = {"method": "xgb", "model": _Const([0.1, 0.9]), "classes": ["none", "left_90"],
                  "feature_names": list(WINDOW_FEATURE_NAMES), "window_ms": 500, "stride_ms": 200}
        self.path = save_bundle(Path(self.tmp.name) / "m.joblib", bundle)

    def tearDown(self):
        self.tmp.cleanup()

    def test_factory_and_predict(self):
        clf = make_classifier("hybrid", self.path)
        self.assertIsInstance(clf, HybridClassifier)
        self.assertEqual(clf.window_ms, 500)
        self.assertEqual(clf.strategy, config.HYBRID_STRATEGY)
        # ML 說 left_90，左手確實舉到 90°
        self.assertEqual(clf.predict(wf(L_shoulder_angle_mean=90.0))[0], "left_90")
        # 左手沒舉 → veto（conf 策略下 ML 機率 0.9 也採用 ML，所以只測 gate / veto）
        if clf.strategy in ("gate", "veto"):
            self.assertEqual(clf.predict(wf())[0], "none")
        self.assertEqual(len(clf.explain(wf())), 2)

    def test_strategy_override(self):
        clf = HybridClassifier(self.path, strategy="conf")
        self.assertEqual(clf.predict(wf())[0], "left_90")   # 機率 0.9 ≥ 0.6 → 用 ML
        with self.assertRaises(ValueError):
            HybridClassifier(self.path, strategy="bad")


class TestFailureReason(unittest.TestCase):

    def r(self, w, true, pred):
        return train_eval.rule_failure_reason(w, true, pred)

    def test_arm_reasons(self):
        self.assertEqual(self.r(wf(L_shoulder_angle_mean=NAN), "left_90", "none"), "肩角量不到(手肘出畫面)")
        self.assertEqual(self.r(wf(L_shoulder_angle_mean=10.0), "left_45", "none"), "肩角未達舉起門檻")
        self.assertEqual(self.r(wf(L_shoulder_angle_mean=90.0, L_elbow_angle_mean=90.0),
                                "left_90", "none"), "手肘未打直")
        self.assertEqual(self.r(wf(L_shoulder_angle_mean=90.0, L_shoulder_angle_std=99.0),
                                "left_90", "none"), "肩角不穩(std)")
        self.assertEqual(self.r(wf(L_shoulder_angle_mean=90.0, R_shoulder_angle_mean=120.0),
                                "left_90", "none"), "另一手也算舉起")
        self.assertEqual(self.r(wf(L_shoulder_angle_mean=125.0), "left_90", "left_135"), "角度跨等級")

    def test_body_and_none(self):
        self.assertEqual(self.r(wf(shoulder_rise_max=0.05), "jump", "none"), "跳躍門檻未達")
        self.assertEqual(self.r(wf(hip_rise_mean=NAN, shoulder_rise_mean=NAN), "squat", "none"),
                         "量不到肩/髖高度")
        self.assertEqual(self.r(wf(), "none", "left_45"), "無動作→誤判手臂")
        self.assertEqual(self.r(wf(), "none", "jump"), "無動作→誤觸跳躍")

    def test_rescue_table(self):
        lab = pd.DataFrame([wf(L_shoulder_angle_mean=125.0), wf(), wf()])
        lab["label"] = ["left_90", "none", "none"]
        rule = ["left_135", "none", "left_45"]
        t = train_eval.rescue_table(lab, rule, {"m": ["left_90", "left_45", "none"]})
        cross = t[t["reason"] == "角度跨等級"].iloc[0]
        self.assertEqual((cross["rule_wrong"], cross["m_rescued"]), (1, 1))
        rev = t[(t["reason"] == "(規則對→此方法錯)") & (t["label"] == "none")].iloc[0]
        self.assertEqual(rev["m_rescued"], -1)


class TestSelect(unittest.TestCase):

    def test_select_respects_constraints(self):
        s = pd.DataFrame([
            {"method": "rule", "window_ms": 500, "trial_hit_rate": 0.8, "macro_f1": 0.8,
             "false_per_min": 1.0, "transition_false_rate": 0.3},
            {"method": "a", "window_ms": 500, "trial_hit_rate": 0.99, "macro_f1": 0.9,
             "false_per_min": 2.0, "transition_false_rate": 0.3},   # 誤觸太多
            {"method": "b", "window_ms": 500, "trial_hit_rate": 0.9, "macro_f1": 0.85,
             "false_per_min": 0.5, "transition_false_rate": 0.34},
            {"method": "c", "window_ms": 500, "trial_hit_rate": 0.9, "macro_f1": 0.80,
             "false_per_min": 0.5, "transition_false_rate": 0.2},
        ])
        self.assertEqual(train_eval.select_method(s)["method"], "b")
        # 都沒有比規則法命中率高 → None（維持規則法）
        s.loc[s["method"] != "rule", "trial_hit_rate"] = 0.7
        self.assertIsNone(train_eval.select_method(s))


if __name__ == "__main__":
    unittest.main(verbosity=1)
