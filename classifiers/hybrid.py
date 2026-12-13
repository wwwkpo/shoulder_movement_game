"""混合判斷：規則法 + 機器學習（M6）。

規則法與 ML 各有擅長：規則法的跳躍 / 蹲下是明確的物理訊號（肩膀 / 髖部高度），
且「手沒舉起來」可以直接用肩角判斷；ML 在角度邊界、手腕被放錯位置、
無動作時的晃動等規則法容易出錯的地方較穩。combine() 定義三種組合方式，
tools/train_eval.py 用留一人交叉驗證比較後選定 config.HYBRID_STRATEGY。

策略
----
conf  ML 機率 >= HYBRID_CONF 用 ML，否則退回規則法（ML 沒把握時交給可解釋的規則）
veto  用 ML，但規則法做物理檢查否決：ML 判某手舉起、該側肩角平均 < ARM_RAISED_MIN
      或量不到（手肘看不到）→ 改判 none
gate  規則法判出 jump / squat 就採用（物理訊號明確），其他交給 ML 再套用 veto

回傳的機率：採用 ML 時是 ML 的機率；採用規則法時是 1.0（與 RuleClassifier 一致）。
"""
import math

import config
from classifiers.base import Classifier

STRATEGIES = ("conf", "veto", "gate")
_BODY = ("jump", "squat")


def _arm_side(label: str) -> str | None:
    if label.startswith("left_"):
        return "L"
    if label.startswith("right_"):
        return "R"
    return None


def veto(ml_label: str, ml_prob: float, wf: dict) -> tuple[str, float]:
    """ML 判某手舉起，但該側肩角明顯沒舉（或量不到）→ none。"""
    side = _arm_side(ml_label)
    if side is None:
        return ml_label, ml_prob
    ang = wf.get(f"{side}_shoulder_angle_mean", float("nan"))
    if ang is None or math.isnan(ang) or ang < config.ARM_RAISED_MIN:
        return "none", ml_prob
    return ml_label, ml_prob


def combine(strategy: str, rule_label: str, ml_label: str, ml_prob: float, wf: dict,
            conf: float | None = None) -> tuple[str, float]:
    """依策略組合規則法與 ML 的單一視窗預測。"""
    if strategy == "conf":
        conf = config.HYBRID_CONF if conf is None else conf
        return (ml_label, ml_prob) if ml_prob >= conf else (rule_label, 1.0)
    if strategy == "veto":
        return veto(ml_label, ml_prob, wf)
    if strategy == "gate":
        if rule_label in _BODY:
            return rule_label, 1.0
        return veto(ml_label, ml_prob, wf)
    raise ValueError(f"未知的混合策略：{strategy}（可用：{STRATEGIES}）")


class HybridClassifier(Classifier):
    """即時用的混合分類器：內部同時跑規則法與 ML 模型。"""

    def __init__(self, model_path=None, strategy: str | None = None):
        from classifiers.ml import MLClassifier
        from classifiers.rule import RuleClassifier
        self.strategy = strategy or config.HYBRID_STRATEGY
        if self.strategy not in STRATEGIES:
            raise ValueError(f"未知的混合策略：{self.strategy}（可用：{STRATEGIES}）")
        self.rule = RuleClassifier()
        self.ml = MLClassifier(model_path or config.HYBRID_MODEL_PATH)
        # 視窗長度跟著 ML 模型（main.py 依此建立 SlidingWindow）
        self.window_ms = self.ml.window_ms
        self.stride_ms = self.ml.stride_ms
        self.method = f"hybrid_{self.strategy}({self.ml.method})"

    def predict(self, window_features: dict) -> tuple[str, float]:
        rule_label, _ = self.rule.predict(window_features)
        ml_label, ml_prob = self.ml.predict(window_features)
        return combine(self.strategy, rule_label, ml_label, ml_prob, window_features)

    def explain(self, window_features: dict) -> list[str]:
        rule_label, _ = self.rule.predict(window_features)
        ml_label, ml_prob = self.ml.predict(window_features)
        label, prob = combine(self.strategy, rule_label, ml_label, ml_prob, window_features)
        return [f"[hybrid {self.strategy}] rule={rule_label}  ml={ml_label} p={ml_prob:.2f}",
                f"=> {label} p={prob:.2f}"]
