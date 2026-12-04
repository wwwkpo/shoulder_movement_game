"""機器學習分類器（M6）。

載入 tools/train_eval.py --save-models 產生的 .joblib 模型包，實作與規則法相同的
predict() 介面，由 config.CLASSIFIER = "ml" 或 main.py --classifier ml 切換。

模型包（dict）內容：
    method        "lr" | "rf" | "xgb" | "tree"
    model         已訓練的 estimator（predict_proba 輸出對應 classes 的整數編碼）
    classes       類別字串清單（index = 模型輸出的整數類別）
    feature_names 特徵欄位順序（= WINDOW_FEATURE_NAMES）
    window_ms     訓練時的視窗長度（即時判定必須用同一個長度）
    stride_ms     訓練時的視窗步距
"""
from pathlib import Path

import numpy as np

import config
from classifiers.base import Classifier


def save_bundle(path, bundle: dict) -> Path:
    import joblib
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)
    return path


class MLClassifier(Classifier):

    def __init__(self, model_path=None, bundle: dict | None = None):
        if bundle is None:
            import joblib
            model_path = Path(model_path or config.ML_MODEL_PATH)
            if not model_path.is_file():
                raise FileNotFoundError(
                    f"找不到 ML 模型檔：{model_path}\n"
                    "請先錄資料並執行 python tools/train_eval.py --save-models")
            bundle = joblib.load(model_path)
        self.method: str = bundle["method"]
        self.model = bundle["model"]
        self.classes: list[str] = list(bundle["classes"])
        self.feature_names: list[str] = list(bundle["feature_names"])
        self.window_ms: int = int(bundle["window_ms"])
        self.stride_ms: int = int(bundle.get("stride_ms", config.WINDOW_STRIDE_MS))

    def _vector(self, window_features: dict) -> np.ndarray:
        return np.array([[float(window_features.get(f, 0.0)) for f in self.feature_names]])

    def predict_proba(self, window_features: dict) -> np.ndarray:
        return self.model.predict_proba(self._vector(window_features))[0]

    def predict(self, window_features: dict) -> tuple[str, float]:
        proba = self.predict_proba(window_features)
        i = int(np.argmax(proba))
        return self.classes[i], float(proba[i])

    def explain(self, window_features: dict) -> list[str]:
        """classify 模式畫面用：列出機率最高的 3 個類別。"""
        proba = self.predict_proba(window_features)
        order = np.argsort(proba)[::-1][:3]
        lines = [f"[{self.method} {self.window_ms}ms] p>{config.PROB_THRESHOLD}"]
        for i in order:
            mark = "✓" if proba[i] > config.PROB_THRESHOLD else "✗"
            lines.append(f"{self.classes[i]:>10s}  p={proba[i]:.2f} {mark}")
        return lines
