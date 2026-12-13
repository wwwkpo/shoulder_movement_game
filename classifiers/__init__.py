"""classifiers 套件：規則法與機器學習分類器（同一個 predict() 介面）。"""


def make_classifier(kind: str | None = None, model_path=None):
    """依 kind（"rule" | "ml" | "hybrid"，預設讀 config.CLASSIFIER）建立分類器。"""
    import config
    kind = kind or config.CLASSIFIER
    if kind == "rule":
        from classifiers.rule import RuleClassifier
        return RuleClassifier()
    if kind == "ml":
        from classifiers.ml import MLClassifier
        return MLClassifier(model_path)
    if kind == "hybrid":
        from classifiers.hybrid import HybridClassifier
        return HybridClassifier(model_path)
    raise ValueError(f"未知的分類器：{kind}")
