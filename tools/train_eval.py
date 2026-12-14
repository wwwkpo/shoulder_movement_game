"""四種方法比較：規則法 / Logistic Regression / Random Forest / XGBoost（M6）。

用法：
    python tools/train_eval.py                                   # 讀 data/raw，比較 500 與 1000ms 視窗
    python tools/train_eval.py --window-ms 500 --methods rule rf
    python tools/train_eval.py --save-models                     # 另外用全部受試者訓練並存模型到 models/
    python tools/train_eval.py --transition-none                 # 過渡實驗：ML 另跑一組「過渡視窗當 none」

驗證：留一人交叉驗證（LOSO），每位受試者輪流當測試者（規則法不需訓練，同樣逐人評估）。

輸出（outputs/eval_YYYYmmdd_HHMMSS/）：
    summary.csv                 各方法 × 視窗長度的指標總表
    per_class_{w}.csv           各類別 F1（比較規則法與 ML 各自擅長的類別）
    confusion_{method}_{w}.csv / .png   混淆矩陣
    per_subject_{w}.csv         每位測試者的 Macro-F1（新玩家泛化能力）
    feature_importance_{w}.csv  RF / XGB 特徵重要度
    tree_rules_{w}.txt          淺層決策樹學出的門檻（和人工規則比較）
    report.md                   以上重點整理 + 成功標準檢查

指標定義（視窗層級，只算有標記的視窗）：
    macro_f1      各類別 F1 平均（主要指標）
    miss_rate     漏判率：真實為動作（非 none）的視窗被判成其他類別的比例
    false_rate    誤判率：真實為 none 的視窗被判成任何動作的比例
    adjacent_acc  相鄰容忍準確率：同一手、角度差一級（例 90↔135）也算對
    infer_ms      單一視窗推論時間（中位數，毫秒）
試次層級（模擬即時判定：連續 CONFIRM_WINDOWS 個視窗相同且 prob > PROB_THRESHOLD）：
    trial_hit_rate   動作試次在 prep+hold 期間判定成立為目標類別的比例
    latency_ms       判定成立時間 − 保持開始時間（中位數；> 0 表示到位後多久判定）
    false_per_min    無動作腳本期間每分鐘誤觸發（判定成立為非 none）的次數
混合策略（--hybrid，classifiers/hybrid.py）：
    hyb_conf / hyb_veto / hyb_gate：規則法 + 基底 ML（--hybrid-base，預設 xgb）組合；
    同一折共用基底模型，不另外訓練。策略選擇標準預先寫死在 select_method()：
    試次命中率 > 規則法、無動作誤觸 / 分 ≤ 規則法、過渡誤判率 ≤ 規則法 + 0.05 的方法中，取試次命中率最高者，
    同分取 macro-F1 較高者。
相對 baseline（規則法）：baseline_delta.csv、per_class_delta_{w}.csv、per_subject_{w}.csv
    rescue_{w}.csv：規則法判錯的視窗依「規則法哪個條件沒過」分類，統計各方法救回多少
    （rule_failure_reason()）；以及規則法判對、該方法判錯的反向數量。
過渡實驗（--transition-none）：
    每個 ML 方法另跑一組 {method}_tr：訓練時把舉手途中 / 放下途中的過渡視窗當 none 加入
    （tools/dataset.py 的 transition 欄）。測試集不變，指標可直接和原方法比較。
    transition_false_rate  過渡視窗被判成動作的比例（所有方法都算；越低越不會「手還在動就判定」）
"""
import argparse
import math
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
from classifiers.hybrid import combine  # noqa: E402
from classifiers.ml import save_bundle  # noqa: E402
from classifiers.rule import RuleClassifier, _angle_grade, _elbow_ok, _jump, _p, _squat  # noqa: E402
from game import GAME_LABELS  # noqa: E402
from judge import Judge  # noqa: E402
from tools.dataset import build_dataset, labeled, transitions  # noqa: E402
from window import WINDOW_FEATURE_NAMES  # noqa: E402

ALL_LABELS = GAME_LABELS + ["none"]
METHODS = ["rule", "lr", "rf", "xgb"]
TR_SUFFIX = "_tr"   # 過渡實驗變體：rf_tr = RF + 過渡視窗當 none 訓練
HYB_PREFIX = "hyb_"  # 混合策略：hyb_gate = 規則法 + HYBRID_BASE 以 gate 策略組合
HYBRID_METHODS = ["hyb_conf", "hyb_veto", "hyb_gate"]
HYBRID_BASE = "xgb"  # run(hybrid_base=...) 會改寫
V1_SUFFIX = "_v1"    # 規則法 v1：rule_v1、hyb_conf_v1（混合時規則部分用 v1）
BASELINE = "rule"    # 差值表 / 歸因 / 選擇標準的比較對象；run(baseline=...) 會改寫


def is_hybrid(method: str) -> bool:
    return method.startswith(HYB_PREFIX)


def is_rule(method: str) -> bool:
    return method in ("rule", "rule" + V1_SUFFIX)


def rule_overrides(method: str) -> dict | None:
    """規則法（或混合中的規則部分）要用的門檻：_v1 → config.RULE_V1，否則目前 config。"""
    return dict(config.RULE_V1) if method.endswith(V1_SUFFIX) else None


def rule_method_of(method: str) -> str:
    return "rule" + V1_SUFFIX if method.endswith(V1_SUFFIX) else "rule"


def hybrid_strategy(method: str) -> str:
    st = method[len(HYB_PREFIX):]
    return st[:-len(V1_SUFFIX)] if st.endswith(V1_SUFFIX) else st


def train_method(method: str) -> str:
    """實際要訓練的模型：混合策略用 HYBRID_BASE，其餘就是自己。"""
    return HYBRID_BASE if is_hybrid(method) else method


def base_method(method: str) -> str:
    method = train_method(method)
    return method[:-len(TR_SUFFIX)] if method.endswith(TR_SUFFIX) else method


def training_set(df_all: pd.DataFrame, method: str, exclude_subject=None) -> pd.DataFrame:
    """訓練資料：有標記視窗；_tr 變體另外加入過渡視窗（label=none）。"""
    data = labeled(df_all)
    if method.endswith(TR_SUFFIX):
        data = pd.concat([data, transitions(df_all)], ignore_index=True)
    if exclude_subject is not None:
        data = data[data["subject"] != exclude_subject]
    return data
_GRADES = [45, 90, 135, 180]


# ------------------------------------------------------------------ #
# 模型

def make_model(method: str):
    rs = config.ML_RANDOM_STATE
    if method == "lr":
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.impute import SimpleImputer
        from sklearn.preprocessing import StandardScaler
        # 選用關鍵點（手腕 / 膝 / 腳踝）看不到時特徵是 NaN：LR 不能吃 NaN，先補中位數
        # 並加「缺值指示欄」；RF / XGB / tree 可直接處理 NaN
        return make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
            StandardScaler(), LogisticRegression(max_iter=3000))
    if method == "rf":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(n_estimators=300, min_samples_leaf=2,
                                      n_jobs=-1, random_state=rs)
    if method == "xgb":
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.1,
                             subsample=0.8, colsample_bytree=0.8,
                             # exact：切點取兩側資料中點；預設 hist 的切點貼在資料群邊緣，
                             # 新受試者角度稍有偏移就會掉到另一類（資料量小，exact 也夠快）
                             tree_method="exact",
                             eval_metric="mlogloss", n_jobs=4, random_state=rs)
    if method == "tree":
        from sklearn.tree import DecisionTreeClassifier
        return DecisionTreeClassifier(max_depth=4, min_samples_leaf=5, random_state=rs)
    raise ValueError(method)


def sample_weights(train: pd.DataFrame, share: float | None = None) -> np.ndarray:
    """每筆訓練資料的權重。

    1. 類別平衡：每個類別的總權重相同（等同 sklearn class_weight="balanced"）。
    2. none 類別內部：過渡視窗（transition=1）合計佔 none 總權重的 share，
       無動作腳本視窗佔 1 - share。沒有過渡視窗或沒有腳本視窗時，另一方拿全部。
    權重平均值為 1。
    """
    share = config.TRANSITION_NONE_SHARE if share is None else share
    labels = train["label"].to_numpy()
    n, k = len(labels), len(set(labels))
    w = np.zeros(n)
    for c in set(labels):
        m = labels == c
        w[m] = n / (k * m.sum())
    if "transition" in train.columns:
        is_tr = train["transition"].to_numpy() == 1
        none = labels == "none"
        tr, sc = none & is_tr, none & ~is_tr
        if tr.any() and sc.any():
            total = w[none].sum()
            w[tr] = total * share / tr.sum()
            w[sc] = total * (1 - share) / sc.sum()
    return w


def fit_bundle(method: str, train: pd.DataFrame, window_ms: int, stride_ms: int) -> dict:
    """訓練一個模型，回傳 MLClassifier 可載入的模型包。

    類別用整數編碼（XGBoost 要求 0..k-1 連續），只含訓練資料中出現的類別。
    所有模型都用 sample_weights()（類別平衡 + none 內部過渡 / 腳本比例）。
    """
    classes = [c for c in ALL_LABELS if c in set(train["label"])]
    y = train["label"].map({c: i for i, c in enumerate(classes)}).to_numpy()
    X = train[WINDOW_FEATURE_NAMES].to_numpy(dtype=float)
    w = sample_weights(train)
    model = make_model(base_method(method))
    if base_method(method) == "lr":
        model.fit(X, y, logisticregression__sample_weight=w)   # Pipeline 要指定步驟名
    else:
        model.fit(X, y, sample_weight=w)
    if base_method(method) == "rf":
        model.set_params(n_jobs=1)   # 即時推論一次只送一個視窗，多執行緒反而變慢
    return {"method": method, "model": model, "classes": classes,
            "feature_names": list(WINDOW_FEATURE_NAMES),
            "window_ms": window_ms, "stride_ms": stride_ms,
            "trained_subjects": sorted(train["subject"].unique().tolist()),
            "created": datetime.now().isoformat(timespec="seconds")}


def predict_df(method: str, bundle: dict | None, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """對 df 每列（需為有效視窗）預測，回傳 (labels, probs)。"""
    if len(df) == 0:
        return np.array([], dtype=object), np.array([])
    if is_rule(method):
        rule = RuleClassifier(rule_overrides(method))
        out = [rule.predict(r) for r in df[WINDOW_FEATURE_NAMES].to_dict("records")]
        return np.array([o[0] for o in out], dtype=object), np.array([o[1] for o in out])
    if is_hybrid(method):
        strategy = hybrid_strategy(method)
        rl, _ = predict_df(rule_method_of(method), None, df)
        ml, mp = predict_df(train_method(method), bundle, df)
        out = [combine(strategy, a, b, c, wf) for a, b, c, wf in
               zip(rl, ml, mp, df[WINDOW_FEATURE_NAMES].to_dict("records"))]
        return np.array([o[0] for o in out], dtype=object), np.array([o[1] for o in out])
    proba = bundle["model"].predict_proba(df[WINDOW_FEATURE_NAMES].to_numpy(dtype=float))
    idx = proba.argmax(axis=1)
    classes = np.array(bundle["classes"], dtype=object)
    return classes[idx], proba[np.arange(len(idx)), idx]


def inference_ms(method: str, bundle: dict | None, df: pd.DataFrame, n: int = 200) -> float:
    """單一視窗推論時間（模擬即時：一次只送一個視窗）。"""
    rows = df[WINDOW_FEATURE_NAMES].head(n)
    if len(rows) == 0:
        return float("nan")
    times = []
    if is_hybrid(method):
        rule = RuleClassifier(rule_overrides(method))
        X = rows.to_numpy(dtype=float)
        strategy = hybrid_strategy(method)
        classes = bundle["classes"]
        for i, r in enumerate(rows.to_dict("records")):
            t0 = time.perf_counter()
            rl, _ = rule.predict(r)
            pr = bundle["model"].predict_proba(X[i:i + 1])[0]
            k = int(np.argmax(pr))
            combine(strategy, rl, classes[k], float(pr[k]), r)
            times.append(time.perf_counter() - t0)
    elif is_rule(method):
        rule = RuleClassifier(rule_overrides(method))
        for r in rows.to_dict("records"):
            t0 = time.perf_counter()
            rule.predict(r)
            times.append(time.perf_counter() - t0)
    else:
        X = rows.to_numpy(dtype=float)
        for i in range(len(X)):
            t0 = time.perf_counter()
            bundle["model"].predict_proba(X[i:i + 1])
            times.append(time.perf_counter() - t0)
    return float(np.median(times) * 1000)


# ------------------------------------------------------------------ #
# 指標

def _arm(label: str):
    side, _, grade = label.partition("_")
    if side in ("left", "right") and grade.isdigit():
        return side, _GRADES.index(int(grade))
    return None


def adjacent_correct(y_true, y_pred) -> np.ndarray:
    out = []
    for t, p in zip(y_true, y_pred):
        if t == p:
            out.append(True)
            continue
        at, ap = _arm(t), _arm(p)
        out.append(bool(at and ap and at[0] == ap[0] and abs(at[1] - ap[1]) <= 1))
    return np.array(out, dtype=bool)


def window_metrics(y_true, y_pred) -> dict:
    from sklearn.metrics import accuracy_score, f1_score
    y_true, y_pred = np.asarray(y_true, dtype=object), np.asarray(y_pred, dtype=object)
    present = [c for c in ALL_LABELS if c in set(y_true)]
    action = y_true != "none"
    none = ~action
    return {
        "n_windows": int(len(y_true)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "miss_rate": float(np.mean(y_pred[action] != y_true[action])) if action.any() else float("nan"),
        "false_rate": float(np.mean(y_pred[none] != "none")) if none.any() else float("nan"),
        "adjacent_acc": float(np.mean(adjacent_correct(y_true, y_pred))),
    }


def rule_failure_reason(wf: dict, true_label: str, rule_pred: str, p: dict | None = None) -> str:
    """規則法把 true_label 判成 rule_pred（判錯）時，是哪個條件沒過。

    依 classifiers/rule.py 的判斷順序重現（jump → squat → 手臂），用 config 的門檻，
    不解析 explain 文字。回傳簡短的中文原因代碼（rescue_{w}.csv 用）。
    """
    nan = float("nan")
    if true_label == "none":
        if rule_pred in ("jump", "squat"):
            return f"無動作→誤觸{'跳躍' if rule_pred == 'jump' else '蹲下'}"
        return "無動作→誤判手臂"
    if true_label == "jump":
        if math.isnan(wf.get("shoulder_rise_max", nan)) and math.isnan(wf.get("hip_rise_max", nan)):
            return "量不到肩/髖高度"
        if rule_pred == "squat":
            return "跳躍→誤觸蹲下"
        return "跳躍門檻未達"
    if true_label == "squat":
        if math.isnan(wf.get("hip_rise_mean", nan)) and math.isnan(wf.get("shoulder_rise_mean", nan)):
            return "量不到肩/髖高度"
        if rule_pred == "jump":
            return "蹲下→誤觸跳躍"
        return "蹲下門檻未達"
    # 手臂類別
    if _jump(wf, p)[0]:
        return "誤觸跳躍"
    if _squat(wf, p)[0]:
        return "誤觸蹲下"
    side = "L" if true_label.startswith("left_") else "R"
    other = "R" if side == "L" else "L"
    ang = wf.get(f"{side}_shoulder_angle_mean", nan)
    elb = wf.get(f"{side}_elbow_angle_mean", nan)
    std = wf.get(f"{side}_shoulder_angle_std", nan)
    if ang is None or math.isnan(ang):
        return "肩角量不到(手肘出畫面)"
    if ang < _p(p, "ARM_RAISED_MIN"):
        return "肩角未達舉起門檻"
    if not _elbow_ok(elb, ang, p):
        return "手肘未打直"
    if math.isnan(std) or std > _p(p, "ARM_STABLE_STD"):
        return "肩角不穩(std)"
    o_ang = wf.get(f"{other}_shoulder_angle_mean", nan)
    o_elb = wf.get(f"{other}_elbow_angle_mean", nan)
    o_std = wf.get(f"{other}_shoulder_angle_std", nan)
    if (not math.isnan(o_ang) and o_ang >= _p(p, "OTHER_ARM_RAISED_MIN")
            and _elbow_ok(o_elb, o_ang, p) and o_std <= _p(p, "ARM_STABLE_STD")):
        return "另一手也算舉起"
    if rule_pred.startswith(("left_", "right_")) and rule_pred.split("_")[0] != true_label.split("_")[0]:
        return "判成另一手"
    grade = _angle_grade(ang, p)
    if f"_{grade}" != "_" + true_label.split("_")[1]:
        return "角度跨等級"
    return "其他"


def rescue_table(lab: pd.DataFrame, rule_pred, preds: dict, p: dict | None = None) -> pd.DataFrame:
    """規則法判錯的視窗，依原因 × 真實類別統計，每個方法救回多少。

    lab：與 rule_pred / preds[m] 同順序的有標記視窗；preds：{method: y_pred}。
    另加「規則對、方法錯」的反向列（reason = "(規則對→此方法錯)"）。
    """
    lab = lab.reset_index(drop=True)
    y = lab["label"].to_numpy(dtype=object)
    rule_pred = np.asarray(rule_pred, dtype=object)
    wrong = rule_pred != y
    reasons = np.array([""] * len(lab), dtype=object)
    recs = lab[WINDOW_FEATURE_NAMES].to_dict("records")
    for i in np.where(wrong)[0]:
        reasons[i] = rule_failure_reason(recs[i], y[i], rule_pred[i], p)
    rows = []
    for (lbl, rsn), idx in pd.Series(range(len(lab)))[wrong].groupby(
            [y[wrong], reasons[wrong]]).groups.items():
        idx = np.asarray(list(idx))
        row = {"label": lbl, "reason": rsn, "rule_wrong": len(idx)}
        for m, p in preds.items():
            row[f"{m}_rescued"] = int(np.sum(np.asarray(p, dtype=object)[idx] == y[idx]))
        rows.append(row)
    for lbl in [c for c in ALL_LABELS if c in set(y)]:
        ok = (~wrong) & (y == lbl)
        row = {"label": lbl, "reason": "(規則對→此方法錯)", "rule_wrong": 0}
        for m, p in preds.items():
            row[f"{m}_rescued"] = -int(np.sum(np.asarray(p, dtype=object)[ok] != y[ok]))
        rows.append(row)
    out = pd.DataFrame(rows)
    return out.sort_values(["reason", "label"]).reset_index(drop=True) if len(out) else out


SELECT_FALSE_SLACK = 0.05   # 過渡誤判率可比規則法多的容許量


def select_method(summary: pd.DataFrame) -> pd.Series | None:
    """預先定好的選擇標準（避免看結果才挑）。

    候選：所有非規則法的方法 × 視窗長度。條件（與同視窗的規則法比）：
      trial_hit_rate > 規則法（沒有比 baseline 好就不換）、
      false_per_min ≤ 規則法、transition_false_rate ≤ 規則法 + SELECT_FALSE_SLACK
    其中取 trial_hit_rate 最高，同分取 macro_f1 較高。都不合格回傳 None。
    """
    cands = []
    for _, r in summary[summary["method"] != BASELINE].iterrows():
        b = summary[(summary["method"] == BASELINE) & (summary["window_ms"] == r["window_ms"])]
        if b.empty:
            continue
        b = b.iloc[0]
        hit_ok = r["trial_hit_rate"] > b["trial_hit_rate"]   # 必須比規則法好，否則不值得換
        fpm_ok = (np.isnan(b["false_per_min"]) or r["false_per_min"] <= b["false_per_min"] + 1e-9)
        tr_ok = (np.isnan(b["transition_false_rate"])
                 or r["transition_false_rate"] <= b["transition_false_rate"] + SELECT_FALSE_SLACK)
        if hit_ok and fpm_ok and tr_ok:
            cands.append(r)
    if not cands:
        return None
    c = pd.DataFrame(cands).sort_values(["trial_hit_rate", "macro_f1"], ascending=False)
    return c.iloc[0]


def simulate_trials(windows: pd.DataFrame, preds: np.ndarray, probs: np.ndarray) -> dict:
    """在測試者的全部視窗（含過渡、無效）上模擬即時判定。

    windows 需含 source / trial_id / target / phase / valid_window / hold_start_ms，依時間排序；
    preds / probs 與 windows 對齊（無效視窗為 None / 0）。
    """
    hits, lat, n_trials = 0, [], 0
    false_events, none_ms = 0, 0.0
    w = windows.assign(pred_=preds, prob_=probs)
    for (_, tid), g in w.groupby(["source", "trial_id"], sort=False):
        if tid < 0:
            continue
        if "trial_discarded" in g.columns and g["trial_discarded"].iloc[0]:
            continue    # 錄製時作廢或事後排除（*_excluded.csv）的試次不計
        g = g.sort_values("timestamp_ms")
        target = g["target"].iloc[0]
        judge = Judge()
        if target == "none":
            g = g[g["phase"] == "none"]
            if len(g) < 2:
                continue
            none_ms += g["timestamp_ms"].iloc[-1] - g["timestamp_ms"].iloc[0]
            for r in g.itertuples():
                res = judge.feed(r.pred_ if r.valid_window else None, r.prob_, r.timestamp_ms)
                if res is not None and res[0] != "none":
                    false_events += 1
            continue
        g = g[g["phase"].isin(["prep", "hold"])]
        if g.empty:
            continue
        n_trials += 1
        for r in g.itertuples():
            res = judge.feed(r.pred_ if r.valid_window else None, r.prob_, r.timestamp_ms)
            if res is not None and res[0] == target:
                hits += 1
                if not np.isnan(r.hold_start_ms):
                    lat.append(res[1] - r.hold_start_ms)
                break
    return {
        "n_trials": n_trials,
        "trial_hit_rate": hits / n_trials if n_trials else float("nan"),
        "latency_ms": float(np.median(lat)) if lat else float("nan"),
        "false_per_min": false_events / (none_ms / 60000) if none_ms > 0 else float("nan"),
    }


# ------------------------------------------------------------------ #
# 交叉驗證

def evaluate(df_all: pd.DataFrame, methods: list[str], window_ms: int, stride_ms: int,
             test_subjects: list[str] | None = None) -> dict:
    """LOSO：回傳 {method: {"y_true","y_pred","per_subject","trial","infer_ms"}}。

    test_subjects：只拿這些人當測試者（其餘人只當訓練資料）。--holdout S4 用：
    模型只用其他人訓練，在 S4 上算指標＝盲測。
    """
    data = labeled(df_all)
    trans = transitions(df_all)
    subjects = sorted(data["subject"].unique())
    if test_subjects is not None:
        missing = set(test_subjects) - set(subjects)
        if missing:
            raise ValueError(f"找不到測試者 {sorted(missing)}（資料中有 {subjects}）")
        subjects = [s for s in subjects if s in set(test_subjects)]
    if data["subject"].nunique() < 2 and any(not is_rule(m) for m in methods):
        raise ValueError(f"留一人交叉驗證至少需要 2 位受試者，目前只有 {subjects}")
    results = {}
    cache = {}   # (訓練方法, 測試者) → 模型包；混合策略和基底 ML 共用同一折的模型
    for method in methods:
        y_true, y_pred, per_subj, infer = [], [], {}, []
        tr_wrong, tr_total = 0, 0
        all_preds = pd.Series([None] * len(df_all), index=df_all.index, dtype=object)
        all_probs = pd.Series(0.0, index=df_all.index)
        for s in subjects:
            test = data[data["subject"] == s]
            tm = train_method(method)
            if is_rule(method):
                bundle = None
            elif (tm, s) in cache:
                bundle = cache[(tm, s)]
            else:
                train = training_set(df_all, tm, exclude_subject=s)
                bundle = cache[(tm, s)] = fit_bundle(tm, train, window_ms, stride_ms)
            p, _ = predict_df(method, bundle, test)
            y_true.extend(test["label"])
            y_pred.extend(p)
            per_subj[s] = window_metrics(test["label"], p)["macro_f1"]
            # 該測試者全部有效視窗（含過渡）→ 模擬即時判定
            mask = (df_all["subject"] == s) & (df_all["valid_window"] == 1)
            pp, pr = predict_df(method, bundle, df_all[mask])
            all_preds[mask] = pp
            all_probs[mask] = pr
            infer.append(inference_ms(method, bundle, test))
            # 過渡視窗（手還在動）被判成動作的比例
            ts_ = trans[trans["subject"] == s]
            tp, _ = predict_df(method, bundle, ts_)
            tr_wrong += int(np.sum(tp != "none"))
            tr_total += len(ts_)
        # 只模擬有當測試者的人（--holdout 時其他人沒有預測，不能算成漏判）
        tm_mask = df_all["subject"].isin(subjects).to_numpy()
        trial = simulate_trials(df_all[tm_mask], all_preds.to_numpy()[tm_mask],
                                all_probs.to_numpy()[tm_mask])
        trial["transition_false_rate"] = tr_wrong / tr_total if tr_total else float("nan")
        results[method] = {"y_true": np.array(y_true, dtype=object),
                           "y_pred": np.array(y_pred, dtype=object),
                           "per_subject": per_subj, "trial": trial,
                           "infer_ms": float(np.nanmedian(infer))}
        m = window_metrics(results[method]["y_true"], results[method]["y_pred"])
        print(f"  [{window_ms}ms] {method:6s} macro-F1={m['macro_f1']:.3f} "
              f"漏判={m['miss_rate']:.3f} 誤判={m['false_rate']:.3f} "
              f"試次命中={trial['trial_hit_rate']:.3f} "
              f"過渡誤判={trial['transition_false_rate']:.3f}")
    return results


# ------------------------------------------------------------------ #
# 輸出

def _save_confusion(y_true, y_pred, path_csv: Path, title: str):
    from sklearn.metrics import confusion_matrix
    labels = [c for c in ALL_LABELS if c in set(y_true) | set(y_pred)]
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    pd.DataFrame(cm, index=[f"true_{c}" for c in labels], columns=labels).to_csv(
        path_csv, encoding="utf-8-sig")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        fig, ax = plt.subplots(figsize=(8, 7))
        im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
        ax.set_yticks(range(len(labels)), labels)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.set_title(title)
        for i in range(len(labels)):
            for j in range(len(labels)):
                if cm[i, j]:
                    ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                            color="white" if norm[i, j] > 0.5 else "black")
        fig.colorbar(im, ax=ax, fraction=0.046)
        fig.tight_layout()
        fig.savefig(path_csv.with_suffix(".png"), dpi=120)
        plt.close(fig)
    except Exception as e:  # 沒有 matplotlib 時只輸出 CSV
        print(f"  （略過混淆矩陣圖：{e}）")


def _importance(df: pd.DataFrame, methods: list[str], window_ms: int, stride_ms: int,
                out_dir: Path, save_models: bool) -> list[str]:
    """用全部受試者訓練：特徵重要度、淺層決策樹門檻、（可選）存模型。回傳存檔路徑。"""
    from sklearn.tree import export_text
    data = labeled(df)
    saved = []
    imp = {}
    for method in methods:
        if is_rule(method) or is_hybrid(method):
            continue
        bundle = fit_bundle(method, training_set(df, method), window_ms, stride_ms)
        if base_method(method) in ("rf", "xgb"):
            imp[method] = bundle["model"].feature_importances_
        if save_models:
            saved.append(str(save_bundle(
                config.BASE_DIR / "models" / f"ml_{method}_{window_ms}.joblib", bundle)))
    if imp:
        fi = pd.DataFrame(imp, index=WINDOW_FEATURE_NAMES)
        fi["mean"] = fi.mean(axis=1)
        fi.sort_values("mean", ascending=False).to_csv(
            out_dir / f"feature_importance_{window_ms}.csv", encoding="utf-8-sig")
    tree = fit_bundle("tree", data, window_ms, stride_ms)
    txt = export_text(tree["model"], feature_names=WINDOW_FEATURE_NAMES,
                      class_names=tree["classes"], decimals=2)
    (out_dir / f"tree_rules_{window_ms}.txt").write_text(
        "# 深度 4 決策樹（全部受試者訓練）學出的門檻；和 classifiers/rule.py 的人工門檻比較\n"
        f"# 人工門檻：JUMP_RISE={config.JUMP_RISE} JUMP_RANGE={config.JUMP_RANGE} "
        f"SQUAT_DROP={config.SQUAT_DROP} ARM_RAISED_MIN={config.ARM_RAISED_MIN} "
        f"ELBOW_STRAIGHT_MIN={config.ELBOW_STRAIGHT_MIN} ARM_STABLE_STD={config.ARM_STABLE_STD} "
        f"ARM_ANGLE_BOUNDARIES={config.ARM_ANGLE_BOUNDARIES}\n\n" + txt, encoding="utf-8")
    return saved


def _md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(
            f"{v:.3f}" if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(lines)


DELTA_COLS = ["macro_f1", "accuracy", "miss_rate", "false_rate", "adjacent_acc",
              "trial_hit_rate", "latency_ms", "false_per_min", "transition_false_rate", "infer_ms"]


def baseline_delta(summary: pd.DataFrame) -> pd.DataFrame:
    """各方法指標 − 同視窗長度的規則法（baseline）。"""
    rows = []
    for _, r in summary[summary["method"] != BASELINE].iterrows():
        b = summary[(summary["method"] == BASELINE) & (summary["window_ms"] == r["window_ms"])]
        if b.empty:
            continue
        b = b.iloc[0]
        rows.append({"method": r["method"], "window_ms": int(r["window_ms"]),
                     **{f"Δ{c}": float(r[c] - b[c]) for c in DELTA_COLS if c in r}})
    return pd.DataFrame(rows)


def write_report(summary: pd.DataFrame, per_class: dict, out_dir: Path, dataset_info: str,
                 extra: dict | None = None):
    extra = extra or {}
    lines = ["# 方法比較報告（規則法 baseline vs ML vs 混合）", "", dataset_info, "",
             "## 總表（留一人交叉驗證）", "", _md_table(summary), ""]
    delta = baseline_delta(summary)
    if not delta.empty:
        lines += ["## 相對規則法（baseline）的差值", "",
                  "Δmacro_f1、Δtrial_hit_rate、Δadjacent_acc 為正較好；"
                  "Δmiss_rate、Δfalse_rate、Δfalse_per_min、Δtransition_false_rate、Δlatency_ms 為負較好。", "",
                  _md_table(delta), ""]
    sel = select_method(summary)
    lines += ["## 正式方法選擇（預先定好的標準）", "",
              "條件：試次命中率 > 規則法、無動作誤觸 / 分 ≤ 規則法、過渡誤判率 ≤ 規則法 + "
              f"{SELECT_FALSE_SLACK}；其中取試次命中率最高，同分取 macro-F1 較高。", ""]
    lines.append(f"- 選定：**{sel['method']}（{int(sel['window_ms'])}ms）** 試次命中 "
                 f"{sel['trial_hit_rate']:.3f}、macro-F1 {sel['macro_f1']:.3f}"
                 if sel is not None else "- 沒有方法同時滿足條件 → 維持規則法")
    lines.append("")
    for w, t in extra.get("per_subject", {}).items():
        lines += [f"## 各測試者 macro-F1（{w}ms；括號為 FPS）", "", _md_table(t.reset_index()), ""]
    for w, t in extra.get("per_class_delta", {}).items():
        lines += [f"## 各類別 F1 相對規則法差值（{w}ms）", "", _md_table(t.reset_index()), ""]
    for w, t in extra.get("rescue", {}).items():
        lines += [f"## 規則法判錯原因與各方法救回數（{w}ms）", "",
                  "rule_wrong＝規則法判錯的視窗數；{方法}_rescued＝其中該方法判對的數量。"
                  "「(規則對→此方法錯)」列為負數：規則法判對、該方法反而判錯的視窗數。", "",
                  _md_table(t), ""]
    ml = summary[~summary["method"].map(is_rule)]
    if not ml.empty:
        best = ml.sort_values("macro_f1", ascending=False).iloc[0]
        rule = summary[(summary["method"] == BASELINE) & (summary["window_ms"] == best["window_ms"])]
        lines += ["## 成功標準檢查", "",
                  f"- 最佳 ML：{best['method']}（{int(best['window_ms'])}ms），Macro-F1 = {best['macro_f1']:.3f}"
                  f" → {'達標' if best['macro_f1'] >= 0.80 else '未達'} 0.80"]
        if not rule.empty:
            r = rule.iloc[0]
            lines += [
                f"- 漏判率 {best['miss_rate']:.3f} vs 規則法 {r['miss_rate']:.3f} → "
                f"{'較低' if best['miss_rate'] < r['miss_rate'] else '未較低'}",
                f"- 誤判率 {best['false_rate']:.3f} vs 規則法 {r['false_rate']:.3f} → "
                f"{'較低' if best['false_rate'] < r['false_rate'] else '未較低'}",
                f"- 推論時間 {best['infer_ms']:.2f} ms / 視窗（步距 {config.WINDOW_STRIDE_MS} ms 內即可即時）",
                f"- 判定延遲（保持開始 → 判定成立，中位數）{best['latency_ms']:.0f} ms → "
                f"{'符合' if best['latency_ms'] <= 1500 else '不符'} ≤ 1500 ms",
            ]
        lines.append("")
    tr = summary[summary["method"].str.endswith(TR_SUFFIX)]
    if not tr.empty:
        cols = ["macro_f1", "miss_rate", "false_rate", "trial_hit_rate", "latency_ms",
                "false_per_min", "transition_false_rate"]
        comp = []
        for _, v in tr.iterrows():
            b = summary[(summary["method"] == base_method(v["method"])) &
                        (summary["window_ms"] == v["window_ms"])]
            if b.empty:
                continue
            b = b.iloc[0]
            comp.append({"method": v["method"], "window_ms": int(v["window_ms"]),
                         **{f"Δ{c}": float(v[c] - b[c]) for c in cols}})
        if comp:
            lines += ["## 過渡實驗：過渡視窗當 none 訓練（_tr − 原方法）", "",
                      "Δtransition_false_rate、Δfalse_per_min 為負代表「手還在動」較不會被判成動作；"
                      "Δtrial_hit_rate 為負、Δlatency_ms 為正代表代價是較難判定 / 判得較慢。",
                      f"none 類別內過渡視窗合計佔 {config.TRANSITION_NONE_SHARE:.0%} 權重"
                      "（config.TRANSITION_NONE_SHARE），其餘給無動作腳本。", "",
                      _md_table(pd.DataFrame(comp)), ""]
    for w, pc in per_class.items():
        lines += [f"## 各類別 F1（{w}ms）", "", _md_table(pc.reset_index()), ""]
    lines += ["其餘輸出：confusion_*.png（混淆矩陣）、per_subject_*.csv（各測試者）、"
              "feature_importance_*.csv、tree_rules_*.txt（樹模型門檻 vs 人工規則）。", ""]
    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")


def subject_fps(data_dir, exclude_subjects=None) -> dict:
    """各受試者的錄製 FPS（幀間隔中位數換算）。"""
    from tools.dataset import find_sessions, load_frames
    gaps = {}
    for fp, _ in find_sessions(data_dir):
        f = load_frames(fp)
        if "subject" not in f.columns or f.empty:
            continue
        if exclude_subjects and str(f["subject"].iloc[0]) in set(exclude_subjects):
            continue
        gaps.setdefault(str(f["subject"].iloc[0]), []).extend(f["timestamp_ms"].diff().dropna().tolist())
    return {k: 1000 / float(np.median(v)) for k, v in gaps.items() if v}


def run(data_dir, window_list: list[int], methods: list[str], out_dir: Path,
        save_models: bool = False, stride_ms: int | None = None,
        transition_none: bool = False, hybrid: bool = False,
        hybrid_base: str = "xgb", baseline: str = "rule",
        exclude_subjects: list[str] | None = None,
        holdout: list[str] | None = None) -> pd.DataFrame:
    """exclude_subjects：完全不讀這些人（開發期間隔離盲測者）。
    holdout：只拿這些人當測試者，模型只用其他人訓練（盲測）。"""
    from sklearn.metrics import f1_score
    global HYBRID_BASE, BASELINE
    HYBRID_BASE = hybrid_base
    BASELINE = baseline
    stride_ms = stride_ms or config.WINDOW_STRIDE_MS
    methods = list(methods)
    if baseline not in methods:
        methods = [baseline] + methods
    if transition_none:
        methods = methods + [m + TR_SUFFIX for m in methods if not is_rule(m) and not is_hybrid(m)]
    if hybrid:
        methods = methods + [m for m in HYBRID_METHODS if m not in methods]
    try:
        fps = subject_fps(data_dir, exclude_subjects)
    except Exception:
        fps = {}
    extra = {"per_subject": {}, "per_class_delta": {}, "rescue": {}}
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, per_class_all, info = [], {}, []
    for wms in window_list:
        print(f"== 視窗 {wms}ms：建立資料集 ==")
        df = build_dataset(data_dir, wms, stride_ms, exclude_subjects=exclude_subjects)
        lab = labeled(df)
        counts = lab.groupby(["subject", "label"]).size().unstack(fill_value=0)
        counts.to_csv(out_dir / f"dataset_counts_{wms}.csv", encoding="utf-8-sig")
        info.append(f"- {wms}ms 視窗：受試者 {lab['subject'].nunique()} 位，"
                    f"有標記視窗 {len(lab)}、過渡視窗 {len(transitions(df))}（全部 {len(df)}）")
        res = evaluate(df, methods, wms, stride_ms, test_subjects=holdout)
        per_class = {}
        per_subject = {}
        for method, r in res.items():
            m = window_metrics(r["y_true"], r["y_pred"])
            m.update(r["trial"])
            ps = np.array(list(r["per_subject"].values()))
            rows.append({"method": method, "window_ms": wms, **m,
                         "macro_f1_subject_std": float(ps.std()), "infer_ms": r["infer_ms"]})
            present = [c for c in ALL_LABELS if c in set(r["y_true"])]
            per_class[method] = f1_score(r["y_true"], r["y_pred"], labels=present,
                                         average=None, zero_division=0)
            per_subject[method] = r["per_subject"]
            _save_confusion(r["y_true"], r["y_pred"], out_dir / f"confusion_{method}_{wms}.csv",
                            f"{method} ({wms}ms window)")
        pc = pd.DataFrame(per_class, index=present)
        pc.to_csv(out_dir / f"per_class_{wms}.csv", encoding="utf-8-sig")
        per_class_all[wms] = pc
        ps_df = pd.DataFrame(per_subject)
        ps_df.index = [f"{s} ({fps[s]:.0f}fps)" if s in fps else str(s) for s in ps_df.index]
        if BASELINE in ps_df.columns:
            for m in [c for c in ps_df.columns if c != BASELINE]:
                ps_df[f"Δ{m}"] = ps_df[m] - ps_df[BASELINE]
        ps_df.to_csv(out_dir / f"per_subject_{wms}.csv", encoding="utf-8-sig")
        extra["per_subject"][wms] = ps_df
        if BASELINE in res:
            pcd = pc.drop(columns=BASELINE).sub(pc[BASELINE], axis=0)
            pcd.to_csv(out_dir / f"per_class_delta_{wms}.csv", encoding="utf-8-sig")
            extra["per_class_delta"][wms] = pcd
            tested = sorted(holdout) if holdout else sorted(lab["subject"].unique())
            order = pd.concat([lab[lab["subject"] == s] for s in sorted(lab["subject"].unique())
                               if s in set(tested)])
            others = {m: r["y_pred"] for m, r in res.items()
                      if m != BASELINE and not m.endswith(TR_SUFFIX)}
            rt = rescue_table(order, res[BASELINE]["y_pred"], others, rule_overrides(BASELINE))
            rt.to_csv(out_dir / f"rescue_{wms}.csv", index=False, encoding="utf-8-sig")
            extra["rescue"][wms] = rt
        saved = _importance(df, methods, wms, stride_ms, out_dir, save_models)
        for s in saved:
            print(f"  模型已存：{s}")
    summary = pd.DataFrame(rows)
    summary.to_csv(out_dir / "summary.csv", index=False, encoding="utf-8-sig")
    baseline_delta(summary).to_csv(out_dir / "baseline_delta.csv", index=False, encoding="utf-8-sig")
    write_report(summary, per_class_all, out_dir, "\n".join(info), extra)
    print(f"\n結果已存到：{out_dir}")
    print(summary[["method", "window_ms", "macro_f1", "miss_rate", "false_rate",
                   "adjacent_acc", "trial_hit_rate", "latency_ms", "false_per_min",
                   "transition_false_rate", "infer_ms"]]
          .round(3).to_string(index=False))
    return summary


def main():
    ap = argparse.ArgumentParser(description="規則法 vs LR / RF / XGBoost（留一人交叉驗證）")
    ap.add_argument("--data", default=str(config.DATA_DIR / "raw"))
    ap.add_argument("--window-ms", type=int, nargs="+", default=[500, 1000])
    ap.add_argument("--methods", nargs="+", default=METHODS,
                    help="rule rule_v1 lr rf xgb（另可直接給 hyb_conf、hyb_conf_v1 等）")
    ap.add_argument("--out", default=None, help="輸出資料夾（預設 outputs/eval_時間）")
    ap.add_argument("--save-models", action="store_true",
                    help="用全部受試者訓練並存到 models/ml_{method}_{window}.joblib")
    ap.add_argument("--transition-none", action="store_true",
                    help="過渡實驗：每個 ML 方法另跑 {method}_tr（舉手 / 放下途中的視窗當 none 訓練）")
    ap.add_argument("--hybrid", action="store_true",
                    help="另跑混合策略 hyb_conf / hyb_veto / hyb_gate（規則法 + --hybrid-base）")
    ap.add_argument("--hybrid-base", default="xgb", choices=["lr", "rf", "xgb"],
                    help="混合策略的基底 ML（預設 xgb）")
    ap.add_argument("--baseline", default="rule", choices=["rule", "rule_v1"],
                    help="差值表 / 判錯歸因 / 選擇標準的比較對象（預設 rule＝目前門檻）")
    ap.add_argument("--exclude-subjects", nargs="+", default=None,
                    help="完全不讀這些受試者（例：開發期間隔離盲測者 S4）")
    ap.add_argument("--holdout", nargs="+", default=None,
                    help="盲測：只拿這些受試者當測試者，模型只用其他人訓練")
    args = ap.parse_args()
    out = Path(args.out) if args.out else config.OUTPUT_DIR / f"eval_{datetime.now():%Y%m%d_%H%M%S}"
    run(args.data, args.window_ms, args.methods, out, args.save_models,
        transition_none=args.transition_none, hybrid=args.hybrid, hybrid_base=args.hybrid_base,
        baseline=args.baseline, exclude_subjects=args.exclude_subjects, holdout=args.holdout)


if __name__ == "__main__":
    main()
