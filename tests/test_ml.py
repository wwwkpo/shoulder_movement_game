"""M6：錄製排程、離線切視窗、ML 分類器、四方法評估（不需鏡頭）。

用合成骨架模擬 3 位受試者照 RecordSchedule 錄製，寫成與 tools/record.py 相同格式的 CSV，
再跑 tools/train_eval.py 的完整流程。

執行：python tests/test_ml.py
"""
import math
import random
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import config  # noqa: E402
from calibration import CalibrationResult  # noqa: E402
from classifiers import make_classifier  # noqa: E402
from classifiers.ml import MLClassifier, save_bundle  # noqa: E402
from classifiers.rule import RuleClassifier  # noqa: E402
from features import compute_frame_features  # noqa: E402
from game import GAME_LABELS  # noqa: E402
from tests.test_features import make_pose  # noqa: E402
from tools import dataset, train_eval  # noqa: E402
from tools.record import RecordSchedule, make_items  # noqa: E402

FRAME_MS = 33


# ------------------------------------------------------------------ #
# 合成錄製

def _pose_for(info: dict, t_in_phase: int, rng: random.Random, bias: float):
    """依錄製狀態產生一幀骨架參數 (l_arm, r_arm, hip_drop)。"""
    phase, target, behavior = info["phase"], info["target"], info["behavior"]
    rest = 10 + rng.gauss(0, 1.5)
    l_arm = r_arm = rest
    hip = rng.gauss(0, 1.0)
    if target.startswith(("left_", "right_")):
        goal = float(target.split("_")[1]) + bias + rng.gauss(0, 3)
        goal = min(goal, 178)
        if phase == "prep":
            goal = rest + (goal - rest) * min(1.0, t_in_phase / 1000)
        if phase in ("prep", "hold"):
            if target.startswith("left_"):
                l_arm = goal
            else:
                r_arm = goal
    elif target == "squat" and phase in ("prep", "hold"):
        hip = 70 * (min(1.0, t_in_phase / 800) if phase == "prep" else 1.0) + rng.gauss(0, 2)
    elif target == "jump" and phase == "hold":
        hip = -60 * abs(math.sin(t_in_phase / 300 * math.pi))
    elif phase == "none":
        if behavior == "arm_swing":
            l_arm = 15 + 12 * math.sin(t_in_phase / 250)
            r_arm = 15 - 12 * math.sin(t_in_phase / 250)
        elif behavior == "sway":
            hip = 6 * math.sin(t_in_phase / 200)
        elif behavior == "walk":
            hip = -8 * abs(math.sin(t_in_phase / 250 * math.pi))
    return l_arm, r_arm, hip


def synth_session(out_dir: Path, subject: str, seed: int, trials: int = 2,
                  bias: float = 0.0, discard_first: bool = False) -> None:
    rng = random.Random(seed)
    _, raw0, _ = compute_frame_features(make_pose())
    calib = CalibrationResult(raw0["hip_y_px"], raw0["shoulder_width_px"], 0.0)
    sched = RecordSchedule(make_items(GAME_LABELS, trials, seed=seed), subject=subject)
    writer = dataset.RawWriter(out_dir / f"{subject}_x_frames.csv")
    ts = 0
    sched.start(ts)
    phase_start, last_phase, last_tid = 0, None, None
    discarded_once = False
    while not sched.done:
        info = sched.current(ts)
        if (info["phase"], info["trial_id"]) != (last_phase, last_tid):
            phase_start, last_phase, last_tid = ts, info["phase"], info["trial_id"]
        l_arm, r_arm, hip = _pose_for(info, ts - phase_start, rng, bias)
        feat, raw, _ = compute_frame_features(make_pose(l_arm=l_arm, r_arm=r_arm, hip_drop=hip))
        valid = feat is not None and rng.random() > 0.02   # 偶爾掉幀
        fe = calib.add_hip_rise(feat, raw) if valid else None
        info = sched.update(ts, fe)
        if info["phase"] != "done":
            row = {"subject": subject, "timestamp_ms": ts, "trial_id": info["trial_id"],
                   "target": info["target"], "phase": info["phase"],
                   "behavior": info["behavior"], "valid": int(valid)}
            if valid:
                row.update(fe)
                row.update(raw)
            writer.write(row)
        if discard_first and not discarded_once and info["phase"] == "hold":
            sched.redo_current(ts)
            discarded_once = True
        ts += FRAME_MS
    writer.close()
    dataset.write_trials(out_dir / f"{subject}_x_trials.csv", sched.trials)


_ORIG = {}


def setUpModule():
    # 縮短無動作腳本，讓測試快一點
    _ORIG["none"] = config.RECORD_NONE_SEGMENT_MS
    config.RECORD_NONE_SEGMENT_MS = 4000


def tearDownModule():
    config.RECORD_NONE_SEGMENT_MS = _ORIG["none"]


# ------------------------------------------------------------------ #

class TestRecordSchedule(unittest.TestCase):

    def test_items_balanced_no_repeat(self):
        items = make_items(GAME_LABELS, 3, seed=1)
        actions = [i["target"] for i in items if i["kind"] == "action"]
        self.assertEqual(len(actions), 30)
        self.assertTrue(all(actions.count(l) == 3 for l in GAME_LABELS))
        self.assertTrue(all(a != b for a, b in zip(actions, actions[1:])))
        nones = [i for i in items if i["kind"] == "none"]
        self.assertEqual([n["behavior"] for n in nones], [c for c, _ in config.RECORD_NONE_SCRIPT])

    def test_phase_timing(self):
        s = RecordSchedule([{"kind": "action", "target": "left_90", "behavior": ""}])
        s.start(0)
        seq = []
        for ts in range(0, 10000, 100):
            seq.append(s.update(ts)["phase"])
        # 交界那一幀仍算前一階段，所以 intro（從 ts=0 起算）多一格
        self.assertEqual(seq.count("intro") * 100, 3000 + 100)
        self.assertEqual(seq.count("prep") * 100, config.RECORD_PREP_MS)
        self.assertEqual(seq.count("hold") * 100, config.RECORD_HOLD_MS)
        self.assertTrue(s.done)
        t = s.trials[0]
        self.assertEqual(t["hold_end_ms"] - t["hold_start_ms"], config.RECORD_HOLD_MS)

    def test_measured_angle(self):
        s = RecordSchedule([{"kind": "action", "target": "right_135", "behavior": ""}])
        s.start(0)
        for ts in range(0, 10000, 50):
            s.update(ts, {"L_shoulder_angle": 10.0, "R_shoulder_angle": 130.0})
        self.assertAlmostEqual(s.trials[0]["measured_angle_mean"], 130.0)
        self.assertEqual(s.n_done, 1)

    def test_redo_requeues(self):
        items = [{"kind": "action", "target": "squat", "behavior": ""},
                 {"kind": "action", "target": "jump", "behavior": ""}]
        s = RecordSchedule(items)
        s.start(0)
        ts = 0
        while s.phase != "hold":
            ts += 50
            s.update(ts)
        self.assertTrue(s.redo_current(ts))
        self.assertEqual(s.trials[0]["discarded"], 1)
        self.assertEqual(s.phase, "prep")
        self.assertEqual(s.item["target"], "squat")
        self.assertEqual(s.trial_id, 1)
        while not s.done:
            ts += 50
            s.update(ts)
        self.assertEqual([t["target"] for t in s.trials], ["squat", "squat", "jump"])
        self.assertEqual(s.n_done, 2)

    def test_redo_in_rest_undoes_count(self):
        s = RecordSchedule([{"kind": "action", "target": "squat", "behavior": ""}])
        s.start(0)
        ts = 0
        while s.phase != "rest":
            ts += 50
            s.update(ts)
        self.assertEqual(s.n_done, 1)
        s.redo_current(ts)
        self.assertEqual(s.n_done, 0)


class TestDatasetAndModels(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.raw = Path(cls.tmp.name) / "raw"
        cls.raw.mkdir()
        for i, (subj, bias) in enumerate([("S1", -4.0), ("S2", 0.0), ("S3", 4.0)]):
            synth_session(cls.raw, subj, seed=i, bias=bias, discard_first=(subj == "S1"))
        cls.df = dataset.build_dataset(cls.raw, 500)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_labels_only_inside_hold(self):
        lab = self.df[self.df["label"] != ""]
        self.assertTrue(set(lab["phase"]) <= {"hold", "none"})
        self.assertTrue((lab["label"] == lab["target"]).all())
        self.assertEqual(set(lab["label"]), set(GAME_LABELS) | {"none"})
        # 過渡視窗（prep / rest）一律不標記
        self.assertTrue((self.df.loc[self.df["phase"].isin(["prep", "rest"]), "label"] == "").all())

    def test_discarded_trial_excluded(self):
        trials = dataset.load_trials(self.raw / "S1_x_trials.csv")
        bad = set(trials.loc[trials["discarded"] == 1, "trial_id"])
        self.assertEqual(len(bad), 1)
        s1 = self.df[(self.df["subject"] == "S1") & self.df["trial_id"].isin(bad)]
        self.assertTrue((s1["label"] == "").all())

    def test_transition_windows(self):
        t = self.df[self.df["transition"] == 1]
        self.assertGreater(len(t), 0)
        self.assertTrue(set(t["phase"]) <= {"prep", "rest"})
        self.assertTrue((t["target"] != "none").all())
        self.assertTrue((t["label"] == "").all())           # 預設不進訓練
        prep = t[t["phase"] == "prep"]
        self.assertTrue((prep["timestamp_ms"] <= prep["hold_start_ms"] - config.TRANSITION_MARGIN_MS).all())
        # 作廢試次不算過渡
        trials = dataset.load_trials(self.raw / "S1_x_trials.csv")
        bad = set(trials.loc[trials["discarded"] == 1, "trial_id"])
        s1 = t[(t["subject"] == "S1") & t["trial_id"].isin(bad)]
        self.assertEqual(len(s1), 0)
        tr = dataset.transitions(self.df)
        self.assertTrue((tr["label"] == "none").all())

    def test_training_set_variant(self):
        base = train_eval.training_set(self.df, "rf")
        tr = train_eval.training_set(self.df, "rf_tr")
        self.assertEqual(len(tr), len(base) + len(dataset.transitions(self.df)))
        no_s1 = train_eval.training_set(self.df, "rf_tr", exclude_subject="S1")
        self.assertNotIn("S1", set(no_s1["subject"]))
        self.assertEqual(train_eval.base_method("xgb_tr"), "xgb")

    def test_window_length_changes_count(self):
        df1000 = dataset.build_dataset(self.raw, 1000)
        n500 = len(dataset.labeled(self.df))
        n1000 = len(dataset.labeled(df1000))
        self.assertLess(n1000, n500)   # 視窗越長，完全落在 hold 內的視窗越少

    def test_rule_on_synthetic(self):
        lab = dataset.labeled(self.df)
        pred, prob = train_eval.predict_df("rule", None, lab)
        m = train_eval.window_metrics(lab["label"], pred)
        self.assertGreater(m["macro_f1"], 0.8, m)
        self.assertTrue((prob == 1.0).all())

    def test_bundle_roundtrip(self):
        lab = dataset.labeled(self.df)
        bundle = train_eval.fit_bundle("rf", lab, 500, 200)
        path = save_bundle(Path(self.tmp.name) / "m.joblib", bundle)
        clf = MLClassifier(path)
        self.assertEqual(clf.window_ms, 500)
        row = lab[train_eval.WINDOW_FEATURE_NAMES].iloc[0].to_dict()
        label, p = clf.predict(row)
        self.assertIn(label, clf.classes)
        self.assertTrue(0.0 <= p <= 1.0)
        batch, _ = train_eval.predict_df("rf", bundle, lab.iloc[:1])
        self.assertEqual(label, batch[0])
        self.assertEqual(len(clf.explain(row)), 4)

    def test_transition_run(self):
        out = Path(self.tmp.name) / "eval_tr"
        summary = train_eval.run(self.raw, [500], ["rule", "rf"], out, transition_none=True)
        self.assertEqual(set(summary["method"]), {"rule", "rf", "rf_tr"})
        self.assertTrue(summary["transition_false_rate"].notna().all())
        rf_tr = summary[summary["method"] == "rf_tr"].iloc[0]
        rf = summary[summary["method"] == "rf"].iloc[0]
        # 測試集相同：視窗層級指標可比；過渡視窗誤判不應變多
        self.assertEqual(rf_tr["n_windows"], rf["n_windows"])
        self.assertLessEqual(rf_tr["transition_false_rate"], rf["transition_false_rate"])
        self.assertIn("過渡實驗", (out / "report.md").read_text(encoding="utf-8"))

    def test_full_run(self):
        out = Path(self.tmp.name) / "eval"
        summary = train_eval.run(self.raw, [500], ["rule", "lr", "rf", "xgb"], out)
        self.assertEqual(set(summary["method"]), {"rule", "lr", "rf", "xgb"})
        rf = summary[summary["method"] == "rf"].iloc[0]
        self.assertGreater(rf["macro_f1"], 0.8)
        self.assertGreater(rf["trial_hit_rate"], 0.8)
        for name in ["summary.csv", "report.md", "per_class_500.csv", "per_subject_500.csv",
                     "confusion_rf_500.csv", "confusion_rf_500.png",
                     "feature_importance_500.csv", "tree_rules_500.txt"]:
            self.assertTrue((out / name).is_file(), name)


    def test_hybrid_run(self):
        out = Path(self.tmp.name) / "eval_hyb"
        summary = train_eval.run(self.raw, [500], ["rf"], out, hybrid=True, hybrid_base="rf")
        self.assertEqual(set(summary["method"]),
                         {"rule", "rf", "hyb_conf", "hyb_veto", "hyb_gate"})
        rf = summary[summary["method"] == "rf"].iloc[0]
        for m in ("hyb_conf", "hyb_veto", "hyb_gate"):
            self.assertEqual(summary[summary["method"] == m].iloc[0]["n_windows"], rf["n_windows"])
        for name in ["baseline_delta.csv", "rescue_500.csv", "per_class_delta_500.csv"]:
            self.assertTrue((out / name).is_file(), name)
        report = (out / "report.md").read_text(encoding="utf-8")
        self.assertIn("相對規則法", report)
        self.assertIn("正式方法選擇", report)


    def test_exclude_and_holdout(self):
        df = dataset.build_dataset(self.raw, 500, exclude_subjects=["S3"])
        self.assertEqual(set(df["subject"]), {"S1", "S2"})
        out = Path(self.tmp.name) / "eval_holdout"
        summary = train_eval.run(self.raw, [500], ["rule_v1", "rule", "rf", "hyb_conf_v1"], out,
                                 baseline="rule_v1", holdout=["S3"])
        self.assertEqual(set(summary["method"]), {"rule_v1", "rule", "rf", "hyb_conf_v1"})
        ps = pd.read_csv(out / "per_subject_500.csv", index_col=0)
        self.assertEqual(len(ps), 1)
        self.assertTrue(ps.index[0].startswith("S3"))
        # 只測 S3：視窗數 = S3 的有標記視窗
        n_s3 = int((dataset.labeled(self.df)["subject"] == "S3").sum())
        self.assertEqual(int(summary.iloc[0]["n_windows"]), n_s3)
        # 試次只算 S3：試次數 = S3 的動作試次數（S1、S2 沒有預測，不能算成漏判）
        loso = train_eval.run(self.raw, [500], ["rule"], Path(self.tmp.name) / "eval_loso_rule")
        self.assertLess(int(summary.iloc[0]["n_trials"]), int(loso.iloc[0]["n_trials"]))
        self.assertGreater(summary[summary["method"] == "rule"].iloc[0]["trial_hit_rate"], 0)
        # 盲測模型只用 S1、S2 訓練
        train = train_eval.training_set(self.df, "rf", exclude_subject="S3")
        self.assertNotIn("S3", set(train["subject"]))


class TestMetrics(unittest.TestCase):

    def test_adjacent(self):
        t = ["left_90", "left_90", "left_90", "right_45", "squat"]
        p = ["left_135", "left_180", "right_90", "right_45", "jump"]
        self.assertEqual(train_eval.adjacent_correct(t, p).tolist(),
                         [True, False, False, True, False])

    def test_miss_and_false(self):
        t = ["left_90", "squat", "none", "none", "none", "none"]
        p = ["left_90", "none", "none", "jump", "none", "none"]
        m = train_eval.window_metrics(t, p)
        self.assertAlmostEqual(m["miss_rate"], 0.5)
        self.assertAlmostEqual(m["false_rate"], 0.25)

    def test_sample_weights_balanced(self):
        import pandas as pd
        from sklearn.utils.class_weight import compute_sample_weight
        df = pd.DataFrame({"label": ["a"] * 6 + ["b"] * 2 + ["none"] * 4,
                           "transition": [0] * 12})
        np.testing.assert_allclose(train_eval.sample_weights(df),
                                   compute_sample_weight("balanced", df["label"]))

    def test_sample_weights_none_share(self):
        import pandas as pd
        # none：2 筆腳本 + 8 筆過渡（過渡是腳本的 4 倍）
        df = pd.DataFrame({"label": ["a"] * 5 + ["none"] * 10,
                           "transition": [0] * 5 + [0] * 2 + [1] * 8})
        w = train_eval.sample_weights(df, share=0.5)
        a, sc, tr = w[:5], w[5:7], w[7:]
        self.assertAlmostEqual(a.sum(), sc.sum() + tr.sum())    # 類別總權重相同
        self.assertAlmostEqual(sc.sum(), tr.sum())              # none 內部各半
        self.assertAlmostEqual(w.mean(), 1.0)
        self.assertGreater(sc[0], tr[0])                        # 腳本單筆權重較高
        w3 = train_eval.sample_weights(df, share=0.25)
        self.assertAlmostEqual(w3[7:].sum() / (w3[5:].sum()), 0.25)

    def test_factory(self):
        self.assertIsInstance(make_classifier("rule"), RuleClassifier)
        with self.assertRaises(FileNotFoundError):
            make_classifier("ml", "/nonexistent/model.joblib")
        with self.assertRaises(ValueError):
            make_classifier("cnn")


class TestSimulateDiscarded(unittest.TestCase):

    def test_discarded_trials_skipped(self):
        from tools.train_eval import simulate_trials
        rows = []
        for tid, disc in ((0, 0), (1, 1)):
            for k in range(6):
                rows.append({"source": "s", "trial_id": tid, "target": "left_90", "phase": "hold",
                             "valid_window": 1, "hold_start_ms": tid * 10000,
                             "timestamp_ms": tid * 10000 + k * 200, "trial_discarded": disc})
        w = pd.DataFrame(rows)
        preds = np.array(["left_90"] * 6 + ["none"] * 6, dtype=object)
        s = simulate_trials(w, preds, np.ones(12))
        self.assertEqual(s["trial_hit_rate"], 1.0)        # 作廢的試次 1 不計
        s = simulate_trials(w.drop(columns="trial_discarded"), preds, np.ones(12))
        self.assertEqual(s["trial_hit_rate"], 0.5)        # 舊資料沒有這欄 → 照舊全算


if __name__ == "__main__":
    unittest.main(verbosity=1)
