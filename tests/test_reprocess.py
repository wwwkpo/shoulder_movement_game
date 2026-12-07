"""tools/reprocess.py：舊檔自動對齊、重算特徵與試次統計（不需要影片 / 模型檔）。

執行：python tests/test_reprocess.py
"""
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pose import L_ANKLE, L_WRIST, R_ANKLE  # noqa: E402
from tests.test_features import make_pose  # noqa: E402
from tools.reprocess import (  # noqa: E402
    align_offset, hip_y_series, recompute_rows, recompute_trials, tail_error,
)

W, H = 1280, 720


def session(n_intro=45, n_prep=20, n_hold=30, dt=67):
    """intro → 一個 left_180 試次（prep / hold）的逐幀標記與對應骨架。"""
    rows, lms = [], []
    phases = ["intro"] * n_intro + ["prep"] * n_prep + ["hold"] * n_hold
    for i, ph in enumerate(phases):
        tid, target = (-1, "") if ph == "intro" else (0, "left_180")
        rows.append({"subject": "S9", "timestamp_ms": 1000 + i * dt, "trial_id": tid,
                     "target": target, "phase": ph, "behavior": "", "valid": 0,
                     "video_frame": i})
        lm = make_pose(l_arm=180 if ph == "hold" else 10)
        lm[[L_ANKLE, R_ANKLE], 1] = 900          # 腳踝出畫面下緣（舊規則整幀無效）
        if ph == "hold":
            lm[L_WRIST, 1] = -100                # 180° 時手腕遠在上緣外
        lms.append(lm)
    return pd.DataFrame(rows), lms


class TestAlign(unittest.TestCase):

    def test_align_offset(self):
        rng = np.random.default_rng(0)
        new = 400 + np.cumsum(rng.normal(0, 3, 600))      # 重跑的每幀髖部高度
        old = new[37:37 + 500] + rng.normal(0, 0.5, 500)  # CSV 從第 37 幀開始
        old[::4] = np.nan                                 # 舊規則的無效幀
        off, err = align_offset(old, new, max_offset=100)
        self.assertEqual(off, 37)
        self.assertLess(err, 1.0)
        self.assertLess(tail_error(old, new, off), 1.0)
        self.assertGreater(tail_error(old, new, off + 5), 3.0)

    def test_hip_y_series(self):
        s = hip_y_series([make_pose(), None])
        self.assertAlmostEqual(s[0], 500.0)
        self.assertTrue(math.isnan(s[1]))


class TestRecompute(unittest.TestCase):

    def test_rows_valid_with_optional_points_out(self):
        frames, lms = session()
        rows = recompute_rows(frames, lms, (W, H))
        self.assertEqual(len(rows), len(frames))
        self.assertTrue(all(r["valid"] == 1 for r in rows))
        hold = [r for r in rows if r["phase"] == "hold"]
        self.assertTrue(all(math.isnan(r["L_elbow_angle"]) for r in hold))
        self.assertTrue(all(abs(r["L_shoulder_angle"] - 180) < 1 for r in hold))
        self.assertTrue(all(abs(r["hip_rise"]) < 1e-6 for r in rows))   # 基準 = intro 站姿
        self.assertIn("L_wrist", hold[0]["out_of_frame"])
        self.assertEqual(rows[5]["video_frame"], 5)

    def test_trials(self):
        frames, lms = session()
        rows = recompute_rows(frames, lms, (W, H))
        trials = pd.DataFrame([{"subject": "S9", "trial_id": 0, "target": "left_180",
                                "behavior": "", "discarded": 0, "hold_frames": 3,
                                "measured_angle_mean": 40.0}])
        t = recompute_trials(trials, rows).iloc[0]
        self.assertEqual(t["hold_frames"], 30)
        self.assertAlmostEqual(t["measured_angle_mean"], 180.0, delta=1)

    def test_no_standing_frames(self):
        frames, lms = session()
        with self.assertRaises(ValueError):
            recompute_rows(frames, [None] * len(lms), (W, H))


if __name__ == "__main__":
    unittest.main(verbosity=1)
