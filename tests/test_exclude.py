"""事後排除試次（tools/exclude.py、dataset.load_trials 套用 *_excluded.csv）。

執行：python tests/test_exclude.py
"""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.dataset import (  # noqa: E402
    excluded_path, load_excluded, load_trials, session_stem, write_trials,
)
from tools.exclude import main, trial_files, update  # noqa: E402

TRIALS = [
    {"subject": "S1", "trial_id": 0, "target": "left_135", "discarded": 0},
    {"subject": "S1", "trial_id": 1, "target": "left_90", "discarded": 0},
    {"subject": "S1", "trial_id": 2, "target": "right_180", "discarded": 0},
    {"subject": "S1", "trial_id": 3, "target": "right_180", "discarded": 1},   # 錄製時已作廢
]


class TestExclude(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.trials = self.dir / "S1_20260101_000000_trials.csv"
        write_trials(self.trials, TRIALS)
        write_trials(self.dir / "S2_20260101_000000_trials.csv",
                     [{**t, "subject": "S2"} for t in TRIALS])

    def tearDown(self):
        self.tmp.cleanup()

    def test_session_stem(self):
        for name in ("S1_x_frames.csv", "S1_x_trials.orig.csv", "S1_x_video.mp4", "S1_x_excluded.csv"):
            self.assertEqual(session_stem(name), "S1_x")

    def test_exclude_and_restore(self):
        n, total = update(self.trials, labels=["left_135", "right_180"], reason="站太近")
        self.assertEqual((n, total), (2, 2))            # trial 3 已作廢，不重複記
        t = load_trials(self.trials)
        self.assertEqual(t.set_index("trial_id")["discarded"].to_dict(), {0: 1, 1: 0, 2: 1, 3: 1})
        self.assertEqual(int(t["excluded"].sum()), 2)
        raw = load_trials(self.trials, apply_excluded=False)   # 原始 CSV 不變
        self.assertEqual(int(raw["discarded"].sum()), 1)
        self.assertEqual(update(self.trials, labels=["left_135"])[0], 0)   # 重複排除不會重複記
        self.assertEqual(set(load_excluded(self.trials)["reason"]), {"站太近"})

        n, total = update(self.trials, labels=["left_135"], restore=True)
        self.assertEqual((n, total), (1, 1))
        update(self.trials, labels=["right_180"], restore=True)
        self.assertFalse(excluded_path(self.trials).exists())   # 全部還原 → 刪掉紀錄檔

    def test_cli_subject_filter(self):
        self.assertEqual([p.name for p in trial_files(self.dir, subject="S1")], [self.trials.name])
        main(["--data", str(self.dir), "--subject", "S1", "--trials", "1"])
        self.assertEqual(list(load_excluded(self.trials)["trial_id"]), [1])
        self.assertFalse(excluded_path(self.dir / "S2_20260101_000000_trials.csv").exists())
        with self.assertRaises(SystemExit):        # 沒指定受試者 / session → 拒絕
            main(["--data", str(self.dir), "--labels", "left_90"])


if __name__ == "__main__":
    unittest.main(verbosity=1)
