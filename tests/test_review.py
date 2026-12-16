"""test_review.py：成績回顧資料（review.py）的單元測試，用暫存資料夾裡的假 CSV。

執行：python tests/test_review.py
"""
import csv
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config
import review

_RESULT_COLS = ["player", "round_id", "prompt_idx", "target", "result", "predicted",
                "reaction_time_s", "prompt_start_ms"]


def _write_results(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=_RESULT_COLS)
        w.writeheader()
        w.writerows(rows)


def _round(player: str, round_id: int, outcomes: str, t0: int = 10_000) -> list[dict]:
    """outcomes：每題一個字元，c＝正確、t＝逾時。題目間隔 6 秒。"""
    rows = []
    for i, o in enumerate(outcomes):
        ok = o == "c"
        rows.append({
            "player": player, "round_id": round_id, "prompt_idx": i,
            "target": ["left_45", "squat"][i % 2],
            "result": "correct" if ok else "timeout",
            "predicted": ["left_45", "squat"][i % 2] if ok else ("none" if i % 3 else "jump"),
            "reaction_time_s": "2.000" if ok else "",
            "prompt_start_ms": t0 + i * 6000,
        })
    return rows


class TestGrade(unittest.TestCase):
    def test_thresholds(self):
        self.assertEqual(review.grade(20, 20), "S")
        self.assertEqual(review.grade(19, 20), "S")
        self.assertEqual(review.grade(18, 20), "A")
        self.assertEqual(review.grade(16, 20), "A")
        self.assertEqual(review.grade(15, 20), "B")
        self.assertEqual(review.grade(12, 20), "B")
        self.assertEqual(review.grade(11, 20), "C")
        self.assertEqual(review.grade(0, 0), "C")

    def test_scaled_for_partial_round(self):
        self.assertEqual(review.grade(10, 10), "S")    # 中途離開的局依比例換算
        self.assertEqual(review.grade(5, 10), "C")


class TestSessions(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_split_rounds_and_stats(self):
        rows = _round("S1", 1, "c" * 17 + "ttt") + _round("S1", 2, "c" * 10 + "t" * 10, t0=200_000)
        _write_results(self.dir / "game_results_20261216_105800.csv", rows)
        sessions = review.list_sessions(self.dir, sort="date")
        self.assertEqual(len(sessions), 2)
        r2, r1 = sessions                       # 同一檔：round 2 比較新
        self.assertEqual((r1.round_id, r1.score, r1.total, r1.misses), (1, 17, 20, 3))
        self.assertEqual(r1.grade, "A")
        self.assertAlmostEqual(r1.avg_reaction_s, 2.0)
        self.assertEqual(r2.score, 10)
        self.assertEqual(r1.player, "S1")
        self.assertEqual(r1.started_at.year, 2026)
        self.assertFalse(r1.has_video)
        self.assertEqual(review.prompt_video_frames(r1), [])

    def test_per_label_and_errors(self):
        _write_results(self.dir / "game_results_20261216_105800.csv", _round("S1", 1, "ctct"))
        s = review.list_sessions(self.dir)[0]
        self.assertEqual(s.per_label(), {"left_45": [True, True], "squat": [False, False]})
        self.assertEqual(s.errors(), {"none": 1, "jump": 1})

    def test_sort_by_score_then_newest(self):
        _write_results(self.dir / "game_results_20261214_100000.csv", _round("A", 1, "c" * 15 + "t" * 5))
        _write_results(self.dir / "game_results_20261215_100000.csv", _round("B", 1, "c" * 18 + "t" * 2))
        _write_results(self.dir / "game_results_20261216_100000.csv", _round("C", 1, "c" * 15 + "t" * 5))
        by_score = review.list_sessions(self.dir)
        self.assertEqual([s.player for s in by_score], ["B", "C", "A"])
        by_date = review.list_sessions(self.dir, sort="date")
        self.assertEqual([s.player for s in by_date], ["C", "B", "A"])
        self.assertEqual(review.high_score(by_score), 18)

    def test_empty_and_header_only(self):
        self.assertEqual(review.list_sessions(self.dir), [])
        _write_results(self.dir / "game_results_20261216_100000.csv", [])
        self.assertEqual(review.list_sessions(self.dir), [])


class TestVideoFrames(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        stamp = "20261216_105800"
        _write_results(self.dir / f"game_results_{stamp}.csv", _round("S1", 1, "ct", t0=10_000))
        # 逐幀：校正前沒有影片幀；之後每 100 ms 一幀、影片 10 fps → 幀號 = (ts - 5000) / 100
        with (self.dir / f"frame_features_{stamp}.csv").open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["timestamp_ms", "video_frame"])
            w.writeheader()
            w.writerow({"timestamp_ms": 4000, "video_frame": ""})
            for ts in range(5000, 30_000, 100):
                w.writerow({"timestamp_ms": ts, "video_frame": (ts - 5000) // 100})
        (self.dir / f"game_video_{stamp}.mp4").write_bytes(b"\0")

    def tearDown(self):
        self.tmp.cleanup()

    def test_ts_to_frame_nearest(self):
        ts, vf = [0, 100, 200], [0, 1, 2]
        self.assertEqual(review.ts_to_frame(-50, ts, vf), 0)
        self.assertEqual(review.ts_to_frame(140, ts, vf), 1)
        self.assertEqual(review.ts_to_frame(160, ts, vf), 2)
        self.assertEqual(review.ts_to_frame(999, ts, vf), 2)
        self.assertIsNone(review.ts_to_frame(5, [], []))

    def test_prompt_spans(self):
        s = review.list_sessions(self.dir)[0]
        self.assertTrue(s.has_video)
        spans = review.prompt_video_frames(s)
        self.assertEqual(len(spans), 2)
        # 第 1 題：10000 ms 開始，2 秒答對 + 回饋 → 結束 13000 ms（< 第 2 題 16000 ms）
        self.assertEqual(spans[0], (50, 50 + int((2000 + config.GAME_FEEDBACK_MS) / 100)))
        # 第 2 題逾時：作答上限 + 回饋
        self.assertEqual(spans[1][0], 110)
        self.assertEqual(spans[1][1], 110 + int((config.GAME_PROMPT_MS + config.GAME_FEEDBACK_MS) / 100))


if __name__ == "__main__":
    unittest.main(verbosity=2)
