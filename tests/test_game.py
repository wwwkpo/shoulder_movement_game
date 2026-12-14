"""test_game.py：Game 狀態機的單元測試（不需鏡頭）。

用假的 judge 事件序列驅動狀態機，驗證：
  - 題目序列平衡且不連續重複
  - 正確答案 → FEEDBACK → WAIT_NEUTRAL → 下一題
  - 逾時 → FEEDBACK → WAIT_NEUTRAL → 下一題
  - 途經其他角度（非目標類別）不判錯
  - WAIT_NEUTRAL 逾時自動推進
  - 換題時呼叫 judge.reset()
  - 完整 20 題後進入 RESULT

執行：python tests/test_game.py
"""
import sys
import unittest
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config
from game import Game, GameState, GAME_LABELS, generate_prompts


# ------------------------------------------------------------------ #
# 假 Judge：只記錄 reset() 被呼叫幾次

class _FakeJudge:
    def __init__(self):
        self.reset_count = 0

    def reset(self):
        self.reset_count += 1


def _make_game(seed=42):
    """建立一個已 start() 的 Game，使用固定 seed（可重現）。"""
    judge = _FakeJudge()
    game = Game(judge, seed=seed)
    game.start(ts_ms=0)
    return game, judge


def _skip_countdown(game, ts_start=0):
    """快進過 COUNTDOWN，回傳進入第一個 PROMPT 的 ts。"""
    t = ts_start + config.GAME_COUNTDOWN_MS
    game.update(t, None)
    return t


# ------------------------------------------------------------------ #

class TestPromptSequence(unittest.TestCase):

    def test_twenty_prompts(self):
        """題目共 20 題。"""
        game, _ = _make_game()
        self.assertEqual(len(game.prompts), 20)

    def test_balanced_distribution(self):
        """10 個類別各出 2 次。"""
        game, _ = _make_game()
        c = Counter(game.prompts)
        self.assertEqual(set(c.keys()), set(GAME_LABELS))
        self.assertTrue(all(v == 2 for v in c.values()))

    def test_no_consecutive_repeats(self):
        """不連續出現同一類別。"""
        game, _ = _make_game()
        prompts = game.prompts
        for i in range(1, len(prompts)):
            self.assertNotEqual(prompts[i], prompts[i - 1],
                                f"第 {i} 題與第 {i-1} 題相同：{prompts[i]}")

    def test_different_seeds_different_order(self):
        """不同 seed 產生不同順序（同時驗證 seed 有作用）。"""
        p1 = generate_prompts(seed=1)
        p2 = generate_prompts(seed=2)
        self.assertNotEqual(p1, p2)


# ------------------------------------------------------------------ #

class TestStateMachine(unittest.TestCase):

    def setUp(self):
        """備份可能在測試中被修改的 config 值。"""
        self._orig = {k: getattr(config, k) for k in [
            "GAME_COUNTDOWN_MS", "GAME_PROMPT_MS",
            "GAME_FEEDBACK_MS", "GAME_WAIT_NEUTRAL_MS",
        ]}

    def tearDown(self):
        for k, v in self._orig.items():
            setattr(config, k, v)

    def test_initial_state_is_countdown(self):
        """遊戲開始時狀態為 COUNTDOWN。"""
        game, _ = _make_game()
        snap = game.update(ts_ms=0, confirmed_label=None)
        self.assertEqual(snap["state"], GameState.COUNTDOWN)

    def test_countdown_transitions_to_prompt(self):
        """COUNTDOWN 結束後進入 PROMPT。"""
        game, _ = _make_game()
        snap = game.update(config.GAME_COUNTDOWN_MS, None)
        self.assertEqual(snap["state"], GameState.PROMPT)

    def test_correct_answer_scores_and_feedbacks(self):
        """正確答案 → score+1，進入 FEEDBACK。"""
        game, _ = _make_game()
        t = _skip_countdown(game)
        target = game.prompts[0]
        snap = game.update(t + 100, target)
        self.assertEqual(snap["state"], GameState.FEEDBACK)
        self.assertEqual(snap["score"], 1)
        self.assertEqual(snap["last_result"], "correct")

    def test_timeout_gives_zero_score(self):
        """逾時 → score 不增加，進入 FEEDBACK。"""
        game, _ = _make_game()
        t = _skip_countdown(game)
        snap = game.update(t + config.GAME_PROMPT_MS, None)
        self.assertEqual(snap["state"], GameState.FEEDBACK)
        self.assertEqual(snap["score"], 0)
        self.assertEqual(snap["last_result"], "timeout")

    def test_intermediate_angle_not_wrong(self):
        """途中確認非目標類別不結束該題（不算錯）。"""
        game, _ = _make_game()
        t = _skip_countdown(game)
        target = game.prompts[0]
        # 選一個不同的非 none 標籤
        wrong = next(l for l in GAME_LABELS if l != target)
        snap = game.update(t + 100, wrong)
        self.assertEqual(snap["state"], GameState.PROMPT,
                         "途中非目標確認不應結束 PROMPT")
        self.assertEqual(snap["score"], 0)

    def test_feedback_leads_to_wait_neutral(self):
        """FEEDBACK 結束後進入 WAIT_NEUTRAL。"""
        game, _ = _make_game()
        t = _skip_countdown(game)
        target = game.prompts[0]
        t += 100
        game.update(t, target)                        # → FEEDBACK
        t += config.GAME_FEEDBACK_MS
        snap = game.update(t, None)                   # → WAIT_NEUTRAL
        self.assertEqual(snap["state"], GameState.WAIT_NEUTRAL)

    def test_wait_neutral_exits_on_none(self):
        """WAIT_NEUTRAL 收到 'none' 後推進到下一題。"""
        game, _ = _make_game()
        t = _skip_countdown(game)
        target = game.prompts[0]
        t += 100; game.update(t, target)
        t += config.GAME_FEEDBACK_MS; game.update(t, None)
        # 在 WAIT_NEUTRAL 餵 none
        t += 10
        snap = game.update(t, "none")
        self.assertEqual(snap["state"], GameState.PROMPT)
        self.assertEqual(snap["prompt_idx"], 1)

    def test_wait_neutral_timeout_advances(self):
        """WAIT_NEUTRAL 逾時後也推進到下一題。"""
        game, _ = _make_game()
        t = _skip_countdown(game)
        target = game.prompts[0]
        t += 100; game.update(t, target)
        t += config.GAME_FEEDBACK_MS; game.update(t, None)
        t += config.GAME_WAIT_NEUTRAL_MS
        snap = game.update(t, None)
        self.assertEqual(snap["state"], GameState.PROMPT)
        self.assertEqual(snap["prompt_idx"], 1)

    def test_judge_reset_called_on_advance(self):
        """換題時（WAIT_NEUTRAL → PROMPT）呼叫 judge.reset()。"""
        game, judge = _make_game()
        t = _skip_countdown(game)
        target = game.prompts[0]
        t += 100; game.update(t, target)
        t += config.GAME_FEEDBACK_MS; game.update(t, None)
        t += 10; game.update(t, "none")   # 換題
        self.assertGreaterEqual(judge.reset_count, 1)

    def test_reaction_time_recorded(self):
        """正確答案的 reaction_time_ms = confirm_ts - prompt_start_ts。"""
        game, _ = _make_game()
        t = _skip_countdown(game)
        target = game.prompts[0]
        offset = 750
        snap = game.update(t + offset, target)
        result = snap["results"][0]
        self.assertEqual(result["result"], "correct")
        self.assertEqual(result["reaction_time_ms"], offset)

    def test_full_game_reaches_result(self):
        """完整 20 題全部答對後進入 RESULT，score=20。"""
        game, _ = _make_game()
        t = _skip_countdown(game)
        for i in range(len(game.prompts)):
            t += 100
            game.update(t, game.prompts[i])          # 答對 → FEEDBACK
            t += config.GAME_FEEDBACK_MS
            game.update(t, None)                     # → WAIT_NEUTRAL
            t += 10
            game.update(t, "none")                   # → 下一題或 RESULT
        snap = game.update(t + 1, None)
        self.assertEqual(snap["state"], GameState.RESULT)
        self.assertTrue(snap["done"])
        self.assertEqual(snap["score"], 20)


class TestGameLoggerFrames(unittest.TestCase):
    def test_frame_csv(self):
        """--log 時逐幀 CSV 一起寫出，缺的欄位留空。"""
        import csv, tempfile
        from logger import FRAME_COLS, GameLogger
        old = config.OUTPUT_DIR
        with tempfile.TemporaryDirectory() as d:
            config.OUTPUT_DIR = Path(d)
            try:
                lg = GameLogger("T")
                lg.log_frame({"timestamp_ms": 0, "target": "left_180", "valid": 1,
                              "L_shoulder_angle": 170.0, "video_frame": 0})
                lg.log_frame({"timestamp_ms": 33, "valid": 0})
                lg.close()
                with lg.frame_path.open(encoding="utf-8-sig") as f:
                    rows = list(csv.DictReader(f))
            finally:
                config.OUTPUT_DIR = old
        self.assertEqual(list(rows[0].keys()), FRAME_COLS)
        self.assertEqual(rows[0]["L_shoulder_angle"], "170.0")
        self.assertEqual(rows[1]["L_shoulder_angle"], "")


if __name__ == "__main__":
    unittest.main(verbosity=2)
