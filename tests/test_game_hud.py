"""test_game_hud.py：遊戲字卡（game_hud.py）——每個狀態都畫得出來、中間淨空區不被字卡蓋到。

執行：python tests/test_game_hud.py
"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import game_hud
from game import GameState

_RESULTS = [
    {"prompt_idx": 0, "target": "left_45", "result": "correct", "predicted": "left_45",
     "reaction_time_ms": 1730, "prompt_start_ms": 0},
    {"prompt_idx": 1, "target": "squat", "result": "timeout", "predicted": "none",
     "reaction_time_ms": None, "prompt_start_ms": 6000},
]


def _snap(state, target=None, time_left_ms=2500, results=()):
    results = list(results)
    return {"state": state, "target": target, "prompt_idx": len(results), "n_prompts": 20,
            "time_left_ms": time_left_ms, "score": sum(r["result"] == "correct" for r in results),
            "results": results, "done": state == GameState.RESULT}


def _frame(value=77):
    return np.full((720, 1280, 3), value, np.uint8)


class TestHelpers(unittest.TestCase):
    def test_kind(self):
        self.assertEqual(game_hud._kind("left_135"), ("arm", 135.0, "left"))
        self.assertEqual(game_hud._kind("squat"), ("squat", None, None))
        self.assertEqual(game_hud._kind(None), ("stand", None, None))

    def test_screen_side_follows_mirror(self):
        # 鏡像時玩家的左手出現在畫面左邊；不鏡像時在右邊
        self.assertEqual(game_hud._screen_side("left", True), "l")
        self.assertEqual(game_hud._screen_side("left", False), "r")
        self.assertEqual(game_hud._screen_side("right", True), "r")

    def test_arm_direction(self):
        dx, dy = game_hud._arm_dir(90, "l")
        self.assertAlmostEqual(dx, -1)
        self.assertAlmostEqual(dy, 0, places=6)
        dx, dy = game_hud._arm_dir(180, "r")
        self.assertAlmostEqual(dy, -1)

    def test_split_name(self):
        self.assertEqual(game_hud._split_name("左手 135°"), ["左手", "135°"])
        self.assertEqual(game_hud._split_name("蹲下"), ["蹲下"])


class TestDraw(unittest.TestCase):
    CASES = [
        _snap(GameState.COUNTDOWN, time_left_ms=2400),
        _snap(GameState.PROMPT, "left_135", 2600, _RESULTS),
        _snap(GameState.PROMPT, "squat", 900, _RESULTS),          # 最後 1.5 秒
        _snap(GameState.PROMPT, "jump", 3000, _RESULTS),
        _snap(GameState.FEEDBACK, None, 0, _RESULTS[:1]),          # 答對
        _snap(GameState.FEEDBACK, None, 0, _RESULTS),              # 逾時
        _snap(GameState.WAIT_NEUTRAL, None, 0, _RESULTS),
    ]

    def test_all_states_draw_and_keep_center_clear(self):
        x0, y0, x1, y1 = game_hud.ZONE
        # 取景框的角之內再縮一點：中間這塊不能被任何字卡畫到
        inner = (slice(y0 + 60, y1 - 60), slice(x0 + 60, x1 - 60))
        for snap in self.CASES:
            for features in (None, {"L_shoulder_angle": 120.0, "R_shoulder_angle": 15.0}):
                with self.subTest(state=snap["state"], target=snap["target"], features=features):
                    f = _frame()
                    game_hud.draw_game_hud(f, snap, "OK", 30.0, None, True, features)
                    self.assertFalse((f == 77).all(), "什麼都沒畫")
                    self.assertTrue((f[inner] == 77).all(), "中間淨空區被字卡蓋到")

    def test_tracking_lost_banner_stays_in_top_bar(self):
        f = _frame()
        game_hud.draw_game_hud(f, self.CASES[1], "No person detected", 30.0, None, True, None)
        self.assertFalse((f[6:66, 330:950] == 77).all(), "頂列沒有警告")
        x0, y0, x1, y1 = game_hud.ZONE
        self.assertTrue((f[y0 + 60:y1 - 60, x0 + 60:x1 - 60] == 77).all())

    def test_other_frame_size(self):
        f = np.full((480, 640, 3), 77, np.uint8)        # 低解析度鏡頭也能畫
        game_hud.draw_game_hud(f, self.CASES[1], "OK", 30.0, None, False, None)
        self.assertFalse((f == 77).all())

    def test_round_result(self):
        f = _frame()
        game_hud.draw_round_result(f, _RESULTS, player="S1", round_id=2, embedded=True)
        self.assertFalse((f == 77).any(axis=2).all())



class TestRoundResultControls(unittest.TestCase):
    def test_result_action_keys(self):
        act = game_hud.result_action
        self.assertEqual(act("r", 1, True), (0, "retry"))
        self.assertEqual(act("b", 0, True), (1, "menu"))
        self.assertEqual(act("b", 0, False), (0, None))        # 終端機啟動沒有「回選單」
        self.assertEqual(act("enter", 0, True), (0, "retry"))
        self.assertEqual(act("enter", 1, True), (1, "menu"))
        self.assertEqual(act("space", 1, False), (1, "quit"))
        self.assertEqual(act("down", 0, True), (1, None))
        self.assertEqual(act("down", 1, True), (0, None))       # 循環
        self.assertEqual(act("esc", 0, True), (0, "quit"))
        self.assertEqual(act(None, 1, True), (1, None))

    def test_uppercase_keys_normalized(self):
        from app import norm_key
        self.assertEqual(game_hud.result_action(norm_key(ord("R")), 1, True), (0, "retry"))
        self.assertEqual(game_hud.result_action(norm_key(ord("B")), 0, True), (1, "menu"))
        self.assertEqual(game_hud.result_action(norm_key(13), 1, True), (1, "menu"))

    def _hits(self, selected=0, frame=None):
        f = _frame() if frame is None else frame
        return f, game_hud.draw_round_result(f, _RESULTS, player="S1", embedded=True, selected=selected)

    def test_cards_are_clickable(self):
        _, hits = self._hits()
        keys = [a for *_, a in hits.items if isinstance(a, tuple) and a[0] == "key"]
        self.assertEqual(keys, [("key", 0), ("key", 1)])
        for i, (x0, y0, x1, y1, _a) in enumerate(hits.items):
            self.assertEqual(hits.at((x0 + x1) // 2, (y0 + y1) // 2), ("key", i))

    def test_selected_card_is_highlighted(self):
        f0, hits = self._hits(0)
        f1, _ = self._hits(1)
        (ax0, ay0, ax1, ay1, _), (bx0, by0, bx1, by1, _) = hits.items
        self.assertFalse((f0[ay0:ay1, ax0:ax1] == f1[ay0:ay1, ax0:ax1]).all())
        self.assertFalse((f0[by0:by1, bx0:bx1] == f1[by0:by1, bx0:bx1]).all())

    def test_cache_reuses_image(self):
        import menu_ui
        orig = menu_ui.blink
        menu_ui.blink = lambda *a, **k: True          # 固定閃爍相位
        try:
            game_hud._round_cache["key"] = None
            f1, h1 = self._hits(1)
            f2, h2 = self._hits(1)
            self.assertIs(h1, h2)                     # 第二次直接用快取
            self.assertTrue((f1 == f2).all())
            _, h3 = self._hits(0)
            self.assertIsNot(h1, h3)                  # 換選取要重畫
        finally:
            menu_ui.blink = orig

if __name__ == "__main__":
    unittest.main(verbosity=2)
