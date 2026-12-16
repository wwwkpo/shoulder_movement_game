"""test_menu.py：選單設定、按鍵轉換、選單狀態機（不開視窗、不開鏡頭）。

執行：python tests/test_menu.py
"""
import csv
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config
import menu_settings
import menu_ui
from app import MenuApp, norm_key
from menu_settings import Settings


class TestSettings(unittest.TestCase):
    def test_to_args_matches_cli_fields(self):
        args = Settings(player="s1", classifier="hybrid", log=True, save_video=True).to_args("game")
        self.assertEqual(args.mode, "game")
        self.assertEqual(args.player, "S1")
        self.assertEqual(args.classifier, "hybrid")
        self.assertTrue(args.log and args.save_video and args.embedded)
        self.assertIsNone(args.video)
        self.assertIsNone(args.model)
        for name in ("skip_framing_check", "mirror"):
            self.assertTrue(hasattr(args, name))

    def test_save_video_needs_log(self):
        args = Settings(log=False, save_video=True).to_args("game")
        self.assertFalse(args.save_video)

    def test_clean_player(self):
        self.assertEqual(menu_settings.clean_player("ab-12 玩家xyz"), "AB12")
        self.assertEqual(menu_settings.clean_player(""), "")

    def test_invalid_classifier_falls_back(self):
        self.assertEqual(Settings(classifier="nope").normalized().classifier, config.CLASSIFIER)

    def test_cli_command(self):
        cmd = Settings(player="S1", classifier="hybrid", log=True, save_video=True).cli_command("game")
        self.assertTrue(cmd.startswith("python main.py --mode game"))
        for part in ("--classifier hybrid", "--player S1", "--log", "--save-video"):
            self.assertIn(part, cmd)
        viewer = Settings(player="S1", log=False).cli_command("viewer")
        self.assertEqual(viewer, "python main.py --mode viewer")

    def test_save_load_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "sub" / "settings.json"
            menu_settings.save(Settings(player="S2", classifier="ml", mirror=False), path)
            s = menu_settings.load(path)
            self.assertEqual((s.player, s.classifier, s.mirror), ("S2", "ml", False))
            path.write_text("{broken", encoding="utf-8")
            self.assertEqual(menu_settings.load(path), Settings())


class TestKeys(unittest.TestCase):
    def test_arrows_all_platforms(self):
        for code in (63232, 2490368, 65362):
            self.assertEqual(norm_key(code), "up")
        for code in (63235, 2555904, 65363):
            self.assertEqual(norm_key(code), "right")

    def test_specials_and_chars(self):
        self.assertEqual(norm_key(13), "enter")
        self.assertEqual(norm_key(27), "esc")
        self.assertEqual(norm_key(9), "tab")
        self.assertEqual(norm_key(127), "backspace")
        self.assertEqual(norm_key(ord("A")), "a")
        self.assertIsNone(norm_key(-1))


class TestHits(unittest.TestCase):
    def test_topmost_wins(self):
        h = menu_ui.Hits()
        h.add(0, 0, 100, 100, ("a", 0))
        h.add(50, 50, 80, 80, ("b", 1))
        self.assertEqual(h.at(60, 60), ("b", 1))
        self.assertEqual(h.at(10, 10), ("a", 0))
        self.assertIsNone(h.at(200, 200))

    def test_title_items_are_clickable(self):
        frame = np.zeros((720, 1280, 3), np.uint8)
        h = menu_ui.Hits()
        menu_ui.draw_title(frame, h, sel=0, player="S1", hi_score=0, rounds=0,
                           classifier="rule", cli="python main.py")
        titles = [a for *_, a in h.items if a[0] == "title"]
        self.assertEqual(len(titles), len(menu_ui.TITLE_ITEMS))


class TestMenuApp(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        self._saved = (config.OUTPUT_DIR, config.SETTINGS_PATH)
        config.OUTPUT_DIR = d / "outputs"
        config.OUTPUT_DIR.mkdir()
        config.SETTINGS_PATH = d / "settings.json"
        self.calls = []

    def tearDown(self):
        config.OUTPUT_DIR, config.SETTINGS_PATH = self._saved
        self.tmp.cleanup()

    def _fake_game(self, args):
        self.calls.append(args)
        with (config.OUTPUT_DIR / "game_results_20261216_120000.csv").open("w", encoding="utf-8-sig",
                                                                            newline="") as f:
            w = csv.writer(f)
            w.writerow(["player", "round_id", "prompt_idx", "target", "result", "predicted",
                        "reaction_time_s", "prompt_start_ms"])
            w.writerow([args.player, 1, 0, "squat", "correct", "squat", "2.0", 1000])

    def test_start_game_then_show_result(self):
        app = MenuApp(runners={"game": self._fake_game})
        app.settings.player = "S9"
        app.handle_key("enter")                 # 第一項＝開始遊戲
        self.assertEqual(len(self.calls), 1)
        self.assertTrue(self.calls[0].embedded)
        self.assertEqual(app.screen, "result")
        self.assertEqual(app.session.player, "S9")
        app.handle_key("esc")
        self.assertEqual(app.screen, "ranking")
        self.assertEqual(len(app.sessions), 1)

    def test_runner_error_shows_toast(self):
        def broken(_args):
            raise RuntimeError("Cannot open camera 0")
        app = MenuApp(runners={"classify": broken})
        app.handle_key("2")
        self.assertEqual(app.screen, "title")
        self.assertIn("Cannot open camera 0", app.toast[0])

    def test_config_name_entry_and_toggles(self):
        app = MenuApp()
        app.handle_key("5")                     # 選擇玩家與設定
        self.assertEqual(app.screen, "config")
        for k in ("s", "2"):
            app.handle_key(k)
        self.assertEqual(app.settings.player, "S2")
        app.handle_key("backspace")
        self.assertEqual(app.settings.player, "S")
        app.handle_key("tab")                   # → 分類器
        before = app.settings.classifier
        app.handle_key("right")
        self.assertNotEqual(app.settings.classifier, before)
        app.handle_key("down")                  # → 記錄成績
        app.handle_key("enter")
        self.assertFalse(app.settings.log)
        self.assertFalse(app.settings.save_video)   # 關記錄＝錄影也關
        app.handle_key("esc")
        self.assertEqual(app.screen, "title")
        self.assertEqual(menu_settings.load().player, "S")

    def test_title_navigation_wraps_and_quits(self):
        app = MenuApp()
        app.handle_key("up")
        self.assertEqual(app.title_sel, len(menu_ui.TITLE_ITEMS) - 1)
        app.handle_key("enter")                 # 最後一項＝離開
        self.assertFalse(app.running)


if __name__ == "__main__":
    unittest.main(verbosity=2)
