"""街機風主選單：標題 → 遊戲 / 練習 / 除錯 / 排行與回顧 / 設定，全部在同一個 OpenCV 視窗。

    python main.py                 # 開選單（預設）
    python main.py --mode review   # 直接開排行與回顧

選好模式後用設定組出和終端機參數相同的 Namespace，呼叫 main.run_game / run_classify /
run_viewer（embedded=True：結束後不關視窗、回到選單）。
"""
import time

import cv2
import numpy as np

import config
import menu_settings
import menu_ui
import review

CANVAS = (1280, 720)

# cv2.waitKeyEx 的方向鍵代碼（macOS Cocoa / Windows / Linux GTK）
_ARROWS = {
    63232: "up", 63233: "down", 63234: "left", 63235: "right",
    2490368: "up", 2621440: "down", 2424832: "left", 2555904: "right",
    65362: "up", 65364: "down", 65361: "left", 65363: "right",
}


def norm_key(code: int) -> str | None:
    """把 waitKeyEx 的代碼轉成名稱：up/down/left/right/enter/esc/tab/backspace/space 或單一字元。"""
    if code is None or code < 0:
        return None
    if code in _ARROWS:
        return _ARROWS[code]
    low = code & 0xFF
    if low in (13, 10):
        return "enter"
    if low == 27:
        return "esc"
    if low == 9:
        return "tab"
    if low in (8, 127):
        return "backspace"
    if low == 32:
        return "space"
    if 33 <= low < 127:
        return chr(low).lower()
    return None


class MenuApp:
    def __init__(self, start: str = "title", runners: dict | None = None):
        self.settings = menu_settings.load()
        self.screen = start            # title / config / ranking / result / replay
        self.title_sel = 0
        self.cfg_focus = 0
        self.cfg_slot = 0
        self.rank_sel = 0
        self.rank_scroll = 0
        self.sort = "score"
        self.sessions: list[review.Session] = []
        self.session: review.Session | None = None
        self.player = None             # ReplayPlayer
        self.toast: tuple[str, float] | None = None
        self.hits = menu_ui.Hits()
        self.mouse = (0, 0)
        self.clicks: list[tuple[int, int]] = []
        self.wheel = 0
        self.running = True
        self.runners = runners or {}
        self.refresh()

    # ------------------------------------------------------------------ #
    def refresh(self) -> None:
        self.sessions = review.list_sessions(config.OUTPUT_DIR, sort=self.sort)
        self.rank_sel = min(self.rank_sel, max(0, len(self.sessions) - 1))

    def say(self, msg: str, sec: float = 4.0) -> None:
        self.toast = (msg, time.monotonic() + sec)

    def _on_mouse(self, event, x, y, flags, _param):
        self.mouse = (x, y)
        if event == cv2.EVENT_LBUTTONDOWN:
            self.clicks.append((x, y))
        elif event in (cv2.EVENT_MOUSEWHEEL, getattr(cv2, "EVENT_MOUSEHWHEEL", -99)):
            self.wheel += 1 if cv2.getMouseWheelDelta(flags) < 0 else -1

    # ------------------------------------------------------------------ #
    # 繪製

    def render(self) -> np.ndarray:
        self.hits = menu_ui.Hits()
        if self.screen == "replay" and self.player is not None:
            return self.player.tick(self.hits)
        w, h = CANVAS
        frame = np.zeros((h, w, 3), np.uint8)
        if self.screen == "title":
            toast = self.toast[0] if self.toast and time.monotonic() < self.toast[1] else None
            menu_ui.draw_title(frame, self.hits, sel=self.title_sel, player=self.settings.player,
                               hi_score=review.high_score(self.sessions), rounds=len(self.sessions),
                               classifier=self.settings.classifier,
                               cli=self.settings.cli_command(menu_ui.TITLE_ITEMS[self.title_sel][0]
                                                             if self.title_sel < 3 else "game"),
                               toast=toast)
        elif self.screen == "config":
            menu_ui.draw_config(frame, self.hits, settings=self.settings, focus=self.cfg_focus,
                                slot=self.cfg_slot)
        elif self.screen == "ranking":
            menu_ui.draw_ranking(frame, self.hits, sessions=self.sessions, sel=self.rank_sel,
                                 scroll=self.rank_scroll, sort=self.sort)
        elif self.screen == "result" and self.session is not None:
            menu_ui.draw_result(frame, self.hits, session=self.session)
        return frame

    # ------------------------------------------------------------------ #
    # 動作

    def activate_title(self, i: int) -> None:
        action = menu_ui.TITLE_ITEMS[i][0]
        if action == "quit":
            self.running = False
        elif action == "config":
            self.screen, self.cfg_focus = "config", 0
            self.cfg_slot = min(len(self.settings.player), menu_settings.NAME_SLOTS - 1)
        elif action == "ranking":
            self.refresh()
            self.screen = "ranking"
        else:
            self.launch(action)

    def launch(self, mode: str) -> None:
        """在同一個視窗跑 game / classify / viewer，結束後回到選單。"""
        runner = self.runners.get(mode)
        if runner is None:
            import main as _main
            runner = {"game": _main.run_game, "classify": _main.run_classify,
                      "viewer": _main.run_viewer}[mode]
        before = {s.key for s in self.sessions}
        try:
            runner(self.settings.to_args(mode))
        except (RuntimeError, FileNotFoundError, OSError) as e:
            print(f"[menu] {e}")
            self.say("鏡頭或模型打不開：" + str(e).splitlines()[0][:40])
        try:                                  # 遊戲換過滑鼠 callback，換回選單的
            cv2.setMouseCallback(config.WINDOW_NAME, self._on_mouse)
        except cv2.error:
            pass
        self.clicks.clear()
        self.wheel = 0
        self.refresh()
        new = [s for s in review.sort_sessions(self.sessions, "date") if s.key not in before]
        if mode == "game" and new:
            self.session, self.screen = new[0], "result"   # 剛玩完的那局直接看結算
        else:
            self.screen = "title"

    def open_replay(self) -> None:
        if self.session is None or not self.session.has_video:
            return
        from replay import ReplayPlayer
        try:
            self.player = ReplayPlayer(self.session, CANVAS, mirror=self.settings.mirror)
            self.screen = "replay"
        except RuntimeError as e:
            print(f"[menu] {e}")

    def close_replay(self) -> None:
        if self.player is not None:
            self.player.close()
        self.player = None
        self.screen = "result"

    def _toggle_option(self, key: str) -> None:
        s = self.settings
        if key == "save_video" and not s.log:
            s.log = True            # 開錄影時一併開記錄（影片幀號記在逐幀 CSV）
        setattr(s, key, not getattr(s, key))
        if key == "log" and not s.log:
            s.save_video = False

    def _cycle_classifier(self, delta: int) -> None:
        keys = list(menu_settings.CLASSIFIERS)
        i = keys.index(self.settings.classifier) if self.settings.classifier in keys else 0
        self.settings.classifier = keys[(i + delta) % len(keys)]

    def _name_edit(self, key: str) -> None:
        slots = list(self.settings.player.ljust(menu_settings.NAME_SLOTS)[:menu_settings.NAME_SLOTS])
        cs = menu_settings.NAME_CHARSET
        if key in ("up", "down"):
            cur = slots[self.cfg_slot]
            i = cs.index(cur) if cur in cs else 0
            slots[self.cfg_slot] = cs[(i + (1 if key == "up" else -1)) % len(cs)]
        elif key == "left":
            self.cfg_slot = max(0, self.cfg_slot - 1)
        elif key == "right":
            self.cfg_slot = min(menu_settings.NAME_SLOTS - 1, self.cfg_slot + 1)
        elif key == "backspace":
            if not slots[self.cfg_slot].strip() and self.cfg_slot > 0:
                self.cfg_slot -= 1
            slots[self.cfg_slot] = " "
        elif len(key) == 1 and key.isalnum():
            slots[self.cfg_slot] = key.upper()
            self.cfg_slot = min(menu_settings.NAME_SLOTS - 1, self.cfg_slot + 1)
        # 中間的空格保留成空格，前後空白去掉
        self.settings.player = "".join(slots).strip().replace(" ", "")

    def _leave_config(self) -> None:
        menu_settings.save(self.settings)
        self.screen = "title"

    # ------------------------------------------------------------------ #
    # 鍵盤

    def handle_key(self, key: str) -> None:
        sc = self.screen
        if sc == "title":
            n = len(menu_ui.TITLE_ITEMS)
            if key == "up":
                self.title_sel = (self.title_sel - 1) % n
            elif key == "down":
                self.title_sel = (self.title_sel + 1) % n
            elif key in ("enter", "space"):
                self.activate_title(self.title_sel)
            elif key.isdigit() and 1 <= int(key) <= n:
                self.title_sel = int(key) - 1
                self.activate_title(self.title_sel)
            elif key in ("esc", "q"):
                self.running = False
        elif sc == "config":
            n_focus = 2 + len(menu_ui.OPTION_ROWS)
            if key == "esc":
                self._leave_config()
            elif key == "tab":
                self.cfg_focus = (self.cfg_focus + 1) % n_focus
            elif self.cfg_focus == 0:
                if key == "enter":
                    self.cfg_focus = 1
                else:
                    self._name_edit(key)
            elif key == "up":
                self.cfg_focus -= 1
            elif key == "down":
                self.cfg_focus = min(n_focus - 1, self.cfg_focus + 1)
            elif self.cfg_focus == 1 and key in ("left", "right", "enter", "space"):
                self._cycle_classifier(-1 if key == "left" else 1)
            elif self.cfg_focus >= 2 and key in ("enter", "space", "left", "right"):
                self._toggle_option(menu_ui.OPTION_ROWS[self.cfg_focus - 2][0])
        elif sc == "ranking":
            if key in ("esc", "q"):
                self.screen = "title"
            elif key == "up":
                self._rank_move(-1)
            elif key == "down":
                self._rank_move(1)
            elif key == "tab":
                self.sort = "date" if self.sort == "score" else "score"
                self.refresh()
                self.rank_sel = self.rank_scroll = 0
            elif key in ("enter", "space") and self.sessions:
                self.session, self.screen = self.sessions[self.rank_sel], "result"
        elif sc == "result":
            if key in ("esc", "q", "b"):
                self.screen = "ranking"
            elif key in ("enter", "space", "r"):
                self.open_replay()
        elif sc == "replay" and self.player is not None:
            if not self.player.handle(key=key):
                self.close_replay()

    def _rank_move(self, d: int) -> None:
        if not self.sessions:
            return
        self.rank_sel = max(0, min(len(self.sessions) - 1, self.rank_sel + d))
        if self.rank_sel < self.rank_scroll:
            self.rank_scroll = self.rank_sel
        elif self.rank_sel >= self.rank_scroll + menu_ui.RANK_VISIBLE:
            self.rank_scroll = self.rank_sel - menu_ui.RANK_VISIBLE + 1

    # ------------------------------------------------------------------ #
    # 滑鼠

    def handle_hover(self, x: int, y: int) -> None:
        action = self.hits.at(x, y)
        if not action:
            return
        kind, val = action
        if self.screen == "title" and kind == "title":
            self.title_sel = val

    def handle_click(self, x: int, y: int) -> None:
        action = self.hits.at(x, y)
        if action is None:
            return
        kind, val = action
        if kind == "title":
            self.title_sel = val
            self.activate_title(val)
        elif kind == "slot":
            self.cfg_focus, self.cfg_slot = 0, val
        elif kind == "judge":
            self.cfg_focus = 1
            self.settings.classifier = val
        elif kind == "option":
            keys = [k for k, _, _ in menu_ui.OPTION_ROWS]
            self.cfg_focus = 2 + keys.index(val)
            self._toggle_option(val)
        elif kind == "session":
            self.rank_sel = val
            self.session, self.screen = self.sessions[val], "result"
        elif kind == "replay":
            self.open_replay()
        elif kind in ("seek_prompt", "seek_bar") and self.player is not None:
            self.player.handle(action=action, mouse_x=x)

    # ------------------------------------------------------------------ #
    def run(self) -> None:
        cv2.namedWindow(config.WINDOW_NAME, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(config.WINDOW_NAME, self._on_mouse)
        last_mouse = None
        try:
            while self.running:
                frame = self.render()
                cv2.imshow(config.WINDOW_NAME, frame)
                code = cv2.waitKeyEx(15)
                key = norm_key(code)
                if key:
                    self.handle_key(key)
                if self.mouse != last_mouse:
                    last_mouse = self.mouse
                    self.handle_hover(*self.mouse)
                while self.clicks:
                    self.handle_click(*self.clicks.pop(0))
                if self.wheel:
                    step, self.wheel = self.wheel, 0
                    if self.screen == "ranking":
                        self._rank_move(step)
                    elif self.screen == "title":
                        self.title_sel = (self.title_sel + step) % len(menu_ui.TITLE_ITEMS)
                # 視窗被使用者關掉（點 ×）就結束
                if cv2.getWindowProperty(config.WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                    break
        finally:
            if self.player is not None:
                self.player.close()
            menu_settings.save(self.settings)
            cv2.destroyAllWindows()


def run_menu(start: str = "title") -> None:
    MenuApp(start="ranking" if start == "review" else "title").run()
