"""遊戲影片重播：播放 game_video_{stamp}.mp4，依逐幀 CSV 的對照標出每一題與判定結果。

由 app.py 的選單迴圈驅動：每個 tick 呼叫 tick() 取得目前要顯示的畫面（已疊上 menu_ui 的重播 UI），
按鍵 / 點擊交給 handle()。
"""
import time

import cv2
import numpy as np

import config
import menu_ui
import review

SPEEDS = {"1": 0.5, "2": 1.0, "3": 2.0}


class ReplayPlayer:
    def __init__(self, session, size=(1280, 720), mirror: bool = config.MIRROR_DISPLAY):
        self.session = session
        self.mirror = mirror
        self.size = size
        self.cap = cv2.VideoCapture(str(session.video_path))
        if not self.cap.isOpened():
            raise RuntimeError(f"打不開影片：{session.video_path}")
        fps = float(self.cap.get(cv2.CAP_PROP_FPS))
        self.fps = fps if fps > 0 else float(config.VIDEO_FPS)
        self.total = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.spans = review.prompt_video_frames(session)
        # 每題「作答結果出現」的幀：答對＝開始 + 反應時間；逾時＝開始 + 作答上限
        self.answer_frames = []
        for pr, (start, _end) in zip(session.prompts, self.spans):
            ms = (pr.reaction_time_s * 1000 if pr.correct and pr.reaction_time_s is not None
                  else config.GAME_PROMPT_MS)
            self.answer_frames.append(start + int(ms / 1000 * self.fps))
        self.speed = 1.0
        self.paused = False
        self.pos = -1            # 目前畫面的幀編號
        self.frame = None
        self._clock = time.monotonic()
        self._carry = 0.0
        self.seek(self.spans[0][0] if self.spans else 0)

    # ------------------------------------------------------------------ #
    def close(self):
        self.cap.release()

    def _read(self) -> bool:
        ok, img = self.cap.read()
        if not ok:
            return False
        self.pos += 1
        self.frame = img
        return True

    def seek(self, frame_no: int) -> None:
        frame_no = int(max(0, min(frame_no, max(0, self.total - 1))))
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
        self.pos = frame_no - 1
        self._read()
        self._clock = time.monotonic()
        self._carry = 0.0

    def current_prompt(self) -> int | None:
        for i, (start, end) in enumerate(self.spans):
            if start <= self.pos <= end:
                return i
        return None

    def _prompt_near(self) -> int:
        """目前位置所屬（或之前最近）的題目，用於 ← → 跳題。"""
        idx = -1
        for i, (start, _end) in enumerate(self.spans):
            if self.pos >= start:
                idx = i
        return idx

    def jump(self, delta: int) -> None:
        if not self.spans:
            return
        cur = self._prompt_near()
        if delta < 0 and cur >= 0 and self.pos > self.spans[cur][0] + self.fps * 0.5:
            target = cur              # 在題目中途按 ←：回到這題開頭
        else:
            target = cur + delta
        target = max(0, min(len(self.spans) - 1, target))
        self.seek(self.spans[target][0])

    # ------------------------------------------------------------------ #
    def handle(self, key: str | None = None, action=None, mouse_x: int = 0) -> bool:
        """回傳 False 表示要離開重播。"""
        if key == "esc" or key == "q":
            return False
        if key == "space":
            self.paused = not self.paused
            self._clock = time.monotonic()
        elif key == "left":
            self.jump(-1)
        elif key == "right":
            self.jump(+1)
        elif key in (",", "."):
            self.paused = True
            self.seek(self.pos + (1 if key == "." else -1))
        elif key in SPEEDS:
            self.speed = SPEEDS[key]
        if action is not None:
            kind, val = action
            if kind == "seek_prompt" and val < len(self.spans):
                self.seek(self.spans[val][0])
            elif kind == "seek_bar":
                x0, x1 = val
                self.seek(int((mouse_x - x0) / max(1, x1 - x0) * self.total))
        return True

    def tick(self, hits: menu_ui.Hits):
        """依實際經過時間前進（倍速時跳幀），回傳畫好的畫布。"""
        now = time.monotonic()
        if not self.paused:
            self._carry += (now - self._clock) * self.fps * self.speed
            steps = int(self._carry)
            self._carry -= steps
            for i in range(steps):
                if i < steps - 1:
                    if not self.cap.grab():
                        self.paused = True
                        break
                    self.pos += 1
                elif not self._read():
                    self.paused = True      # 播完：停在最後一幀
        self._clock = now

        w, h = self.size
        canvas = np.zeros((h, w, 3), np.uint8)
        canvas[:] = menu_ui.BG
        if self.frame is not None:
            fh, fw = self.frame.shape[:2]
            scale = min(w / fw, h / fh)
            nw, nh = int(fw * scale), int(fh * scale)
            img = cv2.resize(self.frame, (nw, nh), interpolation=cv2.INTER_AREA)
            if self.mirror:
                img = cv2.flip(img, 1)          # 和遊戲時看到的方向一致
            x0, y0 = (w - nw) // 2, (h - nh) // 2
            canvas[y0:y0 + nh, x0:x0 + nw] = img

        idx = self.current_prompt()
        popup = None
        if idx is not None:
            af = self.answer_frames[idx]
            if af <= self.pos <= af + int(config.GAME_FEEDBACK_MS / 1000 * self.fps):
                popup = "GOOD" if self.session.prompts[idx].correct else "MISS"
        menu_ui.draw_replay_overlay(canvas, hits, session=self.session, idx=idx, popup=popup,
                                    frame_no=max(0, self.pos), total_frames=self.total, fps=self.fps,
                                    speed=self.speed, paused=self.paused)
        return canvas
