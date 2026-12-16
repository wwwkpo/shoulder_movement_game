"""選單畫面（街機風格）：標題、選擇玩家、高分排行、關卡結算、重播疊圖。

這裡只負責「畫」：每個函式畫在傳入的 BGR 畫布上，並把可點擊的區域登記到 Hits，
由 app.py 處理鍵盤 / 滑鼠。不碰相機，可以離線畫成 PNG 檢查版面。

視覺規則
- 近黑底、3px 粗框實心卡片；選取 = 黃框 + 黃色微光底 + 閃爍的 ▶ 游標。
- 黃：焦點、名次；朱紅：MISS、標題位移陰影；綠：正確、ON；青：副標。
- 英數用點陣字（Press Start 2P），中文用系統粗體（ui.draw_text pixel=True 自動混排）。
- 不用漸層、模糊；陰影一律是實色位移。
- 版面以 1280×720 為基準，依畫面高度縮放。
"""
import time

import cv2

import ui
from ui import label_zh

# ------------------------------------------------------------------ #
# 色票（BGR）
BG = (16, 11, 11)            # #0B0B10
STRIP = (30, 23, 22)         # #16171E
CARD = (28, 21, 20)          # #14151C
EDGE = (54, 44, 42)          # #2A2C36
SEL_BG = (16, 28, 30)        # #1E1C10
YEL = (63, 210, 255)         # #FFD23F
RED = (45, 84, 242)          # #F2542D
GRN = (160, 200, 127)        # #7FC8A0
CYAN = (240, 214, 92)        # #5CD6F0
PAPER = (230, 237, 240)      # #F0EDE6
MUTE = (150, 140, 138)       # #8A8C96
DIM = (90, 84, 82)

CLASSIFIER_CARDS = (("rule", "RULE", "規則法 v2.1"), ("ml", "ML", "機器學習"), ("hybrid", "HYBRID", "混合"))
# 推薦標記跟著 config.CLASSIFIER（最終演算法：規則法 v2.1）
import config as _config
RECOMMENDED = _config.CLASSIFIER
OPTION_ROWS = (("log", "記錄成績", "排行與回顧需要"),
               ("save_video", "錄影", "可在回顧重播；需先開記錄"),
               ("mirror", "鏡像顯示", "像照鏡子"),
               ("skip_framing", "略過取景檢查", "用影片測試時"))


class Hits:
    """可點擊區域：(x0, y0, x1, y1, action)。後登記的在上層。"""

    def __init__(self):
        self.items: list[tuple[int, int, int, int, object]] = []

    def add(self, x0, y0, x1, y1, action):
        self.items.append((int(x0), int(y0), int(x1), int(y1), action))

    def at(self, x: int, y: int):
        for x0, y0, x1, y1, action in reversed(self.items):
            if x0 <= x < x1 and y0 <= y < y1:
                return action
        return None


def blink(period: float = 1.0, now: float | None = None) -> bool:
    now = time.monotonic() if now is None else now
    return (now % period) < period / 2


# ------------------------------------------------------------------ #
# 基本元件

class _Pen:
    """以畫面高度 / 720 縮放的繪圖工具；座標一律用 1280×720 基準值。"""

    def __init__(self, frame):
        self.f = frame
        self.s = frame.shape[0] / 720.0

    def v(self, n) -> int:
        return int(round(n * self.s))

    def text(self, text, x, yc, size, color=PAPER, anchor="l", shadow=None, off=0) -> int:
        """以垂直中心 yc 對齊畫字（英數點陣、中文粗體）；回傳寬度（基準座標）。"""
        sz = self.v(size)
        if shadow is not None:
            ui.draw_text(self.f, text, self.v(x) + self.v(off), self.v(yc) - sz // 2 + self.v(off),
                         shadow, sz, anchor=anchor, pixel=True)
        w = ui.draw_text(self.f, text, self.v(x), self.v(yc) - sz // 2, color, sz, anchor=anchor, pixel=True)
        return w / self.s

    def width(self, text, size) -> float:
        return ui.text_width(text, self.v(size), pixel=True) / self.s

    def rect(self, x0, y0, x1, y1, color, thick=-1):
        cv2.rectangle(self.f, (self.v(x0), self.v(y0)), (self.v(x1) - 1, self.v(y1) - 1), color,
                      -1 if thick < 0 else max(1, self.v(thick)))

    def card(self, x0, y0, x1, y1, selected=False, fill=CARD, edge=EDGE):
        self.rect(x0, y0, x1, y1, SEL_BG if selected else fill)
        t = 3
        e = YEL if selected else edge
        for a in ((x0, y0, x1, y0 + t), (x0, y1 - t, x1, y1), (x0, y0, x0 + t, y1), (x1 - t, y0, x1, y1)):
            self.rect(*a, e)

    def tri(self, x, yc, size, color, direction="r"):
        """實心三角形（▶ ▲ ▼），x 為左緣。"""
        h = size
        if direction == "r":
            pts = [(x, yc - h / 2), (x, yc + h / 2), (x + h * 0.8, yc)]
        elif direction == "u":
            pts = [(x, yc + h * 0.4), (x + h, yc + h * 0.4), (x + h / 2, yc - h * 0.4)]
        else:
            pts = [(x, yc - h * 0.4), (x + h, yc - h * 0.4), (x + h / 2, yc + h * 0.4)]
        import numpy as np
        cv2.fillPoly(self.f, [np.array([(self.v(a), self.v(b)) for a, b in pts], np.int32)], color)

    def block(self, x, y, size, color, outline=None):
        self.rect(x, y, x + size, y + size, color)
        if outline is not None:
            self.rect(x - 4, y - 4, x + size + 4, y + size + 4, outline, thick=2)

    def top_bar(self, left, right="", center="", left_color=YEL):
        self.rect(0, 0, 1280, 52, BG)
        self.rect(0, 51, 1280, 53, EDGE)
        self.text(left, 32, 27, 16, left_color)
        if center:
            self.text(center, 640, 27, 16, PAPER, anchor="c")
        if right:
            self.text(right, 1248, 27, 13, MUTE, anchor="r")

    def bottom_bar(self, left, right="", right_color=MUTE):
        self.rect(0, 680, 1280, 720, STRIP)
        self.text(left, 28, 700, 11, MUTE)
        if right:
            self.text(right, 1252, 700, 11, right_color, anchor="r")


def _clear(frame):
    frame[:] = BG


def _stage_map(p: _Pen, x, yc, session, size=16, gap=5, current=None):
    """20 題對錯方塊，回傳每格的 x。"""
    xs = []
    for i, pr in enumerate(session.prompts):
        bx = x + i * (size + gap)
        p.block(bx, yc - size / 2, size, GRN if pr.correct else RED,
                outline=YEL if current == i else None)
        xs.append(bx)
    return xs


def _fmt_date(session) -> str:
    d = session.started_at
    return f"{d:%m/%d %H:%M}" if d.year > 1 else session.stamp


# ------------------------------------------------------------------ #
# 標題畫面

TITLE_ITEMS = (("game", "開始遊戲", "1P START"),
               ("classify", "即時分類練習", "PRACTICE"),
               ("viewer", "骨架除錯畫面", "DEBUG"),
               ("ranking", "排行與回顧", "RANKING"),
               ("config", "選擇玩家與設定", "CONFIG"),
               ("quit", "離開", "EXIT"))


def draw_title(frame, hits: Hits, *, sel: int, player: str, hi_score: int, rounds: int,
               classifier: str, cli: str, toast: str | None = None) -> None:
    _clear(frame)
    p = _Pen(frame)
    p.rect(0, 0, 1280, 52, BG)
    p.text(f"1P {player or '----'}", 32, 27, 16, RED)
    hw = p.width("HI-SCORE ", 16)
    sw = p.width(f"{hi_score:02d}", 16)
    p.text("HI-SCORE ", 640 - (hw + sw) / 2, 27, 16, MUTE)
    p.text(f"{hi_score:02d}", 640 - (hw + sw) / 2 + hw, 27, 16, YEL)
    p.text(f"ROUND {rounds}", 1248, 27, 16, GRN, anchor="r")

    p.text("STRETCH", 640, 118, 76, YEL, anchor="c", shadow=RED, off=8)
    p.text("GAME", 640, 212, 76, PAPER, anchor="c", shadow=RED, off=8)
    p.text("肩 膀 伸 展 大 挑 戰", 640, 288, 24, CYAN, anchor="c")

    x0, x1, y0, row = 400, 880, 322, 44
    on = blink()
    for i, (action, zh, en) in enumerate(TITLE_ITEMS):
        yc = y0 + i * row + row / 2
        selected = i == sel
        if selected:
            p.rect(x0 - 16, yc - row / 2 + 3, x1 + 16, yc + row / 2 - 3, SEL_BG)
            if on:
                p.tri(x0, yc, 18, YEL)
        p.text(zh, x0 + 40, yc, 22, YEL if selected else PAPER)
        p.text(en, x1, yc, 12, YEL if selected else MUTE, anchor="r")
        hits.add(p.v(x0 - 16), p.v(yc - row / 2), p.v(x1 + 16), p.v(yc + row / 2), ("title", i))

    if toast:
        p.text(toast, 640, 612, 18, RED, anchor="c")
    elif on:
        p.text("PRESS ENTER", 640, 612, 16, RED, anchor="c")
    p.text(f"$ {cli}", 640, 650, 11, DIM, anchor="c")
    p.bottom_bar("↑↓ SELECT  ENTER OK  1-6 QUICK  ESC EXIT", f"JUDGE:{classifier.upper()}")


# ------------------------------------------------------------------ #
# 選擇玩家 / 設定

def draw_config(frame, hits: Hits, *, settings, focus: int, slot: int) -> None:
    """focus：0＝名字、1＝分類器、2..5＝選項列；slot：名字目前的格子。"""
    _clear(frame)
    p = _Pen(frame)
    p.top_bar("PLAYER SELECT", "ESC SAVE + BACK")
    on = blink()

    # ---- 名字 ----
    p.text("ENTER YOUR NAME", 70, 104, 14, YEL if focus == 0 else MUTE)
    name = settings.player.ljust(4)[:4]
    for i, ch in enumerate(name):
        x = 70 + i * 104
        active = focus == 0 and i == slot
        p.card(x, 150, x + 88, 256, selected=active)
        shown = ch if ch.strip() else ("_" if not active or on else " ")
        p.text(shown, x + 44, 205, 40, YEL if active else (PAPER if ch.strip() else DIM), anchor="c")
        if active:
            p.tri(x + 32, 132, 24, YEL, "u")
            p.tri(x + 32, 276, 24, YEL, "d")
        hits.add(p.v(x), p.v(150), p.v(x + 88), p.v(256), ("slot", i))
    p.text("↑↓ 換字  ←→ 換格  也可以直接打字（英數）", 70, 316, 16, MUTE)
    p.text("BACKSPACE 刪除", 70, 348, 16, MUTE)

    # ---- 對應的終端機指令（選單能做的，終端機也都能做） ----
    p.card(70, 420, 590, 600)
    p.text("TERMINAL", 94, 448, 12, MUTE)
    words = settings.cli_command("game").split(" ")
    lines, cur = [], "$"
    for w in words:
        if p.width(cur + " " + w, 12) > 470:
            lines.append(cur)
            cur = "  " + w
        else:
            cur += " " + w
    lines.append(cur)
    for i, ln in enumerate(lines[:5]):
        p.text(ln, 94, 486 + i * 26, 12, GRN)

    # ---- 分類器 ----
    p.text("SELECT JUDGE", 680, 104, 14, YEL if focus == 1 else MUTE)
    for i, (key, en, zh) in enumerate(CLASSIFIER_CARDS):
        x = 680 + i * 186
        chosen = settings.classifier == key
        p.card(x, 140, x + 170, 252, selected=chosen)
        p.text(en, x + 85, 180, 18, YEL if chosen else PAPER, anchor="c")
        p.text(zh, x + 85, 222, 16, PAPER if chosen else MUTE, anchor="c")
        if key == RECOMMENDED:          # 壓在卡片上緣的標籤
            p.rect(x + 82, 128, x + 164, 152, YEL)
            p.text("★推薦", x + 123, 140, 13, BG, anchor="c")
        if focus == 1 and chosen and on:
            p.tri(x - 22, 196, 14, YEL)
        hits.add(p.v(x), p.v(140), p.v(x + 170), p.v(252), ("judge", key))

    # ---- 選項 ----
    p.text("OPTIONS", 680, 300, 14, YEL if focus >= 2 else MUTE)
    for i, (key, zh, note) in enumerate(OPTION_ROWS):
        yc = 350 + i * 62
        focused = focus == 2 + i
        value = bool(getattr(settings, key))
        disabled = key == "save_video" and not settings.log
        if focused:
            p.rect(664, yc - 26, 1240, yc + 26, SEL_BG)
            if on:
                p.tri(668, yc, 14, YEL)
        p.text(zh, 694, yc - 8, 20, DIM if disabled else (YEL if focused else PAPER))
        p.text(note, 694, yc + 16, 12, DIM if disabled else MUTE)
        tag, col = ("[ON ]", GRN) if value and not disabled else ("[OFF]", DIM if disabled else MUTE)
        p.text(tag, 1220, yc, 16, col, anchor="r")
        hits.add(p.v(664), p.v(yc - 28), p.v(1240), p.v(yc + 28), ("option", key))

    p.bottom_bar("TAB / ↑↓ MOVE  ←→ CHANGE  ENTER TOGGLE", "READY!" if on else "", YEL)


# ------------------------------------------------------------------ #
# 高分排行

RANK_ROW_H = 96
RANK_TOP = 100
RANK_VISIBLE = 5


def _ordinal(n: int) -> str:
    return f"{n}" + ({1: "ST", 2: "ND", 3: "RD"}.get(n if n < 20 else n % 10, "TH"))


def draw_ranking(frame, hits: Hits, *, sessions, sel: int, scroll: int, sort: str) -> None:
    _clear(frame)
    p = _Pen(frame)
    p.top_bar("HIGH SCORES", f"{len(sessions)} GAMES  SORT:{'SCORE' if sort == 'score' else 'DATE'}")
    if not sessions:
        p.text("NO RECORDS YET", 640, 300, 28, YEL, anchor="c", shadow=RED, off=4)
        p.text("開始一局遊戲（設定裡開啟「記錄成績」），成績就會出現在這裡", 640, 370, 18, MUTE, anchor="c")
        p.bottom_bar("ESC BACK")
        return

    cols = (("RANK", 48), ("NAME", 160), ("SCORE", 280), ("STAGE MAP", 410), ("DATE", 900), ("", 1130))
    for name, x in cols:
        p.text(name, x, 80, 11, MUTE)
    # 名次一律依分數（日期排序時也顯示分數名次）
    rank_of = {s.key: i + 1 for i, s in enumerate(sorted(sessions, key=lambda s: s.accuracy, reverse=True))}
    for row, s in enumerate(sessions[scroll:scroll + RANK_VISIBLE]):
        i = scroll + row
        y0 = RANK_TOP + row * RANK_ROW_H
        y1 = y0 + RANK_ROW_H - 10
        yc = (y0 + y1) / 2
        selected = i == sel
        p.card(32, y0, 1248, y1, selected=selected)
        rank = rank_of[s.key]
        top = rank == 1
        c = YEL if (top or selected) else PAPER
        p.text(_ordinal(rank), 48, yc, 20, YEL if top else c)
        p.text(s.player or "----", 160, yc, 18, c)
        p.text(f"{s.score:02d}", 280, yc, 28, c)
        p.text(f"/{s.total}", 280 + p.width(f"{s.score:02d}", 28) + 6, yc + 6, 12, MUTE)
        _stage_map(p, 410, yc, s, size=18, gap=5)
        p.text(_fmt_date(s), 900, yc - 12, 14, PAPER if selected else MUTE)
        p.text(f"GRADE {s.grade}", 900, yc + 16, 12, YEL if s.grade == "S" else MUTE)
        if s.has_video:
            p.tri(1140, yc, 14, GRN)
            p.text("REC", 1162, yc, 12, GRN)
        hits.add(p.v(32), p.v(y0), p.v(1248), p.v(y1), ("session", i))
    if scroll > 0:
        p.tri(1256, 104, 14, MUTE, "u")
    if scroll + RANK_VISIBLE < len(sessions):
        p.tri(1256, 600, 14, MUTE, "d")
    p.bottom_bar("↑↓ MOVE  ENTER VIEW  TAB SORT", "ESC BACK")


# ------------------------------------------------------------------ #
# 關卡結算

def draw_result(frame, hits: Hits, *, session, focus_replay: bool = True,
                keys: list[tuple[str, str]] | None = None, selected: int = 0) -> None:
    """關卡結算。keys 有值時（遊戲剛結束的結算畫面）左下改列可點選的按鍵卡，例如
    [("R", "再玩一次"), ("B", "回選單")]；selected 是目前選取的那張（黃框），點擊範圍登記為 ("key", i)。"""
    _clear(frame)
    p = _Pen(frame)
    p.top_bar("STAGE RESULT", f"{session.player or '----'}  {_fmt_date(session)}  ROUND {session.round_id}")

    # ---- 左欄：評等 ----
    cx = 210
    p.text("RANK", cx, 92, 14, MUTE, anchor="c")
    p.text(session.grade, cx, 190, 140, YEL, anchor="c", shadow=RED, off=10)
    sw = p.width(f"{session.score:02d}", 40)
    tw = p.width(f"/{session.total}", 16)
    p.text(f"{session.score:02d}", cx - (sw + tw) / 2, 312, 40, PAPER)
    p.text(f"/{session.total}", cx - (sw + tw) / 2 + sw + 4, 322, 16, MUTE)
    avg = session.avg_reaction_s
    p.text(f"AVG {avg:.2f}s" if avg is not None else "AVG --", cx, 372, 16, GRN, anchor="c")
    p.text(f"MISS ×{session.misses}", cx, 406, 16, RED, anchor="c")
    errs = session.errors().most_common(2)
    if errs:
        txt = "  ".join(("沒判到" if k == "none" else f"判成{label_zh(k)}") + f"×{n}" for k, n in errs)
        p.text(txt, cx, 440, 14, MUTE, anchor="c")
    has = session.has_video and keys is None
    if keys:
        for i, (k, label) in enumerate(keys):
            y0 = 476 + i * 70
            on = i == selected
            p.card(70, y0, 350, y0 + 58, selected=on)
            if on and blink():
                p.tri(84, y0 + 29, 12, YEL)
            p.text(k, 104, y0 + 29, 20, YEL if on else PAPER)
            p.text(label, 150, y0 + 29, 20, YEL if on else PAPER)
            hits.add(p.v(70), p.v(y0), p.v(350), p.v(y0 + 58), ("key", i))
    elif has:
        p.card(70, 480, 350, 548, selected=focus_replay)
        if blink() or not focus_replay:
            p.tri(110, 514, 18, YEL)
        p.text("REPLAY", 228, 514, 18, YEL, anchor="c")
        hits.add(p.v(70), p.v(480), p.v(350), p.v(548), ("replay", 0))
    else:
        p.card(70, 480, 350, 548)
        p.text("NO REC", 210, 514, 18, DIM, anchor="c")
        p.text("設定裡開啟「錄影」才能重播", 210, 574, 13, MUTE, anchor="c")

    # ---- 中欄：各動作 ----
    p.text("SKILL METER", 450, 92, 12, MUTE)
    order = ["left_45", "left_90", "left_135", "left_180", "right_45", "right_90", "right_135",
             "right_180", "squat", "jump"]
    per = session.per_label()
    labels = [k for k in order if k in per] + [k for k in per if k not in order]
    for i, lab in enumerate(labels):
        yc = 132 + i * 50
        p.text(label_zh(lab), 450, yc, 17, PAPER)
        for j, ok in enumerate(per[lab]):
            p.block(600 + j * 30, yc - 11, 22, GRN if ok else RED)

    # ---- 右欄：逐題 ----
    p.text("STAGE LOG", 820, 92, 12, MUTE)
    for i, pr in enumerate(session.prompts[:20]):
        yc = 128 + i * 26.5
        p.text(f"{i + 1:02d}", 820, yc, 11, MUTE)
        p.text(label_zh(pr.target), 864, yc, 15, PAPER)
        if pr.correct:
            p.text(f"{pr.reaction_time_s:.2f}" if pr.reaction_time_s is not None else "OK",
                   1240, yc, 13, GRN, anchor="r")
        else:
            note = "沒判到" if (pr.predicted or "none") == "none" else f"判成{label_zh(pr.predicted)}"
            p.text(note, 1010, yc, 13, MUTE)
            p.text("MISS", 1240, yc, 13, RED, anchor="r")

    if keys:
        p.bottom_bar("點選 / ↑↓ ENTER  " + "  ".join(f"{k} {lab}" for k, lab in keys), "S:19+ A:16+ B:12+")
    else:
        p.bottom_bar(("ENTER REPLAY  " if has else "") + "ESC BACK", "S:19+ A:16+ B:12+")


# ------------------------------------------------------------------ #
# 重播疊圖

REPLAY_BAR_Y = 618


def draw_replay_overlay(frame, hits: Hits, *, session, idx: int | None, popup: str | None,
                        frame_no: int, total_frames: int, fps: float, speed: float, paused: bool) -> None:
    """frame 為已縮放到畫布大小的影片畫面。idx：目前題目（None＝題目之間）；popup："GOOD" / "MISS"。"""
    p = _Pen(frame)
    on = blink()
    p.rect(0, 0, 1280, 52, BG)
    if paused:
        p.rect(30, 17, 38, 37, PAPER)
        p.rect(44, 17, 52, 37, PAPER)
        p.text("PAUSE", 64, 27, 16, PAPER)
    else:
        if on:
            cv2.circle(frame, (p.v(40), p.v(27)), p.v(8), RED, -1)
        p.text("REPLAY", 58, 27, 16, RED)
    n = len(session.prompts)
    p.text(f"STAGE {(idx + 1) if idx is not None else 0:02d}/{n}", 640, 27, 16, PAPER, anchor="c")
    t = frame_no / fps if fps else 0
    dur = total_frames / fps if fps else 0
    p.text(f"{speed:g}x  {int(t // 60):02d}:{int(t % 60):02d} / {int(dur // 60):02d}:{int(dur % 60):02d}",
           1248, 27, 13, MUTE, anchor="r")

    if idx is not None:
        pr = session.prompts[idx]
        line = f"目標 {label_zh(pr.target)}"
        if popup:
            line += "  ·  " + (f"{pr.reaction_time_s:.2f} 秒" if pr.correct and pr.reaction_time_s is not None
                               else ("沒判到動作" if (pr.predicted or "none") == "none"
                                     else f"判成{label_zh(pr.predicted)}"))
        w = p.width(line, 20)
        p.rect(640 - w / 2 - 20, 520, 640 + w / 2 + 20, 568, BG)
        p.rect(640 - w / 2 - 20, 520, 640 - w / 2 - 14, 568, GRN if (popup and pr.correct) else
               (RED if popup else YEL))
        p.text(line, 640, 544, 20, PAPER, anchor="c")
    if popup:
        p.text("GOOD!" if popup == "GOOD" else "MISS!", 640, 150, 72,
               GRN if popup == "GOOD" else RED, anchor="c", shadow=BG, off=6)

    # ---- 底部：題目方塊 + 進度條 ----
    p.rect(0, REPLAY_BAR_Y - 18, 1280, 680, BG)
    yc = REPLAY_BAR_Y + 12
    xs = _stage_map(p, 32, yc, session, size=20, gap=8, current=idx)
    for i, bx in enumerate(xs):
        hits.add(p.v(bx - 4), p.v(yc - 16), p.v(bx + 24), p.v(yc + 16), ("seek_prompt", i))
    bar_x0 = 32 + n * 28 + 24
    bar_x1 = 1248
    p.rect(bar_x0, yc - 4, bar_x1, yc + 4, EDGE)
    if total_frames > 0:
        p.rect(bar_x0, yc - 4, bar_x0 + (bar_x1 - bar_x0) * min(1.0, frame_no / total_frames), yc + 4, YEL)
    hits.add(p.v(bar_x0), p.v(yc - 16), p.v(bar_x1), p.v(yc + 16), ("seek_bar", (p.v(bar_x0), p.v(bar_x1))))
    p.bottom_bar("SPACE PAUSE  ←→ STAGE  , . FRAME  1-3 SPEED", "ESC BACK")
