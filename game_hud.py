"""遊戲中的字卡（街機風、遠距離可讀）：出題、答對 / 逾時、放鬆站好、開局倒數。

設計重點：玩家站在離筆電約 2–3 公尺處，所以
- 動作名稱用 ~95px 粗體（1280×720 基準），在 15 吋螢幕上約 2.3 公分高，3 公尺外看得清楚。
- 每題配一個大的火柴人圖示（舉哪隻手、舉多高 / 蹲下 / 跳），不用讀字也知道要做什麼；
  圖示依鏡像方向畫在玩家看到自己那隻手的同一側。
- 畫面中間（四角取景框內）不放任何東西，留給玩家看自己的動作；字卡浮在左右兩側。
- 左卡：圖示 + 動作名稱（分兩行放大）；右卡：大秒數 + 8 格能量條，最後 1.5 秒變朱紅、數字閃爍。
- 答對 / 答錯：右卡整塊變綠 / 朱紅寫 GOOD! / MISS!，取景框四角同色，遠處一眼看到。
- 視覺和選單一致：3px 粗框、實色位移陰影、壓在卡片上緣的標籤、點陣大字帶陰影；
  只用實心色塊，不用半透明或漸層。

和選單共用 menu_ui 的色票、點陣字與 _Pen（以畫面高度 / 720 縮放）。
"""
import math

import cv2
import numpy as np

import config
import menu_ui as M
import ui
from ui import label_zh

HINTS = {"squat": ["蹲到肩膀下降", "維持一下"], "jump": ["原地連續小跳"]}
URGENT_MS = 1500


# ------------------------------------------------------------------ #
# 火柴人圖示

def _arm_dir(angle_deg: float, screen_side: str) -> tuple[float, float]:
    """手臂方向（螢幕座標，y 向下）：0°＝下垂、90°＝水平向外、180°＝朝上。"""
    a = math.radians(angle_deg)
    sx = -1 if screen_side == "l" else 1
    return sx * math.sin(a), math.cos(a)


def draw_pictogram(p: M._Pen, x0, y0, size, kind: str, *, target_angle: float | None = None,
                   screen_side: str = "l", current_angle: float | None = None,
                   color=M.YEL, body=M.PAPER, bg=None) -> None:
    """在 (x0, y0) 起、邊長 size 的方框內畫火柴人。kind：arm / squat / jump / stand。"""
    if bg is not None:
        p.rect(x0, y0, x0 + size, y0 + size, bg)
    s = size / 180.0
    cx = x0 + size / 2
    lw = 9 * s

    def line(a, b, col, w=lw):
        cv2.line(p.f, (p.v(a[0]), p.v(a[1])), (p.v(b[0]), p.v(b[1])), col, max(2, p.v(w)), cv2.LINE_AA)

    drop = 26 * s if kind == "squat" else 0
    lift = -18 * s if kind == "jump" else 0
    head = (cx, y0 + 34 * s + drop + lift)
    neck = (cx, y0 + 52 * s + drop + lift)
    hip = (cx, y0 + 108 * s + drop + lift)
    shoulder_l = (cx - 4 * s, neck[1] + 6 * s)
    shoulder_r = (cx + 4 * s, neck[1] + 6 * s)
    arm_len = 52 * s

    cv2.circle(p.f, (p.v(head[0]), p.v(head[1])), p.v(14 * s), body, -1, cv2.LINE_AA)
    line(neck, hip, body)
    # 腿
    if kind == "squat":
        for sx in (-1, 1):
            knee = (cx + sx * 30 * s, hip[1] + 16 * s)
            foot = (cx + sx * 26 * s, y0 + 166 * s)
            line(hip, knee, body)
            line(knee, foot, body)
    else:
        for sx in (-1, 1):
            line(hip, (cx + sx * 20 * s, y0 + 166 * s + lift), body)
    # 手臂
    if kind == "arm" and target_angle is not None:
        other = "r" if screen_side == "l" else "l"
        sh_t = shoulder_l if screen_side == "l" else shoulder_r
        sh_o = shoulder_r if screen_side == "l" else shoulder_l
        dx, dy = _arm_dir(12, other)
        line(sh_o, (sh_o[0] + dx * arm_len, sh_o[1] + dy * arm_len), body)
        if current_angle is not None and np.isfinite(current_angle):
            dx, dy = _arm_dir(max(0.0, min(180.0, current_angle)), screen_side)
            line(sh_t, (sh_t[0] + dx * arm_len, sh_t[1] + dy * arm_len), M.MUTE, lw * 0.7)
        dx, dy = _arm_dir(target_angle, screen_side)
        end = (sh_t[0] + dx * arm_len * 1.15, sh_t[1] + dy * arm_len * 1.15)
        line(sh_t, end, color, lw * 1.25)
        cv2.circle(p.f, (p.v(end[0]), p.v(end[1])), p.v(7 * s), color, -1, cv2.LINE_AA)
    else:
        for side in ("l", "r"):
            sh = shoulder_l if side == "l" else shoulder_r
            ang = 60 if kind == "squat" else (150 if kind == "jump" else 12)
            dx, dy = _arm_dir(ang, side)
            line(sh, (sh[0] + dx * arm_len, sh[1] + dy * arm_len), body)
    # 動作提示箭頭
    if kind == "squat":
        p.tri(x0 + size - 40 * s, y0 + 40 * s, 26 * s, color, "d")
        p.tri(x0 + size - 40 * s, y0 + 66 * s, 26 * s, color, "d")
    elif kind == "jump":
        p.tri(x0 + size - 40 * s, y0 + 40 * s, 26 * s, color, "u")
        p.tri(x0 + size - 40 * s, y0 + 66 * s, 26 * s, color, "u")
        for i in (-1, 0, 1):
            line((cx + i * 22 * s - 8 * s, y0 + 174 * s), (cx + i * 22 * s + 8 * s, y0 + 174 * s), color, 5 * s)


def _kind(target: str | None) -> tuple[str, float | None, str | None]:
    """題目 → (圖示種類, 目標角度, 左右)。"""
    if not target:
        return "stand", None, None
    if target in ("squat", "jump"):
        return target, None, None
    side, _, deg = target.partition("_")
    if deg.isdigit():
        return "arm", float(deg), side
    return "stand", None, None


def _screen_side(side: str, mirrored: bool) -> str:
    """玩家的左手在鏡像畫面中出現在左邊；不鏡像時在右邊。"""
    left_on_left = mirrored
    return "l" if (side == "left") == left_on_left else "r"


# ------------------------------------------------------------------ #
# 各區塊

def _top_bar(p: M._Pen, snapshot, ticks, fps, pose_status):
    p.rect(0, 0, 1280, 72, M.BG)
    p.rect(0, 72, 1280, 75, M.EDGE)
    n = snapshot["n_prompts"]
    idx = min(snapshot["prompt_idx"] + 1, n)
    p.text("STAGE", 28, 24, 12, M.MUTE)
    started = ticks and any(t != "todo" for t in ticks)
    p.text(f"{idx:02d}/{n}" if started else f"--/{n}", 28, 52, 26, M.PAPER)
    p.text("SCORE", 1252, 24, 12, M.MUTE, anchor="r")
    p.text(f"{snapshot['score']:02d}", 1252, 52, 30, M.YEL, anchor="r")
    size, gap = 22, 7
    total = n * size + (n - 1) * gap
    x = 640 - total / 2
    for i, t in enumerate(ticks):
        bx = x + i * (size + gap)
        col = {"ok": M.GRN, "miss": M.RED, "now": M.YEL}.get(t, M.EDGE)
        p.block(bx, 26, size, col, outline=M.PAPER if t == "now" else None)
    p.text(f"{fps:4.1f} FPS", 1252, 88, 10, M.DIM, anchor="r")
    if pose_status != "OK":
        msg = "看不到你，請站進畫面" if pose_status.startswith("No person") else "請往後退，讓肩膀入鏡"
        # 蓋在頂列的進度方塊上（不往下擋到頭部）
        p.rect(330, 6, 950, 66, M.RED)
        p.text(msg, 640, 36, 32, M.BG, anchor="c")


# 版面：畫面中間留給玩家看自己的動作；字卡是浮在左右兩側的街機卡片（和選單同一套語彙：
# 粗框 + 實色位移陰影 + 頂端標籤 + 點陣大字帶陰影），四角的取景框標出「站在這裡」的區域。
LEFT = (28, 292)       # 左卡：題目（圖示 + 動作名稱 + 提示）
RIGHT = (988, 1252)    # 右卡：倒數秒數與能量條 / GOOD! MISS! / 開局倒數
CARD_TOP = 112
ZONE = (318, 92, 962, 708)     # 中間淨空區（取景框）


def _split_name(name: str) -> list[str]:
    """「左手 135°」→ ["左手", "135°"]：窄卡裡分兩行、字更大。"""
    parts = name.split(" ", 1)
    return parts if len(parts) == 2 else [name]


def _wrap(p: M._Pen, text: str, size: int, width: float) -> list[str]:
    out, cur = [], ""
    for ch in text:
        if p.width(cur + ch, size) > width and cur:
            out.append(cur.strip())
            cur = ch
        else:
            cur += ch
    if cur.strip():
        out.append(cur.strip())
    return out


def _arcade_card(p: M._Pen, x0, y0, x1, y1, edge, shadow, tag=None, tag_fg=M.BG, fill=M.BG):
    """實色位移陰影 + 3px 粗框 + 壓在上緣的標籤（和選單的卡片、標題陰影同一套）。"""
    p.rect(x0 + 8, y0 + 8, x1 + 8, y1 + 8, shadow)
    p.rect(x0, y0, x1, y1, fill)
    for r in ((x0, y0, x1, y0 + 3), (x0, y1 - 3, x1, y1), (x0, y0, x0 + 3, y1), (x1 - 3, y0, x1, y1)):
        p.rect(*r, edge)
    if tag:
        tw = p.width(tag, 13)
        p.rect(x0 + 16, y0 - 14, x0 + 16 + tw + 20, y0 + 12, edge)
        p.text(tag, x0 + 26, y0 - 1, 13, tag_fg)


def _zone_brackets(p: M._Pen, color, length=44, t=5):
    """中間淨空區四角的取景框（街機準星風格）；答對 / 答錯時換顏色。"""
    x0, y0, x1, y1 = ZONE
    for cx, cy, dx, dy in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)):
        p.rect(min(cx, cx + dx * length), min(cy, cy + dy * t), max(cx, cx + dx * length), max(cy, cy + dy * t), color)
        p.rect(min(cx, cx + dx * t), min(cy, cy + dy * length), max(cx, cx + dx * t), max(cy, cy + dy * length), color)


def _left_card(p: M._Pen, tag, name, hint, *, kind, target_angle=None, screen_side="l",
               current_angle=None, edge=M.YEL, shadow=M.RED):
    x0, x1 = LEFT
    pic = 196
    lines = _split_name(name)
    size = 72 if len(lines) == 2 else 76
    for ln in lines:
        while p.width(ln, size) > x1 - x0 - 44 and size > 40:
            size -= 4
    parts = (hint if isinstance(hint, list) else _wrap(p, hint, 22, x1 - x0 - 44)) if hint else []
    name_h = len(lines) * size * 1.45
    y1 = CARD_TOP + 22 + pic + 12 + name_h + len(parts[:2]) * 32 + 20
    _arcade_card(p, x0, CARD_TOP, x1, y1, edge, shadow, tag)
    draw_pictogram(p, (x0 + x1) / 2 - pic / 2, CARD_TOP + 18, pic, kind, target_angle=target_angle,
                   screen_side=screen_side, current_angle=current_angle, color=edge)
    p.rect(x0 + 20, CARD_TOP + 22 + pic, x1 - 20, CARD_TOP + 25 + pic, M.EDGE)    # 分隔線
    y = CARD_TOP + 22 + pic + 12 + size * 0.7
    for i, ln in enumerate(lines):
        yy = y + i * size * 1.45
        # 「°」不是點陣字，帶陰影會疊成一團：數字帶陰影，度數符號單獨畫
        main, deg = (ln[:-1], "°") if ln.endswith("°") else (ln, "")
        w = p.text(main, x0 + 22, yy, size, M.PAPER, shadow=shadow, off=4)
        if deg:
            p.text(deg, x0 + 22 + w + 4, yy - size * 0.25, size * 0.6, M.PAPER)
    hy = y + (len(lines) - 1) * size * 1.45 + size * 0.75 + 18
    for i, part in enumerate(parts[:2]):
        p.text(part, x0 + 22, hy + i * 32, 22, edge if i == len(parts[:2]) - 1 and len(parts) > 1 else M.MUTE)


def _energy(p: M._Pen, x0, y, frac, col, n=8, size=22, gap=7):
    """能量條：n 格像素方塊，剩餘比例的格子亮起。"""
    lit = math.ceil(frac * n - 1e-6)
    for i in range(n):
        p.block(x0 + i * (size + gap), y, size, col if i < lit else M.EDGE)


def _right_timer(p: M._Pen, time_left_ms: int, total_ms: int):
    """右卡：大秒數（帶位移陰影）+ 能量條；最後 1.5 秒變朱紅、數字閃爍。"""
    x0, x1 = RIGHT
    urgent = time_left_ms <= URGENT_MS
    col = M.RED if urgent else M.YEL
    y1 = CARD_TOP + 236
    _arcade_card(p, x0, CARD_TOP, x1, y1, col, M.RED if not urgent else M.YEL, "TIME")
    cx = (x0 + x1) / 2
    if not urgent or M.blink(0.5):
        p.text(f"{time_left_ms / 1000:.1f}", cx, CARD_TOP + 96, 72, col, anchor="c",
               shadow=M.RED if not urgent else M.BG, off=6)
    p.text("SEC", cx, CARD_TOP + 158, 14, M.MUTE, anchor="c")
    frac = max(0.0, min(1.0, time_left_ms / total_ms)) if total_ms else 0
    n, size, gap = 8, 22, 7
    _energy(p, cx - (n * size + (n - 1) * gap) / 2, CARD_TOP + 186, frac, col, n, size, gap)


def _right_feedback(p: M._Pen, big: str, color, lines: list[str]):
    x0, x1 = RIGHT
    cx = (x0 + x1) / 2
    y1 = CARD_TOP + 236
    _arcade_card(p, x0, CARD_TOP, x1, y1, color, M.BG, "RESULT", fill=color)
    p.text(big, cx, CARD_TOP + 80, 48, M.PAPER, anchor="c", shadow=M.BG, off=5)
    for i, ln in enumerate(lines):
        p.text(ln, cx, CARD_TOP + 148 + i * 42, 30 if i == 0 else 22, M.BG, anchor="c")


# ------------------------------------------------------------------ #
# 主函式（和 ui.draw_game_hud 同參數，main.py 直接替換）

def draw_game_hud(frame, snapshot: dict, pose_status: str, fps: float,
                  landmarks=None, mirrored: bool = True, features=None) -> None:
    from game import GameState
    p = M._Pen(frame)
    state = snapshot["state"]
    target = snapshot["target"]

    # 身上的目標參考線（沿用 ui.draw_target_line）
    if state == GameState.PROMPT and landmarks is not None and target:
        kind, ang, side = _kind(target)
        if kind == "arm":
            ui.draw_target_line(frame, landmarks, "L" if side == "left" else "R", ang, mirrored)

    feedback = state == GameState.FEEDBACK and snapshot["results"]
    ok = feedback and snapshot["results"][-1]["result"] == "correct"
    _zone_brackets(p, (M.GRN if ok else M.RED) if feedback else M.PAPER)
    _top_bar(p, snapshot, ui._ticks(snapshot), fps, pose_status)

    if state == GameState.COUNTDOWN:
        secs = max(1, math.ceil(snapshot["time_left_ms"] / 1000))
        _left_card(p, "GET READY", "準備開始", ["自然站好", "手臂放下"], kind="stand")
        x0, x1 = RIGHT
        _arcade_card(p, x0, CARD_TOP, x1, CARD_TOP + 300, M.YEL, M.RED, "START IN")
        p.text(str(secs), (x0 + x1) / 2, CARD_TOP + 160, 170, M.PAPER, anchor="c", shadow=M.RED, off=10)
        return

    if state == GameState.PROMPT and target:
        kind, ang, side = _kind(target)
        cur = None
        hint = HINTS.get(target)
        if kind == "arm":
            cur = None if features is None else features.get(
                "L_shoulder_angle" if side == "left" else "R_shoulder_angle")
            if cur is not None and np.isfinite(cur):
                hint = [f"目前 {cur:.0f}°", f"目標 {int(ang)}°"]
            else:
                hint = ["手臂打直", "從側面舉起"]
        _left_card(p, "TARGET", label_zh(target), hint, kind=kind, target_angle=ang,
                   screen_side=_screen_side(side, mirrored) if side else "l", current_angle=cur)
        _right_timer(p, snapshot["time_left_ms"], snapshot.get("_total_ms", config.GAME_PROMPT_MS))
        return

    if feedback:
        r = snapshot["results"][-1]
        kind, ang, side = _kind(r["target"])
        color = M.GRN if ok else M.RED
        _left_card(p, "TARGET", label_zh(r["target"]), None, kind=kind, target_angle=ang,
                   screen_side=_screen_side(side, mirrored) if side else "l", edge=color, shadow=M.BG)
        if ok:
            rt = (r["reaction_time_ms"] or 0) / 1000
            _right_feedback(p, "GOOD!", color, [f"{rt:.2f} 秒", "+1 SCORE"])
        else:
            pred = r["predicted"]
            why = ["判成", label_zh(pred)] if pred and pred != "none" else ["沒判到", "動作"]
            _right_feedback(p, "MISS!", color, why)
        return

    if state == GameState.WAIT_NEUTRAL:
        _left_card(p, "NEXT", "放鬆站好", ["手臂放下", "回到站姿"], kind="stand",
                   edge=M.MUTE, shadow=M.EDGE)


# ------------------------------------------------------------------ #
# 20 題結束的結算（和選單的「關卡結算」同一個畫面）

RESULT_ACTIONS = {True: ("retry", "menu"), False: ("retry", "quit")}
_round_cache: dict = {"key": None, "img": None, "hits": None}


def draw_round_result(frame, results: list[dict], *, player: str = "", round_id: int = 1,
                      stamp: str | None = None, embedded: bool = False, selected: int = 0) -> M.Hits:
    """畫結算畫面，回傳兩張按鍵卡的點擊範圍（("key", 0) = 再玩一次，("key", 1) = 回選單 / 離開）。

    整張畫面約 80 ms，所以畫好就快取：同一回合、同一個選取、同一個閃爍相位直接貼上。"""
    key = (tuple((r["prompt_idx"], r["target"], r["result"], r["predicted"], r["reaction_time_ms"])
                 for r in results), round_id, stamp, player, embedded, selected,
           M.blink(), frame.shape)
    if _round_cache["key"] == key:
        frame[:] = _round_cache["img"]
        return _round_cache["hits"]
    from datetime import datetime

    import review
    session = review.Session(
        stamp=stamp or datetime.now().strftime("%Y%m%d_%H%M%S"), round_id=round_id, player=player,
        prompts=[review.Prompt(
            prompt_idx=r["prompt_idx"], target=r["target"], result=r["result"],
            predicted=r["predicted"] or "",
            reaction_time_s=(r["reaction_time_ms"] / 1000 if r["reaction_time_ms"] is not None else None),
            prompt_start_ms=r["prompt_start_ms"]) for r in results])
    keys = [("R", "再玩一次"), ("B", "回選單")] if embedded else [("R", "再玩一次"), ("Q", "離開")]
    hits = M.Hits()
    M.draw_result(frame, hits, session=session, keys=keys, selected=selected)
    _round_cache.update(key=key, img=frame.copy(), hits=hits)
    return hits


def result_action(key: str | None, selected: int, embedded: bool) -> tuple[int, str | None]:
    """結算畫面的按鍵（已用 app.norm_key 正規化）→ (新的選取, 動作)。動作：retry / menu / quit / None。"""
    actions = RESULT_ACTIONS[embedded]
    if key in ("up", "down", "left", "right", "tab"):
        return (selected + 1) % len(actions), None
    if key in ("enter", "space"):
        return selected, actions[selected]
    if key == "r":
        return 0, "retry"
    if key == "b" and embedded:
        return 1, "menu"
    if key in ("q", "esc"):
        return selected, "quit"
    return selected, None
