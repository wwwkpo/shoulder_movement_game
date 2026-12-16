"""畫面繪製（M1–M4，視覺系統重製）。

設計原則
- 單一色系：墨黑 INK、紙白 PAPER、灰 MUTE，加上兩個有語意的顏色
  ACCENT（朱紅：目標、逾時、警告）與 OK（鼠尾草綠：完成、通過）。
- 不用漸層、發光、半透明玻璃；面板一律實心，文字靠面板底色保證可讀。
- 每個視覺元素都要傳遞資訊：頂部細條 = 題號 / 分數 / FPS / 追蹤狀態，
  20 格進度 = 每題結果，底部時間軸 = 剩餘秒數，面板左側色條 = 目前狀態。
- 尺寸以畫面高度 / 720 縮放，鏡頭解析度不同版面比例不變。

順序很重要：
1. 骨架等「貼在身體上」的圖形畫在原始影格上
2. 需要鏡像時整張翻轉
3. 文字與面板最後才畫，否則文字也會被左右翻轉
"""
import math

import numpy as np
import cv2

from pose import (
    L_ELBOW, L_HIP, L_KNEE, L_SHOULDER, L_WRIST,
    R_ELBOW, R_HIP, R_KNEE, R_SHOULDER, R_WRIST,
    SKELETON_CONNECTIONS,
)

# ------------------------------------------------------------------ #
# 色票（BGR）
# ------------------------------------------------------------------ #
INK = (22, 18, 17)          # 面板底色 #111216
RULE = (66, 60, 58)         # 分隔線、未完成的格子 #3A3C42
PAPER = (230, 237, 240)     # 主要文字 #F0EDE6
MUTE = (142, 148, 150)      # 次要文字 #969490
ACCENT = (45, 84, 242)      # 朱紅 #F2542D：目標 / 逾時 / 警告
OK = (160, 200, 127)        # 鼠尾草綠 #7FC8A0：完成 / 通過

# 舊程式碼的名稱，對應到新色票（避免其他模組一次全改）
WHITE, BLACK = PAPER, INK
GREEN, RED = OK, ACCENT
YELLOW = CYAN = PAPER
ORANGE = ACCENT

BOTTOM_MSG_OFFSET = 110     # 舊版底部訊息位置，保留給相容用

# 在關節旁標示角度：特徵名稱 -> 關節索引
ANGLE_LABELS = {
    "L_shoulder_angle": L_SHOULDER, "R_shoulder_angle": R_SHOULDER,
    "L_elbow_angle": L_ELBOW, "R_elbow_angle": R_ELBOW,
    "L_knee_angle": L_KNEE, "R_knee_angle": R_KNEE,
}
SHOULDER_ANGLES = ("L_shoulder_angle", "R_shoulder_angle")

# 題目標籤的中文顯示文字
_LABEL_ZH: dict[str, str] = {
    "left_45":   "左手 45°",  "left_90":   "左手 90°",
    "left_135":  "左手 135°", "left_180":  "左手 180°",
    "right_45":  "右手 45°",  "right_90":  "右手 90°",
    "right_135": "右手 135°", "right_180": "右手 180°",
    "squat":     "蹲下",      "jump":      "跳躍",
    "none":      "放鬆站好",
}

# 每種題目給玩家的動作提示（來自操作說明：手臂打直、一次一隻手、原地小跳）
_HINT_ZH: dict[str, str] = {
    "squat": "蹲到肩膀明顯下降，維持一下",
    "jump": "原地連續小跳",
}


def label_zh(label: str) -> str:
    """回傳標籤對應的中文顯示文字。"""
    return _LABEL_ZH.get(label, label)


def _scale(frame) -> float:
    return max(0.6, frame.shape[0] / 720.0)


# ------------------------------------------------------------------ #
# 字型
# ------------------------------------------------------------------ #
_FONT_CACHE: dict[tuple, object] = {}
_PATHS: dict[str, str | None] = {}
_FONT_SEARCHED = False


def _first_existing(candidates) -> str | None:
    import os
    return next((p for p in candidates if os.path.isfile(p)), None)


def find_font_path() -> str | None:
    """回傳中文字型路徑；都沒有時回傳 None（只找一次）。"""
    global _FONT_SEARCHED
    if not _FONT_SEARCHED:
        import config
        _PATHS["cjk"] = _first_existing(config.FONT_CANDIDATES)
        _PATHS["cjk_b"] = _first_existing(getattr(config, "FONT_BOLD_CANDIDATES", [])) or _PATHS["cjk"]
        _PATHS["num"] = _first_existing(getattr(config, "FONT_NUM_CANDIDATES", [])) or _PATHS["cjk_b"]
        _FONT_SEARCHED = True
        if _PATHS["cjk"] is None:
            print("[ui] 找不到中文字型，畫面文字退回英文；請在 config.FONT_CANDIDATES 加入字型路徑")
    return _PATHS["cjk"]


def _is_latin(text: str) -> bool:
    return all(ord(c) < 0x2E80 for c in text)


def _get_font(size: int, bold: bool = False, num: bool = False):
    """依 (字級, 粗細, 是否數字字型) 快取；找不到字型時回傳 None。"""
    find_font_path()
    key = (size, bold, num)
    if key not in _FONT_CACHE:
        from PIL import ImageFont
        path = _PATHS["num"] if num else (_PATHS["cjk_b"] if bold else _PATHS["cjk"])
        font = None
        if path:
            try:
                font = ImageFont.truetype(path, size)
                if num and path.lower().endswith("bahnschrift.ttf"):
                    try:   # DIN 風格可變字型：粗體或一般
                        font.set_variation_by_axes([650 if bold else 450, 100])
                    except Exception:
                        pass
            except (IOError, OSError):
                font = None
        _FONT_CACHE[key] = font
    return _FONT_CACHE[key]


def _pick(text: str, size: int, bold: bool, num: bool):
    """含中文的字串一律用中文字型；純英數且 num=True 才用數字字型。"""
    use_num = num and _is_latin(text)
    return _get_font(max(8, int(size)), bold, use_num)


def _advance(font, ch: str) -> float:
    return font.getlength(ch)


def _pixel_font(size: int):
    """街機點陣字（只有英數）；找不到檔案時回傳 None。"""
    key = ("px", size)
    if key not in _FONT_CACHE:
        import config
        from PIL import ImageFont
        try:
            _FONT_CACHE[key] = ImageFont.truetype(str(config.PIXEL_FONT_PATH), size)
        except (IOError, OSError, AttributeError):
            _FONT_CACHE[key] = None
    return _FONT_CACHE[key]


def _pixel_runs(text: str, size: int):
    """把字串切成 (片段, 字型, 垂直位移)：英數用點陣字，其餘（中文、箭頭）用粗體中文字型。
    兩種字型的字身高度不同，以字形墨跡的垂直中心對齊到 size / 2。"""
    px = _pixel_font(size)
    runs: list[list] = []
    def _ascii(c):
        return 32 < ord(c) < 127
    for i, ch in enumerate(text):
        use_px = px is not None and 32 <= ord(ch) < 127
        if ch == " " and use_px:
            # 點陣字的空白是整個字寬；夾在中文旁邊時改用中文字型的窄空白，避免「左手   135」的大縫
            prev = text[i - 1] if i > 0 else ""
            nxt = text[i + 1] if i + 1 < len(text) else ""
            use_px = (not prev or _ascii(prev) or prev == " ") and (not nxt or _ascii(nxt) or nxt == " ")
        if runs and runs[-1][1] == use_px:
            runs[-1][0] += ch
        else:
            runs.append([ch, use_px])
    out = []
    for seg, use_px in runs:
        font = px if use_px else _get_font(max(8, int(size * 1.15)), True, False)
        if font is None:
            out.append((seg, None, 0))
            continue
        ref = "A" if use_px else "中"
        b = font.getbbox(ref)
        dy = int(round(size / 2 - (b[1] + b[3]) / 2))
        out.append((seg, font, dy))
    return out


def _run_width(seg: str, font, size: int, tracking: float) -> float:
    if font is None:
        return len(seg) * size * 0.6
    if tracking:
        return sum(_advance(font, c) + tracking for c in seg)
    return font.getlength(seg)


def text_width(text: str, size: int, bold: bool = False, num: bool = False,
               tracking: float = 0, pixel: bool = False) -> int:
    if pixel:
        size = max(8, int(size))
        total = sum(_run_width(seg, f, size, tracking) for seg, f, _ in _pixel_runs(text, size))
        return int(total - (tracking if tracking else 0))
    font = _pick(text, size, bold, num)
    if font is None:
        return int(len(text) * size * 0.5)
    if tracking:
        return int(sum(_advance(font, c) + tracking for c in text) - tracking)
    return int(font.getlength(text))


def text_width_pil(text: str, font_size: int) -> int:
    """相容舊介面。"""
    return text_width(text, font_size)


def _blit(frame, text: str, x: float, y: float, font, color, tracking: float = 0) -> None:
    """用 PIL 在 (x, y)（字行上緣）畫一段文字；只轉換文字所在的小區域。"""
    from PIL import Image, ImageDraw
    w = int(_run_width(text, font, 0, tracking)) + 1
    asc, desc = font.getmetrics()
    fh, fw = frame.shape[:2]
    x0, y0 = max(0, int(x) - 2), max(0, int(y) - 2)
    x1, y1 = min(fw, int(x) + w + 4), min(fh, int(y) + asc + desc + 4)
    if x1 <= x0 or y1 <= y0:
        return
    roi = frame[y0:y1, x0:x1]
    img = Image.fromarray(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(img)
    fill = (color[2], color[1], color[0])
    ox, oy = int(x) - x0, int(y) - y0
    if tracking:
        for c in text:
            d.text((ox, oy), c, font=font, fill=fill)
            ox += _advance(font, c) + tracking
    else:
        d.text((ox, oy), text, font=font, fill=fill)
    frame[y0:y1, x0:x1] = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def draw_text(frame, text: str, x: int, y: int, color=PAPER, size: int = 24,
              bold: bool = False, num: bool = False, anchor: str = "l",
              tracking: float = 0, base: bool = False, pixel: bool = False) -> int:
    """在 (x, y) 畫文字，y 為字行上緣（base=True 時為基線，數字與中文並排時用）。
    anchor: l / c / r。回傳文字寬度。
    pixel=True：英數用街機點陣字、中文用粗體，混排時垂直置中對齊（選單用）。
    只轉換文字所在的小區域（不轉整張影格），所以一幀畫幾十段文字也不會拖慢 FPS。
    """
    if not text or not text.strip():
        return 0
    size = max(8, int(size))
    w = text_width(text, size, bold, num, tracking, pixel=pixel)
    if anchor == "c":
        x = int(x - w / 2)
    elif anchor == "r":
        x = int(x - w)
    if pixel:
        cx = float(x)
        for seg, font, dy in _pixel_runs(text, size):
            if font is None:
                cv2.putText(frame, seg.encode("ascii", "ignore").decode("ascii"),
                            (int(cx), int(y + size)), cv2.FONT_HERSHEY_SIMPLEX,
                            size / 32, color, 1, cv2.LINE_AA)
            else:
                _blit(frame, seg, cx, y + dy, font, color, tracking)
            cx += _run_width(seg, font, size, tracking)
        return w
    font = _pick(text, size, bold, num)
    if base and font is not None:
        y = y - font.getmetrics()[0]
    if font is None:      # 沒有字型：退回 cv2（只顯示 ASCII）
        ascii_text = text.encode("ascii", "ignore").decode("ascii")
        cv2.putText(frame, ascii_text, (int(x), int(y + size)), cv2.FONT_HERSHEY_SIMPLEX,
                    size / 32, color, 1 if size < 28 else 2, cv2.LINE_AA)
        return w
    _blit(frame, text, x, y, font, color, tracking)
    return w


def put_text_pil(frame, text: str, org: tuple[int, int], color=PAPER,
                 font_size: int = 28, center: bool = False):
    """相容舊介面：org 為左上角，center=True 時 org[0] 為水平中心。文字下方墊實心底。"""
    if not text.strip():
        return
    w = text_width(text, font_size, bold=True)
    x = org[0] - w // 2 if center else org[0]
    pad = max(4, font_size // 5)
    cv2.rectangle(frame, (x - pad, org[1] - pad // 2),
                  (x + w + pad, org[1] + int(font_size * 1.35) + pad // 2), INK, -1)
    draw_text(frame, text, x, org[1], color, font_size, bold=True)


def put_text(frame, text, org, color=PAPER, scale=0.6, thickness=1, box: bool = True):
    """相容舊介面（英數除錯文字）：org 為基線左端。"""
    size = int(scale * 30)
    x, y = org
    w = text_width(text, size, num=True)
    if box:
        cv2.rectangle(frame, (x - 4, y - size - 2), (x + w + 4, y + int(size * 0.35) + 2), INK, -1)
    draw_text(frame, text, x, y - size, color, size, num=True)


# ------------------------------------------------------------------ #
# 骨架與參考線
# ------------------------------------------------------------------ #

def draw_skeleton(frame, landmarks, visibility_threshold):
    """細紙白線，外圈墊墨色描邊（任何背景都看得見）；看不清楚的關節用朱紅圈標示。"""
    pts = lambda i: tuple(int(v) for v in landmarks[i, :2])
    vis = lambda i: landmarks[i, 3] >= visibility_threshold
    segs = [(i, j) for i, j in SKELETON_CONNECTIONS if vis(i) and vis(j)]
    for i, j in segs:
        cv2.line(frame, pts(i), pts(j), INK, 6, cv2.LINE_AA)
    for i, j in segs:
        cv2.line(frame, pts(i), pts(j), PAPER, 2, cv2.LINE_AA)
    for idx in {k for pair in SKELETON_CONNECTIONS for k in pair}:
        if vis(idx):
            cv2.circle(frame, pts(idx), 6, INK, -1, cv2.LINE_AA)
            cv2.circle(frame, pts(idx), 4, PAPER, -1, cv2.LINE_AA)
        else:
            cv2.circle(frame, pts(idx), 6, ACCENT, 2, cv2.LINE_AA)


def draw_angle_labels(frame, landmarks, features, mirrored, names=None):
    """在關節旁標角度（要在翻轉之後呼叫，所以自己換算鏡像座標）。names 指定要標哪幾個。"""
    w = frame.shape[1]
    s = _scale(frame)
    size = int(15 * s)
    for name, idx in ANGLE_LABELS.items():
        if names is not None and name not in names:
            continue
        v = features.get(name)
        if v is None or not np.isfinite(v):
            continue
        x, y = landmarks[idx, :2]
        if mirrored:
            x = w - x
        txt = f"{v:.0f}°"
        tw = text_width(txt, size, bold=True, num=True)
        bx, by = int(x) + 10, int(y) - size - 8
        cv2.rectangle(frame, (bx - 5, by - 3), (bx + tw + 5, by + int(size * 1.3) + 3), INK, -1)
        draw_text(frame, txt, bx, by, PAPER, size, bold=True, num=True)


def draw_target_line(frame, landmarks, side: str,
                     target_angle_deg: float, mirrored: bool) -> None:
    """在對應肩膀畫目標角度參考線（已翻轉的 frame 上呼叫）。

    side             : "L" 或 "R"
    target_angle_deg : 0=手臂下垂, 90=水平, 180=垂直舉高
    landmarks        : 原始（未翻轉）像素座標 (33, 4)

    參考線：起點＝肩膀，方向＝肩→髖單位向量往身體外側旋轉目標角度，
    長度＝上臂＋前臂；末端用空心圈標出手腕該到的位置並註明角度。
    """
    if side == "L":
        sh_idx, hip_idx, elbow_idx, wrist_idx = L_SHOULDER, L_HIP, L_ELBOW, L_WRIST
    else:
        sh_idx, hip_idx, elbow_idx, wrist_idx = R_SHOULDER, R_HIP, R_ELBOW, R_WRIST

    p_sh = landmarks[sh_idx, :2]
    p_hip = landmarks[hip_idx, :2]
    p_elbow = landmarks[elbow_idx, :2]
    p_wrist = landmarks[wrist_idx, :2]

    arm_len = np.linalg.norm(p_elbow - p_sh) + np.linalg.norm(p_wrist - p_elbow)
    if arm_len < 1:
        return
    v = p_hip - p_sh
    vn = np.linalg.norm(v)
    if vn < 1:
        return
    v = v / vn

    alpha = math.radians(target_angle_deg)
    cos_a, sin_a = math.cos(alpha), math.sin(alpha)
    if side == "L":
        ref = np.array([v[0] * cos_a + v[1] * sin_a, -v[0] * sin_a + v[1] * cos_a])
    else:
        ref = np.array([v[0] * cos_a - v[1] * sin_a, v[0] * sin_a + v[1] * cos_a])
    end = p_sh + ref * arm_len

    W = frame.shape[1]
    sx = (W - p_sh[0]) if mirrored else p_sh[0]
    ex = (W - end[0]) if mirrored else end[0]
    p1, p2 = (int(sx), int(p_sh[1])), (int(ex), int(end[1]))
    s = _scale(frame)

    cv2.line(frame, p1, p2, INK, int(8 * s), cv2.LINE_AA)
    cv2.line(frame, p1, p2, ACCENT, max(3, int(4 * s)), cv2.LINE_AA)
    r = int(12 * s)
    cv2.circle(frame, p2, r + 3, INK, -1, cv2.LINE_AA)
    cv2.circle(frame, p2, r, ACCENT, max(3, int(4 * s)), cv2.LINE_AA)

    # 角度註記放在末端外側（遠離身體的一邊）
    size = int(16 * s)
    txt = f"{target_angle_deg:.0f}°"
    tw = text_width(txt, size, bold=True, num=True)
    away = -1 if (p2[0] < p1[0]) else 1
    tx = p2[0] + away * (r + 10) - (tw if away < 0 else 0)
    ty = p2[1] - size // 2
    cv2.rectangle(frame, (tx - 5, ty - 3), (tx + tw + 5, ty + int(size * 1.3) + 3), ACCENT, -1)
    draw_text(frame, txt, tx, ty, INK, size, bold=True, num=True)


# ------------------------------------------------------------------ #
# 共用元件：頂部資訊列、底部面板、時間軸
# ------------------------------------------------------------------ #

def _strip_height(frame) -> int:
    return int(64 * _scale(frame))


def _cell_size(frame, label, value, suffix=None):
    s = _scale(frame)
    lw = text_width(label, int(11 * s), tracking=2 * s)
    vw = text_width(value, int(28 * s), bold=True, num=True)
    if suffix:
        vw += int(6 * s) + text_width(suffix, int(16 * s), num=True)
    return max(lw, vw)


def _draw_cell(frame, x, label, value, color=PAPER, suffix=None, anchor="l"):
    """資訊格：上方小型大寫標籤、下方大數字。anchor="r" 時 x 為右緣。"""
    s = _scale(frame)
    w = _cell_size(frame, label, value, suffix)
    x0 = x if anchor == "l" else x - w
    draw_text(frame, label, x0, int(10 * s), MUTE, int(11 * s), tracking=2 * s)
    vs = int(28 * s)
    vw = draw_text(frame, value, x0, int(24 * s), color, vs, bold=True, num=True)
    if suffix:
        f1, f2 = _get_font(vs, True, True), _get_font(int(16 * s), False, True)
        dy = (f1.getmetrics()[0] - f2.getmetrics()[0]) if (f1 and f2) else int(8 * s)
        draw_text(frame, suffix, x0 + vw + int(6 * s), int(24 * s) + dy, MUTE, int(16 * s), num=True)
    return w


def _norm_cell(cell):
    label, value, *rest = cell
    color = rest[0] if len(rest) > 0 and rest[0] else PAPER
    suffix = rest[1] if len(rest) > 1 else None
    return label, value, color, suffix


def draw_top_strip(frame, left, right, ticks=None):
    """頂部實心資訊列。

    left / right : [(標籤, 值, 顏色, 後綴)] 左側由左往右、右側由右往左排列
    ticks        : 每題結果的清單 "ok" / "miss" / "now" / "todo"，畫在中段
    """
    s = _scale(frame)
    h, w = frame.shape[:2]
    sh = _strip_height(frame)
    cv2.rectangle(frame, (0, 0), (w, sh), INK, -1)
    cv2.line(frame, (0, sh), (w, sh), RULE, 1)

    pad, gap = int(24 * s), int(34 * s)
    x = pad
    for cell in left:
        label, value, color, suffix = _norm_cell(cell)
        x += _draw_cell(frame, x, label, value, color, suffix) + gap
    left_end = x
    x = w - pad
    for cell in right:
        label, value, color, suffix = _norm_cell(cell)
        x -= _draw_cell(frame, x, label, value, color, suffix, anchor="r") + gap
    right_start = x

    if ticks:
        n = len(ticks)
        x0, x1 = left_end, right_start
        if x1 - x0 > n * 6:
            gap_t = max(2, int(4 * s))
            seg = (x1 - x0 - gap_t * (n - 1)) / n
            th = int(10 * s)
            cy = sh // 2
            color_of = {"ok": OK, "miss": ACCENT, "now": PAPER, "todo": RULE}
            for i, t in enumerate(ticks):
                a = int(x0 + i * (seg + gap_t))
                b = int(a + seg)
                hh = th if t != "now" else th + int(8 * s)
                cv2.rectangle(frame, (a, cy - hh // 2), (b, cy + hh // 2), color_of[t], -1)


def draw_time_axis(frame, time_left_ms: int, total_ms: int) -> None:
    """底部時間軸：實心細條表示剩餘比例，每整秒一格刻度；剩 1/4 以內改朱紅。"""
    h, w = frame.shape[:2]
    bh = max(6, int(10 * _scale(frame)))
    ratio = max(0.0, min(1.0, time_left_ms / max(total_ms, 1)))
    cv2.rectangle(frame, (0, h - bh), (w, h), INK, -1)
    color = ACCENT if ratio <= 0.25 else PAPER
    if ratio > 0:
        cv2.rectangle(frame, (0, h - bh), (int(w * ratio), h), color, -1)
    for k in range(1, int(total_ms // 1000)):
        x = int(w * k * 1000 / total_ms)
        cv2.line(frame, (x, h - bh), (x, h), INK, 2)


def draw_countdown_bar(frame, time_left_ms: int, total_ms: int) -> None:
    """相容舊名稱。"""
    draw_time_axis(frame, time_left_ms, total_ms)


def draw_panel(frame, label: str, main: str, sub: str | None = None, *,
               tone: str = "info", side=None, side_label: str = "SEC",
               fill: str = "ink", progress: float | None = None, bottom_inset: int = 0):
    """左下角資訊面板：小標籤 / 主文字 / 補充說明 / 右側數值，左緣色條表示狀態。

    tone : info（紙白）/ ok（綠）/ warn（朱紅）/ idle（灰）決定左緣色條
    fill : ink（深底、紙白字）/ ok、warn（整塊上色、墨色字，用於回饋）
    side : 右側大數字（例如剩餘秒數）
    progress : 0~1，面板下緣的細進度條（例如取景合格累計）
    bottom_inset : 與畫面下緣的距離（有時間軸時避開）
    """
    s = _scale(frame)
    h, w = frame.shape[:2]
    rule_color = {"info": PAPER, "ok": OK, "warn": ACCENT, "idle": MUTE}[tone]
    bg = {"ink": INK, "ok": OK, "warn": ACCENT}[fill]
    fg = PAPER if fill == "ink" else INK
    fg2 = MUTE if fill == "ink" else INK

    pad = int(28 * s)
    main_size, sub_size, label_size = int(50 * s), int(17 * s), int(11 * s)
    mw = text_width(main, main_size, bold=True)
    max_main = min(w - pad * 2 - (int(150 * s) if side else 0), int(w * 0.5))
    while mw > max_main and main_size > int(20 * s):     # 長訊息自動縮小字級以免撐滿畫面
        main_size -= 2
        mw = text_width(main, main_size, bold=True)
    sw = text_width(sub, sub_size) if sub else 0
    side_w = text_width(side, int(46 * s), bold=True, num=True) + int(8 * s) if side else 0
    pw = max(int(420 * s), pad * 2 + max(mw, sw) + (side_w + int(40 * s) if side else 0))
    pw = min(pw, w)
    ph = int(150 * s)
    y1 = h - bottom_inset
    x0, y0 = 0, y1 - ph
    cv2.rectangle(frame, (x0, y0), (x0 + pw, y1), bg, -1)
    if fill == "ink":
        cv2.rectangle(frame, (x0, y0), (x0 + int(8 * s), y1), rule_color, -1)

    tx = x0 + pad + (int(8 * s) if fill == "ink" else 0)
    draw_text(frame, label, tx, y0 + int(18 * s), fg2, label_size, tracking=2.5 * s)
    draw_text(frame, main, tx, y0 + int(40 * s) + (int(50 * s) - main_size) // 2, fg, main_size, bold=True)
    if sub:
        draw_text(frame, sub, tx, y0 + int(108 * s), fg2 if fill == "ink" else INK, sub_size)
    if side:
        sx = x0 + pw - pad
        draw_text(frame, side, sx, y0 + int(28 * s), fg, int(46 * s), bold=True, num=True, anchor="r")
        draw_text(frame, side_label, sx, y0 + int(84 * s), fg2, label_size, tracking=2.5 * s, anchor="r")
    if progress is not None:
        bw = int((pw - 0) * max(0.0, min(1.0, progress)))
        cv2.rectangle(frame, (x0, y1 - int(6 * s)), (x0 + pw, y1), RULE, -1)
        if bw > 0:
            cv2.rectangle(frame, (x0, y1 - int(6 * s)), (x0 + bw, y1), OK, -1)


def draw_message(frame, label: str, text: str, sub: str | None = None,
                 tone: str = "info", progress: float | None = None):
    """通用底部訊息（校正、取景、判定結果…），用 draw_panel 的簡化版。"""
    draw_panel(frame, label, text, sub, tone=tone, progress=progress)


def draw_guide_line(frame, y: int, label: str, color=ACCENT) -> None:
    """水平虛線 + 標籤：表示「預估位置」（取景檢查用）。"""
    h, w = frame.shape[:2]
    if not 0 <= y < h:
        return
    s = _scale(frame)
    dash = int(14 * s)
    for x in range(0, w, dash * 2):
        cv2.line(frame, (x, y), (min(w, x + dash), y), color, 2, cv2.LINE_AA)
    size = int(13 * s)
    tw = text_width(label, size)
    ty = y - int(size * 1.3) - 6 if y > size * 3 else y + 6
    x = int(24 * s)
    cv2.rectangle(frame, (x - 6, ty - 3), (x + tw + 6, ty + int(size * 1.4) + 3), INK, -1)
    draw_text(frame, label, x, ty, color, size)


def draw_frame_bounds(frame, margin_frac: float, ok: bool) -> None:
    """取景邊界框：合格綠、不合格朱紅。"""
    h, w = frame.shape[:2]
    mx, my = int(margin_frac * w), int(margin_frac * h)
    cv2.rectangle(frame, (mx, my), (w - mx, h - my), OK if ok else ACCENT, 2)


# ------------------------------------------------------------------ #
# 遊戲畫面
# ------------------------------------------------------------------ #

def _pose_cell(pose_status: str):
    if pose_status == "OK":
        return ("TRACKING", "OK", OK, None)
    short = "NO PERSON" if pose_status.startswith("No person") else "STEP BACK"
    return ("TRACKING", short, ACCENT, None)


def _ticks(snapshot) -> list[str]:
    from game import GameState
    n = snapshot["n_prompts"]
    res = snapshot["results"]
    out = []
    for i in range(n):
        if i < len(res):
            out.append("ok" if res[i]["result"] == "correct" else "miss")
        elif i == len(res) and snapshot["state"] != GameState.RESULT and snapshot["state"] != GameState.COUNTDOWN:
            out.append("now")
        else:
            out.append("todo")
    return out


def draw_game_hud(frame, snapshot: dict, pose_status: str, fps: float,
                  landmarks=None, mirrored: bool = True, features=None) -> None:
    """遊戲主畫面：頂部資訊列、題目面板、參考線、時間軸。features 用來顯示目前肩角。"""
    import config
    from game import GameState
    s = _scale(frame)
    h, w = frame.shape[:2]
    state = snapshot["state"]
    target = snapshot["target"]
    n = snapshot["n_prompts"]
    idx = min(snapshot["prompt_idx"] + 1, n)

    left = [("QUESTION", f"{idx:02d}" if state != GameState.COUNTDOWN else "--", PAPER, f"/ {n}"),
            ("SCORE", f"{snapshot['score']:02d}", PAPER, None)]
    right = [_pose_cell(pose_status), ("FPS", f"{fps:4.1f}", PAPER, None)]
    # 參考線與角度標籤先畫（在資訊列與面板之下）
    if state == GameState.PROMPT and landmarks is not None and target:
        if target.startswith("left_") and target[5:].isdigit():
            draw_target_line(frame, landmarks, "L", float(target[5:]), mirrored)
        elif target.startswith("right_") and target[6:].isdigit():
            draw_target_line(frame, landmarks, "R", float(target[6:]), mirrored)
    draw_top_strip(frame, left, right, _ticks(snapshot))

    if state == GameState.COUNTDOWN:
        secs = math.ceil(snapshot["time_left_ms"] / 1000)
        pw, ph = int(380 * s), int(270 * s)
        x0, y0 = (w - pw) // 2, (h - ph) // 2 + int(20 * s)
        cv2.rectangle(frame, (x0, y0), (x0 + pw, y0 + ph), INK, -1)
        cv2.rectangle(frame, (x0, y0), (x0 + pw, y0 + int(6 * s)), ACCENT, -1)
        draw_text(frame, "GET READY", w // 2, y0 + int(28 * s), MUTE, int(12 * s),
                  anchor="c", tracking=3 * s)
        draw_text(frame, str(secs), w // 2, y0 + int(54 * s), PAPER, int(170 * s),
                  bold=True, num=True, anchor="c")
        draw_text(frame, "自然站好，手臂放下", w // 2, y0 + ph - int(42 * s), MUTE, int(18 * s), anchor="c")
        return

    if state in (GameState.PROMPT, GameState.FEEDBACK, GameState.WAIT_NEUTRAL):
        bar_h = max(6, int(10 * s))
        secs_left = f"{snapshot['time_left_ms'] / 1000:.1f}"
        if state == GameState.PROMPT and target:
            sub = _HINT_ZH.get(target)
            if sub is None and features is not None:
                side, deg = target.split("_")
                cur = features.get("L_shoulder_angle" if side == "left" else "R_shoulder_angle")
                if cur is not None and np.isfinite(cur):
                    sub = f"目前 {cur:.0f}°　目標 {deg}°"
                else:
                    sub = f"目標 {deg}°，手臂打直從側面舉起"
            draw_panel(frame, "TARGET", label_zh(target), sub, tone="warn",
                       side=secs_left, bottom_inset=bar_h)
            draw_time_axis(frame, snapshot["time_left_ms"],
                           snapshot.get("_total_ms", config.GAME_PROMPT_MS))
        elif state == GameState.FEEDBACK and snapshot["results"]:
            r = snapshot["results"][-1]
            if r["result"] == "correct":
                rt = r["reaction_time_ms"] / 1000 if r["reaction_time_ms"] is not None else 0
                draw_panel(frame, "RESULT", "完成", f"{label_zh(r['target'])}　反應 {rt:.2f} 秒",
                           fill="ok", bottom_inset=bar_h)
            else:
                pred = r["predicted"]
                hint = f"最常被判成：{label_zh(pred)}" if pred and pred != "none" else "沒有偵測到目標動作"
                draw_panel(frame, "RESULT", "逾時", f"{label_zh(r['target'])}　{hint}",
                           fill="warn", bottom_inset=bar_h)
            cv2.rectangle(frame, (0, h - bar_h), (w, h), INK, -1)
        else:
            draw_panel(frame, "NEXT", "放鬆站好", "回到站姿後出下一題", tone="idle", bottom_inset=bar_h)
            cv2.rectangle(frame, (0, h - bar_h), (w, h), INK, -1)


def draw_result_screen(frame, results: list[dict], embedded: bool = False) -> None:
    """結果畫面：實心深底。左：總分與統計；右：20 題逐題的反應時間。
    embedded=True（從選單啟動）時 Q 改為「回選單」。"""
    import config
    from collections import Counter
    s = _scale(frame)
    h, w = frame.shape[:2]
    frame[:] = INK

    n_total = len(results)
    n_correct = sum(1 for r in results if r["result"] == "correct")
    acc = n_correct / n_total * 100 if n_total else 0
    rts = [r["reaction_time_ms"] / 1000 for r in results
           if r["result"] == "correct" and r["reaction_time_ms"] is not None]
    avg_rt = sum(rts) / len(rts) if rts else 0
    slow = max(rts) if rts else 0

    sh = _strip_height(frame)
    cv2.line(frame, (0, sh), (w, sh), RULE, 1)
    draw_text(frame, "ROUND COMPLETE", int(24 * s), int(22 * s), MUTE, int(12 * s), tracking=3 * s)
    draw_text(frame, "本回合成績", int(24 * s) + text_width("ROUND COMPLETE", int(12 * s), tracking=3 * s) + int(18 * s),
              int(18 * s), PAPER, int(20 * s), bold=True)

    # ---- 左欄 ----
    lx = int(24 * s)
    ly = sh + int(26 * s)
    draw_text(frame, "SCORE", lx, ly, MUTE, int(11 * s), tracking=2 * s)
    big = int(190 * s)
    bw = draw_text(frame, f"{n_correct:02d}", lx, ly + int(10 * s), PAPER, big, bold=True, num=True)
    draw_text(frame, f"/ {n_total}", lx + bw + int(10 * s), ly + int(10 * s) + int(big * 0.55),
              MUTE, int(48 * s), num=True)

    colw = int(w * 0.34)
    ry = ly + int(10 * s) + int(big * 1.25)
    rows = [("正確率", f"{acc:.0f}%"),
            ("平均反應", f"{avg_rt:.2f} 秒" if rts else "—"),
            ("最慢完成", f"{slow:.2f} 秒" if rts else "—")]
    errs = Counter(r["predicted"] for r in results if r["result"] == "timeout" and r["predicted"] != "none")
    if errs:
        lab, cnt = errs.most_common(1)[0]
        rows.append(("最常誤判", f"{label_zh(lab)} × {cnt}"))
    rh = int(38 * s)
    for k, (a, b) in enumerate(rows):
        y = ry + k * rh
        cv2.line(frame, (lx, y), (lx + colw, y), RULE, 1)
        by_ = y + int(27 * s)
        draw_text(frame, a, lx, by_, MUTE, int(16 * s), base=True)
        draw_text(frame, b, lx + colw, by_, PAPER, int(20 * s), bold=True, num=True, anchor="r", base=True)

    # ---- 右欄：逐題反應時間 ----
    tx0 = lx + colw + int(56 * s)
    tx1 = w - int(24 * s)
    ty0 = sh + int(26 * s)
    draw_text(frame, "QUESTION TRACE", tx0, ty0, MUTE, int(11 * s), tracking=2 * s)
    draw_text(frame, f"反應時間　0 – {config.GAME_PROMPT_MS / 1000:.0f} 秒", tx1, ty0 - int(2 * s),
              MUTE, int(13 * s), anchor="r")
    top = ty0 + int(26 * s)
    bottom = h - int(60 * s)
    row_h = (bottom - top) / max(n_total, 1)
    fs = max(10, min(int(16 * s), int(row_h * 0.62)))
    idx_w = int(34 * s)
    lab_w = int(110 * s)
    bar_x0 = tx0 + idx_w + lab_w
    time_w = int(56 * s)
    bar_x1 = tx1 - time_w
    full = config.GAME_PROMPT_MS / 1000
    for i, r in enumerate(results):
        y = int(top + i * row_h)
        cv2.line(frame, (tx0, y), (tx1, y), RULE, 1)
        tb = int(y + row_h / 2 + fs * 0.36)          # 這一列的文字基線
        draw_text(frame, f"{i + 1:02d}", tx0, tb, MUTE, fs, num=True, base=True)
        draw_text(frame, label_zh(r["target"]), tx0 + idx_w, tb, PAPER, fs, base=True)
        bh = max(4, int(row_h * 0.34))
        by = int(y + (row_h - bh) / 2)
        if r["result"] == "correct" and r["reaction_time_ms"] is not None:
            t = r["reaction_time_ms"] / 1000
            bwid = int((bar_x1 - bar_x0) * min(t / full, 1.0))
            cv2.rectangle(frame, (bar_x0, by), (bar_x0 + max(bwid, 2), by + bh), OK, -1)
            draw_text(frame, f"{t:.2f}", tx1, tb, PAPER, fs, num=True, anchor="r", base=True)
        else:
            pred = r["predicted"]
            note = f"被判成 {label_zh(pred)}" if pred and pred != "none" else "未偵測到目標動作"
            draw_text(frame, note, bar_x0, tb, ACCENT, fs, base=True)
            draw_text(frame, "逾時", tx1, tb, ACCENT, fs, bold=True, anchor="r", base=True)
    cv2.line(frame, (tx0, int(top + n_total * row_h)), (tx1, int(top + n_total * row_h)), RULE, 1)

    # ---- 操作提示 ----
    ky = h - int(38 * s)
    kx = lx
    keys = (("R", "再玩一次"), ("B", "回選單")) if embedded else (("R", "再玩一次"), ("Q", "離開"))
    for key, desc in keys:
        kw = draw_text(frame, key, kx, ky, PAPER, int(20 * s), bold=True, num=True)
        dw = draw_text(frame, desc, kx + kw + int(10 * s), ky + int(2 * s), MUTE, int(16 * s))
        kx += kw + dw + int(40 * s)


# ------------------------------------------------------------------ #
# viewer / classify / 錄製用
# ------------------------------------------------------------------ #

def draw_status_strip(frame, fps: float, pose_status: str, left_extra=None) -> None:
    """viewer / classify / 校正 / 錄製共用的頂部列：FPS 與追蹤狀態。"""
    draw_top_strip(frame, left_extra or [], [_pose_cell(pose_status), ("FPS", f"{fps:4.1f}", PAPER, None)])


def draw_hud(frame, fps, status, status_ok, features, raw):
    """viewer 除錯畫面：頂部資訊列 + 左側特徵表。"""
    s = _scale(frame)
    pose = "OK" if status_ok else status
    draw_status_strip(frame, fps, pose, [("MODE", "VIEWER", PAPER, None)])
    if not status_ok:
        draw_message(frame, "TRACKING", "偵測有問題", status[:70], tone="warn")
    if features is None:
        return
    rows = [(n, f"{v:.2f}", PAPER) for n, v in features.items()]
    if raw:
        rows += [(n, f"{v:.1f}", MUTE) for n, v in raw.items()]
    fs = int(14 * s)
    rh = int(21 * s)
    x0, y0 = 0, _strip_height(frame) + 1
    pw = int(300 * s)
    cv2.rectangle(frame, (x0, y0), (x0 + pw, y0 + rh * len(rows) + int(16 * s)), INK, -1)
    y = y0 + int(8 * s)
    for name, value, color in rows:
        draw_text(frame, name, x0 + int(18 * s), y, color, fs, num=True)
        draw_text(frame, value, x0 + pw - int(18 * s), y, color, fs, num=True, anchor="r")
        y += rh
