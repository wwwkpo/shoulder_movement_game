"""畫面繪製（M1–M4）。

順序很重要：
1. 骨架等「貼在身體上」的圖形畫在原始影格上
2. 需要鏡像時整張翻轉
3. 文字（HUD）最後才畫，否則文字也會被左右翻轉

cv2.putText 不支援中文，除錯畫面先用英文；
中文訊息（校正提示、離位警告）用 put_text_pil（PIL）繪製。
"""
import math

import numpy as np
import cv2

from pose import (
    L_ELBOW, L_HIP, L_KNEE, L_SHOULDER, L_WRIST,
    R_ELBOW, R_HIP, R_KNEE, R_SHOULDER, R_WRIST,
    SKELETON_CONNECTIONS,
)

GREEN = (0, 220, 0)
RED = (0, 0, 255)
YELLOW = (0, 220, 255)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)

# 在關節旁標示角度：特徵名稱 -> 關節索引
ANGLE_LABELS = {
    "L_shoulder_angle": L_SHOULDER, "R_shoulder_angle": R_SHOULDER,
    "L_elbow_angle": L_ELBOW, "R_elbow_angle": R_ELBOW,
    "L_knee_angle": L_KNEE, "R_knee_angle": R_KNEE,
}


def draw_skeleton(frame, landmarks, visibility_threshold):
    for i, j in SKELETON_CONNECTIONS:
        if landmarks[i, 3] < visibility_threshold or landmarks[j, 3] < visibility_threshold:
            continue
        p1 = tuple(int(v) for v in landmarks[i, :2])
        p2 = tuple(int(v) for v in landmarks[j, :2])
        cv2.line(frame, p1, p2, GREEN, 3, cv2.LINE_AA)
    for idx in {k for pair in SKELETON_CONNECTIONS for k in pair}:
        color = GREEN if landmarks[idx, 3] >= visibility_threshold else RED
        cv2.circle(frame, tuple(int(v) for v in landmarks[idx, :2]), 5, color, -1, cv2.LINE_AA)


def put_text(frame, text, org, color=WHITE, scale=0.6, thickness=1):
    """文字墊深色底，任何背景都看得清楚。"""
    (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    x, y = org
    cv2.rectangle(frame, (x - 3, y - th - 4), (x + tw + 3, y + baseline + 2), BLACK, -1)
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def draw_angle_labels(frame, landmarks, features, mirrored):
    """在關節旁標角度（要在翻轉之後呼叫，所以自己換算鏡像座標）。"""
    w = frame.shape[1]
    for name, idx in ANGLE_LABELS.items():
        x, y = landmarks[idx, :2]
        if mirrored:
            x = w - x
        put_text(frame, f"{features[name]:.0f}", (int(x) + 8, int(y) - 8), YELLOW, 0.6, 2)


_FONT_CACHE: dict[int, object] = {}
_FONT_PATH: str | None = None
_FONT_SEARCHED = False


def find_font_path() -> str | None:
    """回傳 config.FONT_CANDIDATES 中第一個存在的字型檔；都沒有時回傳 None（只找一次）。"""
    global _FONT_PATH, _FONT_SEARCHED
    if not _FONT_SEARCHED:
        import os
        import config
        _FONT_PATH = next((p for p in config.FONT_CANDIDATES if os.path.isfile(p)), None)
        _FONT_SEARCHED = True
        if _FONT_PATH is None:
            print("[ui] 找不到中文字型，畫面文字退回英文；請在 config.FONT_CANDIDATES 加入字型路徑")
    return _FONT_PATH


def _get_font(font_size: int):
    """依字級快取 ImageFont；找不到中文字型時回傳 None。"""
    if font_size not in _FONT_CACHE:
        from PIL import ImageFont
        path = find_font_path()
        try:
            _FONT_CACHE[font_size] = ImageFont.truetype(path, font_size) if path else None
        except (IOError, OSError):
            _FONT_CACHE[font_size] = None
    return _FONT_CACHE[font_size]


def text_width_pil(text: str, font_size: int) -> int:
    """文字以 put_text_pil 繪製時的寬度（像素）；沒有中文字型時估算。"""
    font = _get_font(font_size)
    if font is None:
        return int(len(text) * font_size * 0.5)
    x0, _, x1, _ = font.getbbox(text)
    return int(x1 - x0)


def put_text_pil(frame, text: str, org: tuple[int, int],
                 color: tuple[int, int, int] = WHITE, font_size: int = 28,
                 center: bool = False):
    """用 PIL 在 frame 上繪製中文文字（帶黑底以提高可讀性）。
    找不到字型或 PIL 不可用時退回 put_text（僅顯示 ASCII）。
    org 為左上角座標 (x, y)；center=True 時 org[0] 為水平中心。color 為 BGR。
    空白字串不繪製（避免只畫出一塊黑底）。
    """
    if not text.strip():
        return
    if center:
        org = (int(org[0] - text_width_pil(text, font_size) / 2), org[1])
    font = _get_font(font_size)
    if font is None:
        # 沒有中文字型：PIL 預設字型也不能顯示中文，直接退回 ASCII
        ascii_text = text.encode("ascii", "ignore").decode("ascii")
        put_text(frame, ascii_text, (org[0], org[1] + font_size), color, font_size / 40, 2)
        return
    try:
        from PIL import Image, ImageDraw
        pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil_img)
        x, y = org
        bbox = draw.textbbox((x, y), text, font=font)
        draw.rectangle([bbox[0] - 3, bbox[1] - 3, bbox[2] + 3, bbox[3] + 3], fill=(0, 0, 0))
        r, g, b = color[2], color[1], color[0]   # BGR → RGB
        draw.text((x, y), text, font=font, fill=(r, g, b))
        frame[:] = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    except Exception:
        ascii_text = text.encode("ascii", "ignore").decode("ascii")
        put_text(frame, ascii_text, org, color)


# ------------------------------------------------------------------ #
# 遊戲 UI（M4）
# ------------------------------------------------------------------ #

# 題目標籤的中文顯示文字
_LABEL_ZH: dict[str, str] = {
    "left_45":   "左手 45°",  "left_90":   "左手 90°",
    "left_135":  "左手 135°", "left_180":  "左手 180°",
    "right_45":  "右手 45°",  "right_90":  "右手 90°",
    "right_135": "右手 135°", "right_180": "右手 180°",
    "squat":     "蹲下",      "jump":      "跳躍",
    "none":      "放鬆站好",
}

CYAN   = (255, 220,   0)   # BGR
BOTTOM_MSG_OFFSET = 110     # 底部提示文字距畫面下緣（像素），在倒數條上方、不擋身體
ORANGE = (  0, 165, 255)


def label_zh(label: str) -> str:
    """回傳標籤對應的中文顯示文字。"""
    return _LABEL_ZH.get(label, label)


def draw_target_line(frame, landmarks, side: str,
                     target_angle_deg: float, mirrored: bool) -> None:
    """在對應肩膀畫目標角度參考線（已翻轉的 frame 上呼叫）。

    side             : "L" 或 "R"
    target_angle_deg : 0=手臂下垂, 90=水平, 180=垂直舉高
    landmarks        : 原始（未翻轉）像素座標 (33, 4)

    參考線計算：
      1. 取肩→髖軀幹方向（往下為正，y↓）
      2. 在影像座標中旋轉 target_angle_deg
         - L 臂：順時針旋轉（往人本人左邊 = 影像右邊）
         - R 臂：逆時針旋轉（往人本人右邊 = 影像左邊）
      3. 長度 = 上臂 + 前臂像素距離
      4. 若 mirrored，翻轉 x 座標後繪製
    """
    if side == "L":
        sh_idx, hip_idx, elbow_idx, wrist_idx = (
            L_SHOULDER, L_HIP, L_ELBOW, L_WRIST)
    else:
        sh_idx, hip_idx, elbow_idx, wrist_idx = (
            R_SHOULDER, R_HIP, R_ELBOW, R_WRIST)

    p_sh    = landmarks[sh_idx,    :2]
    p_hip   = landmarks[hip_idx,   :2]
    p_elbow = landmarks[elbow_idx, :2]
    p_wrist = landmarks[wrist_idx, :2]

    arm_len = (np.linalg.norm(p_elbow - p_sh)
               + np.linalg.norm(p_wrist - p_elbow))
    if arm_len < 1:
        return

    # 軀幹方向（肩→髖）正規化
    v = p_hip - p_sh
    vn = np.linalg.norm(v)
    if vn < 1:
        return
    v = v / vn

    alpha = math.radians(target_angle_deg)
    cos_a, sin_a = math.cos(alpha), math.sin(alpha)

    if side == "L":
        # 順時針旋轉（影像 y↓ 下 "順時針" = 往影像右邊旋轉）
        ref = np.array([ v[0] * cos_a + v[1] * sin_a,
                        -v[0] * sin_a + v[1] * cos_a])
    else:
        # 逆時針旋轉
        ref = np.array([v[0] * cos_a - v[1] * sin_a,
                        v[0] * sin_a + v[1] * cos_a])

    end = p_sh + ref * arm_len

    W = frame.shape[1]
    if mirrored:
        x1, y1 = int(W - p_sh[0]), int(p_sh[1])
        x2, y2 = int(W - end[0]),  int(end[1])
    else:
        x1, y1 = int(p_sh[0]), int(p_sh[1])
        x2, y2 = int(end[0]),  int(end[1])

    cv2.line(frame, (x1, y1), (x2, y2), YELLOW, 4, cv2.LINE_AA)
    cv2.circle(frame, (x2, y2), 10, YELLOW, -1, cv2.LINE_AA)


def draw_countdown_bar(frame, time_left_ms: int, total_ms: int) -> None:
    """在畫面底部畫倒數條（綠→黃→紅）。"""
    h, w = frame.shape[:2]
    bar_h = 18
    ratio = max(0.0, min(1.0, time_left_ms / max(total_ms, 1)))
    bar_w = int(w * ratio)

    # 底色（深灰）
    cv2.rectangle(frame, (0, h - bar_h), (w, h), (40, 40, 40), -1)

    # 顏色隨剩餘比例變化
    if ratio > 0.5:
        color = GREEN
    elif ratio > 0.25:
        color = YELLOW
    else:
        color = RED

    if bar_w > 0:
        cv2.rectangle(frame, (0, h - bar_h), (bar_w, h), color, -1)


def draw_game_hud(frame, snapshot: dict, pose_status: str, fps: float,
                  landmarks=None, mirrored: bool = True) -> None:
    """遊戲模式主 HUD：倒數條、題目、分數、題號、參考線、FPS。"""
    h, w = frame.shape[:2]
    state  = snapshot["state"]
    target = snapshot["target"]

    from game import GameState

    # FPS（左上）
    put_text(frame, f"FPS {fps:4.1f}", (10, 25))

    # 姿態狀態（左上第二行）
    ok = pose_status == "OK"
    put_text(frame, pose_status, (10, 50),
             GREEN if ok else RED, 0.55, 1)

    # 分數與題號（右上）
    score_str = f"{snapshot['score']}/{snapshot['n_prompts']}"
    put_text(frame, score_str, (w - 100, 25), WHITE, 0.7, 2)

    if state == GameState.COUNTDOWN:
        secs = math.ceil(snapshot["time_left_ms"] / 1000)
        put_text_pil(frame, f"準備…{secs}",
                     (w // 2, h // 2 - 30), YELLOW, 52, center=True)
        return

    if state in (GameState.PROMPT, GameState.FEEDBACK, GameState.WAIT_NEUTRAL):
        idx  = snapshot["prompt_idx"] + 1
        total = snapshot["n_prompts"]

        # 題號
        q_str = f"Q{idx}/{total}"
        (q_w, _), _ = cv2.getTextSize(q_str, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
        put_text(frame, q_str, (w // 2 - q_w // 2, 28), WHITE, 0.65, 2)

        # 目標提示（中央上方）
        if target:
            put_text_pil(frame, f"做：{label_zh(target)}",
                         (w // 2, 50), CYAN, 42, center=True)

        # 目標角度參考線（只在 PROMPT）
        if state == GameState.PROMPT and landmarks is not None and target:
            if target.startswith("left_") and target[5:].isdigit():
                draw_target_line(frame, landmarks, "L",
                                 float(target[5:]), mirrored)
            elif target.startswith("right_") and target[6:].isdigit():
                draw_target_line(frame, landmarks, "R",
                                 float(target[6:]), mirrored)

        # 倒數條（PROMPT 才顯示）
        if state == GameState.PROMPT:
            draw_countdown_bar(frame, snapshot["time_left_ms"],
                               snapshot.get("_total_ms", 3000))

        # FEEDBACK overlay
        if state == GameState.FEEDBACK:
            _draw_feedback_overlay(frame, snapshot["last_result"])

        # WAIT_NEUTRAL 提示
        if state == GameState.WAIT_NEUTRAL:
            # 放在畫面下方，不擋住身體
            put_text_pil(frame, "請放鬆站好",
                         (w // 2, h - BOTTOM_MSG_OFFSET), YELLOW, 36, center=True)


def _draw_feedback_overlay(frame, result: str | None) -> None:
    """判定成功/逾時的半透明大字 overlay。"""
    if result is None:
        return
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (w // 4, h // 3),
                  (w * 3 // 4, h * 2 // 3), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)

    if result == "correct":
        put_text_pil(frame, "正確！",
                     (w // 2, h // 2 - 30), GREEN, 56, center=True)
    else:
        put_text_pil(frame, "逾時",
                     (w // 2, h // 2 - 30), RED, 56, center=True)


def draw_result_screen(frame, results: list[dict]) -> None:
    """RESULT 畫面：半透明黑底 + 統計摘要。"""
    h, w = frame.shape[:2]

    # 半透明黑底
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    n_total   = len(results)
    n_correct = sum(1 for r in results if r["result"] == "correct")
    accuracy  = n_correct / n_total * 100 if n_total else 0

    correct_rts = [r["reaction_time_ms"] for r in results
                   if r["result"] == "correct" and r["reaction_time_ms"] is not None]
    avg_rt = sum(correct_rts) / len(correct_rts) / 1000 if correct_rts else 0

    # 錯誤統計（逾時的 predicted 標籤）
    from collections import Counter
    timeout_preds = [r["predicted"] for r in results if r["result"] == "timeout"]
    error_counts  = Counter(timeout_preds)

    lines = [
        "─── 遊戲結束 ───",
        f"得分：{n_correct} / {n_total}",
        f"正確率：{accuracy:.0f}%",
        f"平均反應：{avg_rt:.2f} 秒",
    ]
    if error_counts:
        lines.append("常見錯誤：")
        for label, cnt in error_counts.most_common(3):
            lines.append(f"  {label_zh(label)}  × {cnt}")
    lines += ["", "r = 再玩一次    q = 離開"]

    # 整塊文字以最寬一行置中、各行靠左對齊；空行只留間距
    x = (w - max(text_width_pil(line, 30) for line in lines)) // 2
    y = h // 2 - len(lines) * 22
    for line in lines:
        put_text_pil(frame, line, (x, y), WHITE, 30)
        y += 44


# ------------------------------------------------------------------ #

def draw_hud(frame, fps, status, status_ok, features, raw):
    put_text(frame, f"FPS {fps:4.1f}", (10, 25))
    put_text(frame, status, (10, 52), GREEN if status_ok else RED, 0.65, 2)
    if features is None:
        return
    rows = [(n, f"{v:.2f}", WHITE) for n, v in features.items()]
    if raw:
        rows += [(n, f"{v:.1f}", (180, 180, 180)) for n, v in raw.items()]
    # 字型不是等寬，名稱和數值分兩欄對齊
    y = 85
    cv2.rectangle(frame, (5, y - 16), (265, y + 20 * (len(rows) - 1) + 6), BLACK, -1)
    for name, value, color in rows:
        cv2.putText(frame, name, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
        cv2.putText(frame, value, (190, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
        y += 20
