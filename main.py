"""Stretch Game 主入口。

用法：
    python main.py                       # 街機風主選單（預設）：遊戲 / 練習 / 除錯 / 排行與回顧 / 設定
    python main.py --mode review         # 直接開排行與回顧（成績、影片重播）
    python main.py --mode viewer         # M1 除錯畫面（骨架、角度、逐幀特徵）
    python main.py --mode classify       # M2 校正 + 即時分類 + M3 判定確認
    python main.py --mode game           # M4 遊戲模式
    python main.py --video assets/xx.mp4 # 用影片檔（可重複測試）
    python main.py --mode classify --log # 輸出視窗特徵 + 逐幀特徵 CSV 到 outputs/
    python main.py --mode game --classifier ml [--model models/ml_rf_500.joblib]  # M6 改用 ML 分類器
    python main.py --mode game --classifier hybrid    # 規則法 + ML 混合（config.HYBRID_STRATEGY）

按鍵（所有模式）：
    q / Esc  離開
    m        切換鏡像顯示
    空白鍵   暫停 / 繼續

classify 模式額外按鍵：
    c        隨時重新校正

game 模式（RESULT 畫面）：
    滑鼠點卡片，或 ↑↓ 選擇 + Enter / 空白
    r        再玩一次
    q / Esc  離開（從選單啟動時：b 回選單）

從選單啟動時，選單的設定會組成和下面參數相同的內容；終端機參數照舊可用。
"""
import argparse
import csv
import time
from datetime import datetime

import cv2

import config
import game_hud
import ui
from calibration import Calibrator, baseline_update_ok
from framing import FramingGate, out_of_frame
from classifiers import make_classifier
from features import FEATURE_NAMES, compute_frame_features
from game import Game, GameState
from judge import Judge
from logger import GameLogger
from pose import PoseEstimator
from source import FrameSource
from video_writer import TimedVideoWriter
from window import SlidingWindow, WINDOW_FEATURE_NAMES


# ------------------------------------------------------------------ #
# 共用工具
# ------------------------------------------------------------------ #

def parse_args():
    parser = argparse.ArgumentParser(description="Stretch game")
    parser.add_argument(
        "--mode", choices=["menu", "review", "viewer", "classify", "game"], default="menu",
        help="menu=主選單（預設）；review=排行與回顧；viewer=M1 除錯畫面；classify=M2 校正+即時分類；game=M4 遊戲",
    )
    parser.add_argument("--video", help="影片檔路徑；不給就用 Webcam")
    parser.add_argument("--log", action="store_true", help="輸出特徵 CSV 到 outputs/")
    parser.add_argument("--player", default="", help="玩家代號，記錄在 game_results CSV（game 模式）")
    parser.add_argument("--skip-framing-check", action="store_true",
                        help="跳過校正前的取景檢查（用 --video 測試時）")
    parser.add_argument("--save-video", action="store_true",
                        help="game 模式：校正後存原始影片到 outputs/（需搭配 --log，幀編號記在逐幀 CSV）")
    parser.add_argument("--classifier", choices=["rule", "ml", "hybrid"], default=config.CLASSIFIER,
                        help="分類器：rule=規則法；ml=機器學習模型；hybrid=規則法+ML 混合（預設讀 config.CLASSIFIER）")
    parser.add_argument("--model", default=None,
                        help="ML 模型檔（.joblib）；不給就用 config.ML_MODEL_PATH")
    parser.add_argument("--no-mirror", dest="mirror", action="store_false", default=config.MIRROR_DISPLAY,
                        help="不要鏡像顯示（執行中也可按 m 切換）")
    return parser.parse_args()


def _make_window(classifier) -> SlidingWindow:
    """建立滑動視窗；ML 模型必須用訓練時的視窗長度。"""
    return SlidingWindow(window_ms=getattr(classifier, "window_ms", None),
                         stride_ms=getattr(classifier, "stride_ms", None))


# ------------------------------------------------------------------ #
# M1 Viewer 模式
# ------------------------------------------------------------------ #

def _open_frame_logger():
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = config.OUTPUT_DIR / f"frame_features_{datetime.now():%Y%m%d_%H%M%S}.csv"
    stream = path.open("w", encoding="utf-8-sig", newline="")
    columns = ["timestamp_ms", "valid", *FEATURE_NAMES, "hip_y_px", "shoulder_width_px",
               "shoulder_y_px"]
    writer = csv.DictWriter(stream, fieldnames=columns)
    writer.writeheader()
    return path, stream, writer


def run_viewer(args):
    source = FrameSource(args.video)
    estimator = PoseEstimator()
    mirrored = getattr(args, "mirror", config.MIRROR_DISPLAY)
    paused = False

    log_path = log_stream = log_writer = None
    if args.log:
        log_path, log_stream, log_writer = _open_frame_logger()

    fps_smoothed = 0.0
    last_time = time.monotonic()
    display = None

    try:
        while True:
            if not paused:
                frame, ts = source.read()
                if frame is None:
                    print("影片結束或讀不到畫面。")
                    break

                landmarks = estimator.detect(frame, ts)
                features = raw = None
                if landmarks is None:
                    status, ok = "No person detected", False
                else:
                    features, raw, missing = compute_frame_features(landmarks, frame.shape[1::-1])
                    ui.draw_skeleton(frame, landmarks, config.VISIBILITY_THRESHOLD)
                    if missing:
                        status, ok = "Step back (shoulders not visible): " + ", ".join(missing[:4]), False
                    else:
                        status, ok = "OK", True

                display = cv2.flip(frame, 1) if mirrored else frame
                if features is not None:
                    ui.draw_angle_labels(display, landmarks, features, mirrored)

                now = time.monotonic()
                dt = now - last_time
                last_time = now
                if dt > 0:
                    fps_smoothed = 0.9 * fps_smoothed + 0.1 / dt if fps_smoothed else 1.0 / dt
                ui.draw_hud(display, fps_smoothed, status, ok, features, raw)

                if log_writer is not None:
                    row = {"timestamp_ms": ts, "valid": int(features is not None)}
                    if features is not None:
                        row.update(features)
                        row.update(raw)
                    log_writer.writerow(row)

            cv2.imshow(config.WINDOW_NAME, display)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("m"):
                mirrored = not mirrored
            if key == ord(" "):
                paused = not paused
    finally:
        source.release()
        estimator.close()
        if not getattr(args, "embedded", False):     # 從選單啟動：保留視窗給選單
            cv2.destroyAllWindows()
        if log_stream is not None:
            log_stream.close()
            print(f"逐幀特徵已存到：{log_path}")


# ------------------------------------------------------------------ #
# M2 / M3 Classify 模式
# ------------------------------------------------------------------ #

# 逐幀特徵 CSV（FEATURE_NAMES 全 12 個 + hip_rise / shoulder_rise + raw 三欄）
_FRAME_LOG_COLS = ["timestamp_ms", "valid", *FEATURE_NAMES, "hip_rise", "shoulder_rise",
                   "hip_y_px", "shoulder_width_px", "shoulder_y_px"]

# 視窗特徵 CSV（含 confirmed 欄位）
_WIN_LOG_COLS = ["timestamp_ms", "pred", "prob", "confirmed", *WINDOW_FEATURE_NAMES]


def _open_classify_loggers():
    """開啟逐幀 CSV 與視窗 CSV，回傳各自的 (path, stream, writer)。"""
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    frame_path = config.OUTPUT_DIR / f"frame_features_{stamp}.csv"
    frame_stream = frame_path.open("w", encoding="utf-8-sig", newline="")
    frame_writer = csv.DictWriter(frame_stream, fieldnames=_FRAME_LOG_COLS)
    frame_writer.writeheader()

    win_path = config.OUTPUT_DIR / f"window_features_{stamp}.csv"
    win_stream = win_path.open("w", encoding="utf-8-sig", newline="")
    win_writer = csv.DictWriter(win_stream, fieldnames=_WIN_LOG_COLS)
    win_writer.writeheader()

    return (frame_path, frame_stream, frame_writer), (win_path, win_stream, win_writer)


def _draw_calibrating(display, cal_msg: str, pose_status: str, fps: float):
    """校正期間：頂部資訊列 + 底部提示面板。"""
    ui.draw_status_strip(display, fps, pose_status, [("STEP 2 / 2", "站立校正", None, None)])
    ui.draw_message(display, "CALIBRATION", cal_msg, "自然站立，身體不要晃動", tone="info")


def _draw_classify_hud(display, fps: float, pose_status: str,
                       prediction: str, explain_lines: list[str],
                       out_of_position: bool):
    """分類模式 HUD：資訊列、預測結果、explain 明細（實心面板）、離位警告。"""
    h, w = display.shape[:2]
    s = ui._scale(display)
    ui.draw_status_strip(display, fps, pose_status, [("MODE", "CLASSIFY", None, None)])

    if out_of_position:
        ui.draw_message(display, "POSITION", "請回到原位", "或按 C 重新校正", tone="warn")
    else:
        ui.draw_message(display, "PREDICTION", prediction, None, tone="info")

    if explain_lines:
        fs, rh = int(13 * s), int(19 * s)
        pw = int(430 * s)
        x0 = w - pw
        y0 = ui._strip_height(display) + 1
        cv2.rectangle(display, (x0, y0), (w, y0 + rh * len(explain_lines) + int(16 * s)), ui.INK, -1)
        y = y0 + int(8 * s)
        for line in explain_lines:
            ok_line = "✓" in line
            bad_line = "✗" in line
            txt = line.replace("✓", "").replace("✗", "").strip()
            color = ui.OK if ok_line else ui.ACCENT if bad_line else ui.PAPER
            ui.draw_text(display, txt, x0 + int(16 * s), y, color, fs, num=True)
            y += rh


def _draw_confirm_overlay(display, label: str):
    """判定成立時的提示（約 1 秒）。"""
    ui.draw_message(display, "CONFIRMED", label, "連續 3 個視窗判定相同", tone="ok")


def run_classify(args):
    source = FrameSource(args.video)
    estimator = PoseEstimator()
    classifier = make_classifier(args.classifier, args.model)
    win = _make_window(classifier)
    judge = Judge()
    mirrored = getattr(args, "mirror", config.MIRROR_DISPLAY)
    paused = False

    # 判定成立後大字顯示的截止時間（monotonic）
    confirm_until: float = 0.0
    confirm_label: str = ""

    frame_logger = win_logger = None
    if args.log:
        frame_logger, win_logger = _open_classify_loggers()
    frame_path  = frame_logger[0] if frame_logger else None
    frame_stream = frame_logger[1] if frame_logger else None
    frame_writer = frame_logger[2] if frame_logger else None
    win_path    = win_logger[0] if win_logger else None
    win_stream  = win_logger[1] if win_logger else None
    win_writer  = win_logger[2] if win_logger else None

    # 狀態機：取景檢查 → calibrating → classifying
    framing = FramingGate(skip=args.skip_framing_check)
    calibrating = True
    calibrator = Calibrator()
    calib = None
    cal_msg = "請自然站立，校正中…"

    prediction = "---"
    prob = 1.0
    explain_lines: list[str] = []
    out_of_position = False

    fps_smoothed = 0.0
    last_time = time.monotonic()
    display = None
    can_update_baseline: bool = False   # 當前視窗允許更新 base_hip_y_px

    print("取景檢查 → 校正（自然站立 3 秒）→ 開始分類。")
    print("按 c 可隨時重新校正，q 離開。")

    try:
        while True:
            if not paused:
                frame, ts = source.read()
                if frame is None:
                    print("影片結束或讀不到畫面。")
                    break

                # 偵測姿態（一律對未翻轉的原始影格）
                landmarks = estimator.detect(frame, ts)
                features = raw = None
                pose_status = "No person detected"
                if landmarks is not None:
                    features, raw, missing = compute_frame_features(landmarks, frame.shape[1::-1])
                    ui.draw_skeleton(frame, landmarks, config.VISIBILITY_THRESHOLD)
                    if missing:
                        pose_status = "Step back (shoulders not visible)"
                    else:
                        pose_status = "OK"

                # 顯示時才鏡像
                display = cv2.flip(frame, 1) if mirrored else frame
                if features is not None:
                    ui.draw_angle_labels(display, landmarks, features, mirrored)

                # FPS
                now = time.monotonic()
                dt = now - last_time
                last_time = now
                if dt > 0:
                    fps_smoothed = 0.9 * fps_smoothed + 0.1 / dt if fps_smoothed else 1.0 / dt

                # ---- 取景檢查 → 校正模式 ----
                if not framing.feed(display, landmarks, ts, mirrored):
                    pass    # 取景檢查中（提示由 FramingGate 畫在畫面上）
                elif calibrating:
                    cal_msg, done = calibrator.feed(ts, features, raw)
                    if done:
                        if calibrator.success:
                            calib = calibrator.result
                            calibrating = False
                            prediction = "---"
                            explain_lines = []
                            print("校正成功，開始分類。")
                        else:
                            print(f"[校正失敗] {cal_msg}  → 自動重試")
                            calibrator = Calibrator()
                    _draw_calibrating(display, cal_msg, pose_status, fps_smoothed)

                # ---- 分類模式 ----
                else:
                    feat_ext = None  # 有 hip_rise 的特徵（供逐幀 log 使用）

                    if features is not None and raw is not None:
                        if calib.shoulder_width_ok(raw):
                            out_of_position = False
                            feat_ext = calib.add_hip_rise(features, raw)
                            win_result = win.feed(ts, feat_ext)
                        else:
                            out_of_position = True
                            win_result = win.feed(ts, None)
                    else:
                        out_of_position = False
                        win_result = win.feed(ts, None)

                    # 逐幀 CSV logging（校正完成後才記）
                    if frame_writer is not None:
                        if feat_ext is not None:
                            row = {"timestamp_ms": ts, "valid": 1}
                            row.update(features)                          # 12 個 FEATURE_NAMES
                            row["hip_rise"] = feat_ext.get("hip_rise", "")
                            row["shoulder_rise"] = feat_ext.get("shoulder_rise", "")
                            row.update(raw)                               # hip_y_px, shoulder_width_px, shoulder_y_px
                            frame_writer.writerow(row)
                        else:
                            row = {"timestamp_ms": ts, "valid": 0}
                            for col in _FRAME_LOG_COLS[2:]:
                                row[col] = ""
                            frame_writer.writerow(row)

                    # 分類 + 判定：只在視窗邊界（win.last_produced）才更新 Judge
                    # 若每幀都呼叫 judge.feed(None,...)，streak 會被立即重置
                    confirmed_this_frame = None
                    if win.last_produced:
                        if win_result is not None and not out_of_position:
                            prediction, prob = classifier.predict(win_result)
                            explain_lines = classifier.explain(win_result)

                            judge_result = judge.feed(prediction, prob, ts)
                            if judge_result is not None:
                                confirmed_this_frame = judge_result[0]
                                print(f"[判定成立] {confirmed_this_frame}  ts={ts}ms")
                                # none 確認不顯示 overlay（M4 WAIT_NEUTRAL 會用到但不需要視覺提示）
                                if confirmed_this_frame != "none":
                                    confirm_label = confirmed_this_frame
                                    confirm_until = time.monotonic() + config.CONFIRM_DISPLAY_MS / 1000.0

                            if win_writer is not None:
                                row = {
                                    "timestamp_ms": ts,
                                    "pred": prediction,
                                    "prob": prob,
                                    "confirmed": 1 if confirmed_this_frame is not None else 0,
                                }
                                row.update(win_result)
                                win_writer.writerow(row)

                            # 自動基準更新旗標：預測為 none 且站穩才允許 EMA 更新
                            can_update_baseline = baseline_update_ok(prediction, win_result)
                        else:
                            # 視窗產生了但無效（有效幀不足或離位）→ 中斷 streak
                            judge.feed(None, 0.0, ts)
                            can_update_baseline = False

                    # 每幀 EMA 更新 base_hip_y_px（FPS 無關，使用實際 dt）
                    if can_update_baseline and feat_ext is not None and calib is not None:
                        calib.update_base_hip(raw["hip_y_px"], dt, raw["shoulder_y_px"])

                    _draw_classify_hud(display, fps_smoothed, pose_status,
                                       prediction, explain_lines, out_of_position)

                    # 判定成立大字 overlay
                    if time.monotonic() < confirm_until:
                        _draw_confirm_overlay(display, confirm_label)

            cv2.imshow(config.WINDOW_NAME, display)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("m"):
                mirrored = not mirrored
            if key == ord(" "):
                paused = not paused
            if key == ord("c") and not calibrating:
                # 隨時按 c 重新校正
                calibrating = True
                calibrator = Calibrator()
                win.reset()
                judge.reset()
                prediction = "---"
                explain_lines = []
                out_of_position = False
                confirm_until = 0.0
                can_update_baseline = False
                cal_msg = "請自然站立，校正中…"
                print("重新校正中…")
    finally:
        source.release()
        estimator.close()
        if not getattr(args, "embedded", False):     # 從選單啟動：保留視窗給選單
            cv2.destroyAllWindows()
        for stream, path in [(frame_stream, frame_path), (win_stream, win_path)]:
            if stream is not None:
                stream.close()
                print(f"已存到：{path}")


# ------------------------------------------------------------------ #
# M4 Game 模式
# ------------------------------------------------------------------ #

def run_game(args):
    """遊戲主迴圈：校正 → 倒數 → 20 題提示 → 結果畫面。"""
    source    = FrameSource(args.video)
    estimator = PoseEstimator()
    classifier = make_classifier(args.classifier, args.model)
    win   = _make_window(classifier)
    judge = Judge()
    mirrored = getattr(args, "mirror", config.MIRROR_DISPLAY)
    paused   = False

    # 狀態：取景檢查 → 校正 → 遊戲
    framing     = FramingGate(skip=args.skip_framing_check)
    calibrating = True
    calibrator  = Calibrator()
    calib       = None
    cal_msg     = "請自然站立，校正中…"
    game: Game | None = None

    prediction        = "---"
    can_update_baseline = False
    out_of_position   = False

    fps_smoothed = 0.0
    last_time    = time.monotonic()
    display      = None

    # M5 Logger
    logger: GameLogger | None = GameLogger(args.player) if args.log else None
    logged_result_count = 0  # 追蹤已記錄到 CSV 的結果數量
    video_writer = None      # --save-video：校正完成後開始寫
    if args.save_video and logger is None:
        print("[注意] --save-video 需搭配 --log（影片幀編號記在逐幀 CSV），這次不存影片。")

    print("取景檢查 → 校正（自然站立 3 秒）→ 開始遊戲。")
    if logger is not None:
        player_str = f"（玩家：{args.player}）" if args.player else ""
        print(f"記錄模式已啟動{player_str}，結果將存到 outputs/")

    def _reset_game():
        """重建遊戲（再玩一次）。"""
        nonlocal game, win, judge, can_update_baseline, prediction, logged_result_count
        win   = _make_window(classifier)
        judge = Judge()
        game  = Game(judge)
        game.start(ts_ms=source.last_ts or 0)
        can_update_baseline = False
        prediction = "---"
        logged_result_count = 0
        if logger is not None:
            logger.new_round()
        print("遊戲重新開始。")

    # 結算畫面的滑鼠：hover 換選取、點擊執行（開著中文輸入法時字母鍵收不到，滑鼠和 Enter 仍可用）
    from app import norm_key
    embedded = getattr(args, "embedded", False)
    mouse = {"pos": None, "moved": False, "clicks": []}
    result_sel = 0
    result_hits = None

    def _on_mouse(event, x, y, _flags, _param):
        mouse["pos"], mouse["moved"] = (x, y), True
        if event == cv2.EVENT_LBUTTONDOWN:
            mouse["clicks"].append((x, y))

    cv2.namedWindow(config.WINDOW_NAME, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(config.WINDOW_NAME, _on_mouse)

    try:
        while True:
            if not paused:
                frame, ts = source.read()
                if frame is None:
                    print("影片結束或讀不到畫面。")
                    break

                landmarks  = estimator.detect(frame, ts)
                clean_frame = frame.copy() if video_writer is not None else None
                features   = raw = None
                pose_status = "No person detected"
                if landmarks is not None:
                    features, raw, missing = compute_frame_features(landmarks, frame.shape[1::-1])
                    ui.draw_skeleton(frame, landmarks, config.VISIBILITY_THRESHOLD)
                    pose_status = "Step back (shoulders not visible)" if missing else "OK"

                display = cv2.flip(frame, 1) if mirrored else frame
                if features is not None:
                    ui.draw_angle_labels(display, landmarks, features, mirrored, names=ui.SHOULDER_ANGLES)

                now = time.monotonic()
                dt = now - last_time
                last_time = now
                if dt > 0:
                    fps_smoothed = (0.9 * fps_smoothed + 0.1 / dt
                                    if fps_smoothed else 1.0 / dt)

                # ---- 取景檢查 → 校正 ----
                if not framing.feed(display, landmarks, ts, mirrored):
                    pass    # 取景檢查中（提示由 FramingGate 畫在畫面上）
                elif calibrating:
                    cal_msg, done = calibrator.feed(ts, features, raw)
                    if done:
                        if calibrator.success:
                            calib = calibrator.result
                            calibrating = False
                            # 校正完成 → 建立新遊戲
                            win  = _make_window(classifier)
                            judge = Judge()
                            game  = Game(judge)
                            game.start(ts_ms=ts)
                            print("校正成功，遊戲開始！")
                            if args.save_video and logger is not None and video_writer is None:
                                fh, fw = frame.shape[:2]
                                vpath = config.OUTPUT_DIR / f"game_video_{logger.stamp}.mp4"
                                video_writer = TimedVideoWriter(cv2.VideoWriter(
                                    str(vpath), cv2.VideoWriter_fourcc(*"mp4v"), config.VIDEO_FPS, (fw, fh)),
                                    config.VIDEO_FPS)
                                print(f"影片存到：{vpath}（從下一幀開始）")
                        else:
                            print(f"[校正失敗] {cal_msg}  → 自動重試")
                            calibrator = Calibrator()

                    _draw_calibrating(display, cal_msg, pose_status, fps_smoothed)

                # ---- 遊戲 ----
                elif game is not None:
                    feat_ext = None
                    confirmed_label: str | None = None

                    if features is not None and raw is not None:
                        if calib.shoulder_width_ok(raw):
                            out_of_position = False
                            feat_ext = calib.add_hip_rise(features, raw)
                            win_result = win.feed(ts, feat_ext)
                        else:
                            out_of_position = True
                            win_result = win.feed(ts, None)
                    else:
                        out_of_position = False
                        win_result = win.feed(ts, None)

                    if win.last_produced:
                        if win_result is not None and not out_of_position:
                            prediction, prob = classifier.predict(win_result)
                            judge_result = judge.feed(prediction, prob, ts)
                            if judge_result is not None:
                                confirmed_label = judge_result[0]
                            can_update_baseline = baseline_update_ok(prediction, win_result)

                            # Logger: 視窗特徵（PROMPT 時填入目標，其他狀態留空）
                            if logger is not None:
                                win_target = game.current_target or ""
                                logger.log_window(
                                    ts_ms=ts,
                                    target=win_target,
                                    pred=prediction,
                                    prob=prob,
                                    confirmed=confirmed_label is not None,
                                    win_result=win_result,
                                )
                        else:
                            judge.feed(None, 0.0, ts)
                            can_update_baseline = False

                    if can_update_baseline and feat_ext is not None and calib is not None:
                        calib.update_base_hip(raw["hip_y_px"], dt, raw["shoulder_y_px"])

                    # Logger: 逐幀（含影片幀編號、出畫面關鍵點）
                    if logger is not None:
                        fh, fw = frame.shape[:2]
                        frow = {"timestamp_ms": ts, "target": game.current_target or "",
                                "valid": int(feat_ext is not None and not out_of_position),
                                "out_of_frame": ",".join(out_of_frame(landmarks, fw, fh, include_optional=True))
                                                if landmarks is not None else ""}
                        if feat_ext is not None:
                            frow.update(feat_ext)
                            frow.update(raw)
                        if clean_frame is not None:
                            frow["video_frame"] = video_writer.write(clean_frame, ts)
                        logger.log_frame(frow)

                    # 更新狀態機
                    snapshot = game.update(ts, confirmed_label)

                    # Logger: 記錄新完成的題目
                    if logger is not None:
                        results = snapshot["results"]
                        while logged_result_count < len(results):
                            r = results[logged_result_count]
                            logger.log_result(
                                prompt_idx=r["prompt_idx"],
                                target=r["target"],
                                result=r["result"],
                                predicted=r["predicted"],
                                reaction_time_ms=r["reaction_time_ms"],
                                prompt_start_ms=r["prompt_start_ms"],
                            )
                            logged_result_count += 1

                    # 繪製遊戲 HUD
                    lm_for_ref = landmarks if not out_of_position else None
                    game_hud.draw_game_hud(display, snapshot, pose_status,
                                           fps_smoothed, lm_for_ref, mirrored, features)

                    if snapshot["state"] == GameState.RESULT:
                        result_hits = game_hud.draw_round_result(
                            display, snapshot["results"], player=args.player,
                            round_id=logger.round_id if logger is not None else 1,
                            stamp=logger.stamp if logger is not None else None,
                            embedded=embedded, selected=result_sel)

            if display is not None:
                cv2.imshow(config.WINDOW_NAME, display)
            key = norm_key(cv2.waitKeyEx(1))
            clicks, mouse["clicks"] = mouse["clicks"], []

            if game is not None and game.state == GameState.RESULT and not paused:
                # ---- 結算畫面：滑鼠或鍵盤選「再玩一次 / 回選單（離開）」 ----
                action = None
                if result_hits is not None:
                    if mouse["moved"]:                      # 只在滑鼠移動時跟著換選取，不搶鍵盤
                        mouse["moved"] = False
                        hover = result_hits.at(*mouse["pos"])
                        if hover is not None:
                            result_sel = hover[1]
                    for x, y in clicks:
                        hit = result_hits.at(x, y)
                        if hit is not None:
                            result_sel = hit[1]
                            action = game_hud.RESULT_ACTIONS[embedded][result_sel]
                if action is None:
                    if key == "m":
                        mirrored = not mirrored
                    result_sel, action = game_hud.result_action(key, result_sel, embedded)
                if action == "retry":
                    result_sel, result_hits = 0, None
                    _reset_game()
                elif action in ("menu", "quit"):
                    break
                continue

            if key in ("q", "esc"):
                break
            if key == "m":
                mirrored = not mirrored
            if key == "space":
                paused = not paused

    finally:
        source.release()
        estimator.close()
        if not getattr(args, "embedded", False):     # 從選單啟動：保留視窗給選單
            cv2.destroyAllWindows()
        if video_writer is not None:
            video_writer.release()
        if logger is not None:
            game_path, win_path = logger.close()
            print(f"遊戲結果已存到：{game_path}")
            print(f"視窗特徵已存到：{win_path}")
            print(f"逐幀特徵已存到：{logger.frame_path}")


# ------------------------------------------------------------------ #

def main():
    args = parse_args()
    if args.mode in ("menu", "review"):
        from app import run_menu
        run_menu(start=args.mode)
    elif args.mode == "classify":
        run_classify(args)
    elif args.mode == "game":
        run_game(args)
    else:
        run_viewer(args)


if __name__ == "__main__":
    main()
