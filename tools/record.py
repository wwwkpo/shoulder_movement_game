"""資料錄製工具（M6）。

用法：
    python tools/record.py --subject S1                 # 10 種動作 × 10 次 + 無動作腳本 60 秒
    python tools/record.py --subject S1 --save-video    # 同時存原始影片（人工抽查用）
    python tools/record.py --subject S1 --labels left_90 squat --trials 3   # 只錄部分類別
    python tools/record.py --subject S1 --none-only     # 只錄無動作腳本
    python tools/record.py --subject S1 --video x.mp4   # 用影片檔測試流程

流程：取景檢查 → 校正（自然站立 3 秒）→ 倒數 → 每個試次：準備(prep) → 保持(hold) → 休息(rest)
      → 動作錄完後依腳本錄 6 段無動作（每段 10 秒）。
提示出現時畫目標角度參考線；保持期間的幀自動標記為目標類別。
取景檢查：自然站立，肩膀上方要留 180° 舉手時手肘的空間、髖部下方留蹲下的空間，
連續合格 1.5 秒才開始校正（畫面上的青色線是預估的手肘最高點與蹲下時髖部位置）。
錄製中肩 / 手肘超出畫面太多會顯示紅字提醒（蹲下、跳躍只看肩膀：手肘出畫面不影響判定）。

按鍵：
    x        作廢目前試次並重錄（做錯、沒入鏡時按；休息時按也算目前這次）
    空白鍵   暫停；繼續時目前試次作廢並重錄
    m        切換鏡像
    q / Esc  結束並存檔（已錄資料都會保留）

輸出（data/raw/）：
    {subject}_{時間}_frames.csv   逐幀特徵（tools/dataset.py 離線切視窗）
    {subject}_{時間}_trials.csv   每個試次起訖時間、是否作廢、實測平均肩角
    {subject}_{時間}_video.mp4    原始影片（--save-video；校正完成後開始錄，
                                  以實測 FPS 寫入，播放速度正確；frames.csv 的 video_frame 對應幀編號）
"""
import argparse
import random
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
from game import GAME_LABELS  # noqa: E402
from tools.dataset import RawWriter, write_trials  # noqa: E402

INTRO_MS = 3000   # 校正完成後的倒數


def _arm_side(label: str) -> str | None:
    if label.startswith("left_"):
        return "L"
    if label.startswith("right_"):
        return "R"
    return None


def make_items(labels: list[str], trials: int, include_actions: bool = True,
               include_none: bool = True, seed=None) -> list[dict]:
    """產生錄製順序：動作打亂且不連續重複同一類，最後接無動作腳本。"""
    rng = random.Random(seed)
    items: list[dict] = []
    if include_actions:
        bag = [lab for lab in labels for _ in range(trials)]
        last = None
        while bag:
            cand = [i for i, x in enumerate(bag) if x != last] or list(range(len(bag)))
            last = bag.pop(rng.choice(cand))
            items.append({"kind": "action", "target": last, "behavior": ""})
    if include_none:
        for code, prompt in config.RECORD_NONE_SCRIPT:
            items.append({"kind": "none", "target": "none", "behavior": code, "prompt": prompt})
    return items


class RecordSchedule:
    """錄製排程狀態機（時間驅動，不需鏡頭，可單元測試）。

    phase：intro → (prep → hold → rest)* → (prep → none)* → done
    """

    def __init__(self, items: list[dict], subject: str = ""):
        self.subject = subject
        self._queue = list(items)
        self.n_total = len(items)
        self.n_done = 0
        self.phase = "idle"
        self._phase_start = 0
        self.item: dict | None = None
        self.trial_id = -1
        self._next_id = 0
        self.trials: list[dict] = []     # 每個試次的紀錄（TRIAL_COLUMNS）
        self._angle_sum = 0.0
        self._angle_n = 0

    # ---------------- 狀態 ----------------
    @property
    def done(self) -> bool:
        return self.phase == "done"

    def _phase_len(self) -> int:
        return {
            "intro": INTRO_MS,
            "prep": config.RECORD_PREP_MS,
            "hold": config.RECORD_HOLD_MS,
            "rest": config.RECORD_REST_MS,
            "none": config.RECORD_NONE_SEGMENT_MS,
        }.get(self.phase, 0)

    def start(self, ts: int) -> None:
        self.phase = "intro"
        self._phase_start = ts

    def _enter(self, phase: str, ts: int) -> None:
        self.phase = phase
        self._phase_start = ts
        rec = self.trials[-1] if self.trials else None
        if phase in ("hold", "none") and rec is not None:
            rec["hold_start_ms"] = ts

    def _begin_next(self, ts: int) -> None:
        if not self._queue:
            self.phase = "done"
            self.item = None
            self.trial_id = -1
            return
        self.item = self._queue.pop(0)
        self.trial_id = self._next_id
        self._next_id += 1
        self._angle_sum, self._angle_n = 0.0, 0
        self.trials.append({
            "subject": self.subject, "trial_id": self.trial_id,
            "target": self.item["target"], "behavior": self.item["behavior"],
            "start_ms": ts, "hold_start_ms": "", "hold_end_ms": "",
            "discarded": 0, "hold_frames": 0, "measured_angle_mean": "",
        })
        self._enter("prep", ts)

    def _finish_trial(self, ts: int) -> None:
        rec = self.trials[-1]
        rec["hold_end_ms"] = ts
        rec["hold_frames"] = self._angle_n if _arm_side(rec["target"]) else rec["hold_frames"]
        if self._angle_n:
            rec["measured_angle_mean"] = round(self._angle_sum / self._angle_n, 1)
        self.n_done += 1

    # ---------------- 主要介面 ----------------
    def update(self, ts: int, features: dict | None = None) -> dict:
        """推進時間；features 為本幀逐幀特徵（統計保持期間的實測角度）。回傳本幀狀態。"""
        # 統計本幀（以進入 update 時的 phase 為準）
        if self.phase in ("hold", "none") and features is not None and self.trials:
            side = _arm_side(self.item["target"])
            if side:
                self._angle_sum += features[f"{side}_shoulder_angle"]
                self._angle_n += 1
            else:
                self.trials[-1]["hold_frames"] += 1

        info = self.current(ts)

        elapsed = ts - self._phase_start
        if self.phase not in ("idle", "done") and elapsed >= self._phase_len():
            if self.phase == "intro":
                self._begin_next(ts)
            elif self.phase == "prep":
                self._enter("none" if self.item["kind"] == "none" else "hold", ts)
            elif self.phase == "hold":
                self._finish_trial(ts)
                self._enter("rest", ts)
            elif self.phase in ("rest", "none"):
                if self.phase == "none":
                    self._finish_trial(ts)
                self._begin_next(ts)
        return info

    def current(self, ts: int) -> dict:
        """本幀要寫進 CSV / 畫面的狀態。"""
        item = self.item or {}
        return {
            "phase": self.phase,
            "trial_id": self.trial_id if self.phase in ("prep", "hold", "rest", "none") else -1,
            "target": item.get("target", "") if self.phase in ("prep", "hold", "rest", "none") else "",
            "behavior": item.get("behavior", ""),
            "prompt": item.get("prompt", ""),
            "time_left_ms": max(0, self._phase_len() - (ts - self._phase_start)),
            "phase_ms": self._phase_len(),
            "progress": f"{self.n_done}/{self.n_total}",
        }

    def redo_current(self, ts: int) -> bool:
        """作廢目前試次並從 prep 重新開始（新的 trial_id）。回傳是否有作廢。"""
        if self.phase not in ("prep", "hold", "rest", "none") or self.item is None:
            return False
        rec = self.trials[-1]
        rec["discarded"] = 1
        if rec["hold_end_ms"] != "":
            self.n_done -= 1          # rest 階段作廢：已計入完成數，扣回來
        else:
            rec["hold_end_ms"] = ts
        self._queue.insert(0, self.item)
        self._begin_next(ts)
        return True


# ------------------------------------------------------------------ #
# 主程式（需要鏡頭 / 影片）

def _draw(display, info: dict, landmarks, mirrored: bool, pose_status: str, fps: float):
    import ui
    h, w = display.shape[:2]
    ui.put_text(display, f"FPS {fps:4.1f}", (10, 25))
    ui.put_text(display, pose_status, (10, 50), ui.GREEN if pose_status == "OK" else ui.RED, 0.55, 1)
    ui.put_text(display, f"{info['progress']}  trial {info['trial_id']}", (w - 260, 25), ui.WHITE, 0.65, 2)

    phase, target = info["phase"], info["target"]
    if phase == "intro":
        ui.put_text_pil(display, f"準備開始…{info['time_left_ms'] // 1000 + 1}",
                        (w // 2, h // 2 - 30), ui.YELLOW, 48, center=True)
        return
    if phase == "done":
        ui.put_text_pil(display, "錄製完成！按 q 存檔離開", (w // 2, h // 2 - 30), ui.GREEN, 44, center=True)
        return

    if info["behavior"]:
        title = f"無動作：{info['prompt']}"
    else:
        title = f"做：{ui.label_zh(target)}"
    ui.put_text_pil(display, title, (w // 2, 50), ui.CYAN, 42, center=True)

    sub = {
        "prep": "準備…",
        "hold": "連續跳！" if target == "jump" else "保持住！",
        "rest": "放下休息",
        "none": "照提示自然做（錄製中）",
    }.get(phase, "")
    color = ui.GREEN if phase in ("hold", "none") else ui.YELLOW
    ui.put_text_pil(display, sub, (w // 2, h - ui.BOTTOM_MSG_OFFSET), color, 40, center=True)

    side = _arm_side(target)
    if side and phase in ("prep", "hold") and landmarks is not None:
        ui.draw_target_line(display, landmarks, side, float(target.split("_")[1]), mirrored)
    ui.draw_countdown_bar(display, info["time_left_ms"], info["phase_ms"])


def run(args):
    import cv2
    import ui
    from calibration import Calibrator, baseline_update_ok
    from framing import check_framing, draw_framing_guide, out_of_frame
    from classifiers.rule import RuleClassifier
    from features import compute_frame_features
    from pose import PoseEstimator
    from source import FrameSource
    from window import SlidingWindow

    labels = args.labels or GAME_LABELS
    items = make_items(labels, args.trials, include_actions=not args.none_only,
                       include_none=not args.skip_none, seed=args.seed)
    schedule = RecordSchedule(items, subject=args.subject)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out_dir)
    stem = f"{args.subject}_{stamp}"
    writer = RawWriter(out_dir / f"{stem}_frames.csv")
    video_writer = None

    source = FrameSource(args.video)
    estimator = PoseEstimator()
    rule = RuleClassifier()
    win = SlidingWindow()
    calibrator, calib = Calibrator(), None
    framing_ok_since = None              # 取景連續合格的起點（ts）
    framing_done = args.skip_framing_check
    calib_ts: list[int] = []             # 校正期間時間戳，用來估實際 FPS（影片寫入速度）
    video_frame = -1
    mirrored, paused = config.MIRROR_DISPLAY, False
    fps, last_time, display = 0.0, time.monotonic(), None
    can_update_baseline = False

    print(f"受試者 {args.subject}：共 {schedule.n_total} 個項目。先檢查取景，再自然站立 3 秒校正。")
    try:
        while True:
            if not paused:
                frame, ts = source.read()
                if frame is None:
                    print("影片結束或讀不到畫面。")
                    break
                # 影片在校正完成後才開始寫（寫原始影格，未畫骨架）
                if video_writer is not None:
                    video_writer.write(frame)
                    video_frame += 1

                landmarks = estimator.detect(frame, ts)
                features = raw = None
                pose_status = "No person detected"
                if landmarks is not None:
                    features, raw, missing = compute_frame_features(landmarks, frame.shape[1::-1])
                    ui.draw_skeleton(frame, landmarks, config.VISIBILITY_THRESHOLD)
                    pose_status = "Step back (shoulders not visible)" if missing else "OK"

                display = cv2.flip(frame, 1) if mirrored else frame
                if features is not None:
                    ui.draw_angle_labels(display, landmarks, features, mirrored)

                now = time.monotonic()
                dt = now - last_time
                last_time = now
                if dt > 0:
                    fps = 0.9 * fps + 0.1 / dt if fps else 1.0 / dt

                h, w = display.shape[:2]
                if not framing_done:
                    # ---- 取景檢查 ----
                    if landmarks is None:
                        framing_ok_since = None
                        msgs = ["偵測不到人：請站到鏡頭前（上半身到髖部入鏡）"]
                    else:
                        res = check_framing(landmarks, w, h)
                        draw_framing_guide(display, res, mirrored)
                        msgs = res.problems or ["取景 OK，請保持不動…"]
                        if res.ok:
                            framing_ok_since = ts if framing_ok_since is None else framing_ok_since
                            if ts - framing_ok_since >= config.FRAMING_OK_MS:
                                framing_done = True
                                print("取景 OK，開始校正。")
                        else:
                            framing_ok_since = None
                    ui.put_text_pil(display, "取景檢查：請自然站立", (w // 2, 50), ui.CYAN, 40, center=True)
                    for i, m in enumerate(msgs):
                        color = ui.GREEN if m.startswith("取景 OK") else ui.RED
                        ui.put_text_pil(display, m, (w // 2, h - ui.BOTTOM_MSG_OFFSET - 50 * (len(msgs) - 1 - i)),
                                        color, 32, center=True)
                elif calib is None:
                    msg, done = calibrator.feed(ts, features, raw)
                    calib_ts.append(ts)
                    if done:
                        if calibrator.success:
                            calib = calibrator.result
                            schedule.start(ts)
                            print("校正成功，開始錄製。")
                            if args.save_video:
                                span = calib_ts[-1] - calib_ts[0]
                                rec_fps = (len(calib_ts) - 1) * 1000 / span if span > 0 else config.CAMERA_FPS
                                video_writer = cv2.VideoWriter(
                                    str(out_dir / f"{stem}_video.mp4"),
                                    cv2.VideoWriter_fourcc(*"mp4v"), round(rec_fps, 2), (w, h))
                                print(f"實測 FPS {rec_fps:.1f}，影片以此速度寫入。")
                            if rec_fps_warn(calib_ts):
                                print(f"[注意] 實測 FPS 只有 {rec_fps_warn(calib_ts):.1f}，"
                                      "光線不足時相機會自動降幀，請開燈補光。")
                        else:
                            print(f"[校正失敗] {msg} → 重試")
                            calibrator = Calibrator()
                            calib_ts = []
                    ui.put_text_pil(display, msg, (w // 2, h - ui.BOTTOM_MSG_OFFSET), ui.YELLOW, 36, center=True)
                else:
                    feat_ext = None
                    if features is not None and raw is not None and calib.shoulder_width_ok(raw):
                        feat_ext = calib.add_hip_rise(features, raw)

                    # 與遊戲相同的基準 EMA 更新，讓錄到的 hip_rise 與即時判定一致
                    win_result = win.feed(ts, feat_ext)
                    if win.last_produced:
                        can_update_baseline = (win_result is not None and
                                               baseline_update_ok(rule.predict(win_result)[0], win_result))
                    if can_update_baseline and feat_ext is not None:
                        calib.update_base_hip(raw["hip_y_px"], dt, raw["shoulder_y_px"])

                    info = schedule.update(ts, feat_ext)
                    # CSV 記錄所有出畫面的點（含選用點、不含容許量，供分析）；
                    # 紅字只在肩 / 手肘超出容許量時出現；蹲下、跳躍只看肩膀
                    # （手臂垂著時手肘掉出下緣不影響判定）
                    oof = (out_of_frame(landmarks, w, h, include_optional=True)
                           if landmarks is not None else [])
                    oof_bad = (out_of_frame(landmarks, w, h, tolerant=True)
                               if landmarks is not None else [])
                    row = {"subject": args.subject, "timestamp_ms": ts,
                           "trial_id": info["trial_id"], "target": info["target"],
                           "phase": info["phase"], "behavior": info["behavior"],
                           "valid": int(feat_ext is not None),
                           "video_frame": video_frame if video_writer is not None else "",
                           "out_of_frame": ",".join(oof)}
                    if feat_ext is not None:
                        row.update(feat_ext)
                        row.update(raw)
                    if info["phase"] != "done":
                        writer.write(row)
                    _draw(display, info, landmarks, mirrored, pose_status, fps)
                    if info["target"] in ("squat", "jump"):
                        oof_bad = [p for p in oof_bad if "shoulder" in p]
                    if oof_bad and info["phase"] in ("hold", "none"):
                        ui.put_text_pil(display, f"出畫面：{'、'.join(oof_bad[:3])}（往後退；這次可按 x 重錄）",
                                        (w // 2, 110), ui.RED, 30, center=True)

            if display is not None:
                if paused:
                    h, w = display.shape[:2]
                    ui.put_text_pil(display, "暫停中（空白鍵繼續，本次試次會重錄）",
                                    (w // 2, h // 2), ui.YELLOW, 36, center=True)
                cv2.imshow("Stretch Game - recorder", display)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("m"):
                mirrored = not mirrored
            if key == ord("x") and calib is not None and not paused:
                if schedule.redo_current(source.last_ts or 0):
                    print(f"作廢並重錄：{schedule.item['target']} {schedule.item['behavior']}")
            if key == ord(" "):
                paused = not paused
                if not paused and calib is not None:
                    schedule.redo_current(source.last_ts or 0)
                    win.reset()
    finally:
        source.release()
        estimator.close()
        writer.close()
        if video_writer is not None:
            video_writer.release()
        cv2.destroyAllWindows()
        trials_path = out_dir / f"{stem}_trials.csv"
        write_trials(trials_path, schedule.trials)
        kept = sum(1 for t in schedule.trials if not t["discarded"])
        print(f"逐幀特徵：{writer.path}")
        print(f"試次紀錄：{trials_path}（有效 {kept} / 共 {len(schedule.trials)}）")


def rec_fps_warn(ts_list: list[int], low: float = 20.0) -> float | None:
    """校正期間實測 FPS 低於 low 時回傳該 FPS（提醒補光），否則 None。"""
    if len(ts_list) < 2 or ts_list[-1] == ts_list[0]:
        return None
    fps = (len(ts_list) - 1) * 1000 / (ts_list[-1] - ts_list[0])
    return fps if fps < low else None


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="錄製訓練資料（自動標記）")
    ap.add_argument("--subject", required=True, help="受試者代號，例如 S1（留一人交叉驗證用）")
    ap.add_argument("--labels", nargs="+", choices=GAME_LABELS, help="只錄這些動作（預設 10 種全錄）")
    ap.add_argument("--trials", type=int, default=config.RECORD_TRIALS_PER_LABEL, help="每種動作錄幾次")
    ap.add_argument("--none-only", action="store_true", help="只錄無動作腳本")
    ap.add_argument("--skip-none", action="store_true", help="不錄無動作腳本")
    ap.add_argument("--seed", type=int, default=None, help="動作順序隨機種子")
    ap.add_argument("--video", help="影片檔路徑；不給就用 Webcam")
    ap.add_argument("--save-video", action="store_true", help="同時存原始影片（人工抽查用）")
    ap.add_argument("--out-dir", default=str(config.DATA_DIR / "raw"))
    ap.add_argument("--skip-framing-check", action="store_true",
                    help="跳過取景檢查（只在用 --video 測流程時使用）")
    return ap.parse_args(argv)


if __name__ == "__main__":
    run(parse_args())
