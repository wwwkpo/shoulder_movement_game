"""用錄製時存的影片重算逐幀特徵（特徵 / 有效幀規則改了之後不必重錄）。

用法：
    python tools/reprocess.py                          # 重算 data/raw 底下所有有影片的 session
    python tools/reprocess.py data/raw/S1_..._frames.csv
    python tools/reprocess.py --out-dir data/reprocessed   # 寫到別的資料夾，不動原檔

做法
----
1. 逐幀 CSV 的標記（trial_id / target / phase / behavior / timestamp_ms）照舊沿用，
   只重算特徵：對影片每一幀重跑 MediaPipe → compute_frame_features（含畫面尺寸、
   選用關鍵點、出畫面容許量）。
2. CSV 列 ↔ 影片幀的對應：
   - 新檔有 video_frame 欄，直接用。
   - 舊檔（6d2e6ce 之前）沒有：影片從校正就開始錄、結束畫面（done）也照錄，
     CSV 第 i 列 = 影片第 offset + i 幀。offset 用髖部像素高度自動對齊
     （比對舊 CSV 的 hip_y_px 與重跑結果），並檢查結尾段也對得上。
3. hip_rise / shoulder_rise 基準：用重算後 intro 階段（校正後倒數、自然站立）的有效幀中位數，
   之後照錄製時同樣的規則做 EMA 更新（baseline_update_ok）。
4. 試次 CSV 的 hold_frames / measured_angle_mean 依新特徵重算；作廢標記照舊。

寫回原位時，第一次會把原檔備份成 *_frames.orig.csv / *_trials.orig.csv，
之後每次重算都從 .orig 讀標記，可以重複執行。影片不會被修改。
"""
import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
from tools.dataset import (  # noqa: E402
    RawWriter, load_frames, load_trials, write_trials,
)

ALIGN_ROWS = 300      # 對齊時比對的列數（開頭、結尾各一段）
ALIGN_MAX_ERR = 0.1   # 對齊後髖部高度中位誤差上限（肩寬倍數）；超過就停下來不寫檔


# ------------------------------------------------------------------ #
# 對齊

def align_offset(old_hip: np.ndarray, new_hip: np.ndarray, max_offset: int,
                 n: int = ALIGN_ROWS) -> tuple[int, float]:
    """找 offset 使 new_hip[offset + i] ≈ old_hip[i]（只比對兩邊都有值的前 n 列）。

    old_hip：舊 CSV 每列的 hip_y_px（無效幀 NaN）；new_hip：重跑後每個影片幀的 hip_y_px。
    回傳 (offset, 中位絕對誤差 px)。
    """
    old = old_hip[:n]
    best = (0, float("inf"))
    for off in range(max_offset + 1):
        seg = new_hip[off:off + len(old)]
        if len(seg) < len(old):
            break
        diff = np.abs(seg - old)
        diff = diff[~np.isnan(diff)]
        if len(diff) < 10:
            continue
        err = float(np.median(diff))
        if err < best[1]:
            best = (off, err)
    return best


def tail_error(old_hip: np.ndarray, new_hip: np.ndarray, offset: int,
               n: int = ALIGN_ROWS) -> float:
    """用選定的 offset 比對最後 n 列，確認中途沒有掉幀造成錯位。"""
    idx = np.arange(max(0, len(old_hip) - n), len(old_hip))
    vf = idx + offset
    ok = vf < len(new_hip)
    diff = np.abs(new_hip[vf[ok]] - old_hip[idx[ok]])
    diff = diff[~np.isnan(diff)]
    return float(np.median(diff)) if len(diff) else float("nan")


# ------------------------------------------------------------------ #
# 重跑姿勢

def detect_video(video_path: Path, frame_dt_ms: float, only: set | None = None):
    """逐幀跑 MediaPipe，回傳 (landmarks 清單（沒偵測到為 None）, (寬, 高))。

    MediaPipe 的時間戳用影片自身的 FPS（讀不到才用 frame_dt_ms）。
    only：只偵測這些幀（CSV 的 video_frame），其他幀回傳 None —— 依時間補幀寫入的影片
    （TimedVideoWriter）有很多重複的補幀，不必重跑。
    """
    import cv2
    from pose import PoseEstimator
    cap = cv2.VideoCapture(str(video_path))
    vfps = cap.get(cv2.CAP_PROP_FPS)
    if vfps and vfps > 0:
        frame_dt_ms = 1000.0 / vfps
    est = PoseEstimator()
    out, size, i = [], None, 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            size = (frame.shape[1], frame.shape[0])
            if only is not None and i not in only:
                out.append(None)
                i += 1
                continue
            out.append(est.detect(frame, int(round(i * frame_dt_ms)) + 1))
            i += 1
            if i % 1000 == 0:
                print(f"  …{i} 幀")
    finally:
        cap.release()
        est.close()
    return out, size


def hip_y_series(landmarks: list) -> np.ndarray:
    """每幀髖部中心像素 y（與 features.raw['hip_y_px'] 相同定義）；沒偵測到為 NaN。"""
    from pose import L_HIP, R_HIP
    return np.array([np.nan if lm is None else (lm[L_HIP, 1] + lm[R_HIP, 1]) / 2
                     for lm in landmarks])


# ------------------------------------------------------------------ #
# 重算特徵（與 tools/record.py 錄製時的流程一致）

def initial_calibration(feats: list, raws: list, phases: np.ndarray, ts: np.ndarray):
    """intro（站立倒數）有效幀的中位數當基準；intro 沒有有效幀就用前 3 秒。"""
    from calibration import CalibrationResult
    def usable(i):   # 校正要看得到髖部（與 Calibrator 相同）
        return raws[i] is not None and not np.isnan(raws[i]["hip_y_px"])

    pick = [i for i, p in enumerate(phases) if p == "intro" and usable(i)]
    if not pick:
        t_end = ts[0] + config.CALIBRATION_SEC * 1000
        pick = [i for i in range(len(ts)) if ts[i] <= t_end and usable(i)]
    if not pick:
        raise ValueError("開頭找不到有效的站立幀，無法建立 hip_rise 基準")
    hip_ankle = np.array([feats[i]["hip_ankle_height"] for i in pick])
    return CalibrationResult(
        base_hip_y_px=float(np.median([raws[i]["hip_y_px"] for i in pick])),
        base_shoulder_width_px=float(np.median([raws[i]["shoulder_width_px"] for i in pick])),
        base_hip_ankle_height=(float("nan") if np.all(np.isnan(hip_ankle))
                               else float(np.nanmedian(hip_ankle))),
        base_shoulder_y_px=float(np.median([raws[i]["shoulder_y_px"] for i in pick])),
    )


def recompute_rows(frames: pd.DataFrame, row_landmarks: list, frame_size) -> list[dict]:
    """依時間順序重算每列特徵；回傳 RAW_COLUMNS 格式的 dict 清單。"""
    from calibration import baseline_update_ok
    from classifiers.rule import RuleClassifier
    from features import compute_frame_features
    from framing import out_of_frame
    from window import SlidingWindow

    ts = frames["timestamp_ms"].to_numpy()
    feats, raws = [], []
    for lm in row_landmarks:
        f = raw = None
        if lm is not None:
            f, raw, _ = compute_frame_features(lm, frame_size)
        feats.append(f)
        raws.append(raw)
    calib = initial_calibration(feats, raws, frames["phase"].to_numpy(), ts)

    rule, win = RuleClassifier(), SlidingWindow()
    can_update = False
    rows = []
    for i, r in enumerate(frames.itertuples(index=False)):
        f, raw, lm = feats[i], raws[i], row_landmarks[i]
        feat_ext = None
        if f is not None and raw is not None and calib.shoulder_width_ok(raw):
            feat_ext = calib.add_hip_rise(f, raw)
        win_result = win.feed(int(ts[i]), feat_ext)
        if win.last_produced:
            can_update = (win_result is not None and
                          baseline_update_ok(rule.predict(win_result)[0], win_result))
        if can_update and feat_ext is not None and i > 0:
            calib.update_base_hip(raw["hip_y_px"], (ts[i] - ts[i - 1]) / 1000,
                                  raw["shoulder_y_px"])
        oof = out_of_frame(lm, *frame_size, include_optional=True) if lm is not None else []
        row = {"subject": r.subject, "timestamp_ms": int(ts[i]), "trial_id": r.trial_id,
               "target": r.target, "phase": r.phase, "behavior": r.behavior,
               "valid": int(feat_ext is not None), "video_frame": r.video_frame,
               "out_of_frame": ",".join(oof)}
        if feat_ext is not None:
            row.update(feat_ext)
            row.update(raw)
        rows.append(row)
    return rows


def recompute_trials(trials: pd.DataFrame, rows: list[dict]) -> pd.DataFrame:
    """依新特徵重算 hold_frames / measured_angle_mean（規則同 RecordSchedule）。"""
    df = pd.DataFrame(rows)
    held = df[df["phase"].isin(["hold", "none"]) & (df["valid"] == 1)]
    trials = trials.copy()
    trials["measured_angle_mean"] = trials["measured_angle_mean"].astype(object)
    for k, t in trials.iterrows():
        h = held[held["trial_id"] == t["trial_id"]]
        side = "L" if t["target"].startswith("left_") else "R" if t["target"].startswith("right_") else None
        trials.at[k, "hold_frames"] = len(h)
        trials.at[k, "measured_angle_mean"] = (
            round(float(h[f"{side}_shoulder_angle"].mean()), 1) if side and len(h) else "")
    return trials


# ------------------------------------------------------------------ #
# session

def _orig_path(path: Path) -> Path:
    return path.with_name(path.name.replace(".csv", ".orig.csv"))


def reprocess_session(frames_path: Path, out_dir: Path | None = None) -> dict:
    frames_path = Path(frames_path)
    stem = frames_path.name.replace("_frames.csv", "")
    trials_path = frames_path.with_name(f"{stem}_trials.csv")
    video_path = frames_path.with_name(f"{stem}_video.mp4")
    if not video_path.is_file():
        raise FileNotFoundError(f"{video_path.name} 不存在：沒存影片的 session 無法重算")

    # 標記一律從原始檔讀（寫回原位時原始檔在 .orig）
    src_frames = _orig_path(frames_path) if _orig_path(frames_path).is_file() else frames_path
    src_trials = _orig_path(trials_path) if _orig_path(trials_path).is_file() else trials_path
    frames = load_frames(src_frames).sort_values("timestamp_ms").reset_index(drop=True)
    # 標記照原始試次 CSV（不套用 *_excluded.csv，排除紀錄另存、不寫進重算結果）
    trials = load_trials(src_trials, apply_excluded=False) if src_trials.is_file() else None

    frame_dt = float(np.median(np.diff(frames["timestamp_ms"]))) if len(frames) > 1 else 33.0
    print(f"[{stem}] {len(frames)} 列，重跑影片姿勢偵測…")
    has_vf = "video_frame" in frames.columns and frames["video_frame"].notna().all()
    # 有 video_frame 時只偵測用得到的幀（舊檔要整段偵測才能對齊）
    only = set(frames["video_frame"].astype(int)) if has_vf else None
    landmarks, frame_size = detect_video(video_path, frame_dt, only)
    new_hip = hip_y_series(landmarks)

    info = {"session": stem, "rows": len(frames), "video_frames": len(landmarks)}
    if has_vf:
        frames["video_frame"] = frames["video_frame"].astype(int)
        info["offset"] = "video_frame 欄"
    else:
        old_hip = pd.to_numeric(frames["hip_y_px"], errors="coerce").to_numpy()
        sw = float(np.nanmedian(pd.to_numeric(frames["shoulder_width_px"], errors="coerce")))
        max_off = len(landmarks) - len(frames)
        if max_off < 0:
            raise ValueError(f"影片幀數 {len(landmarks)} 少於 CSV 列數 {len(frames)}，無法對應")
        off, err = align_offset(old_hip, new_hip, max_off)
        tail = tail_error(old_hip, new_hip, off)
        info.update(offset=off, head_err_sw=round(err / sw, 3), tail_err_sw=round(tail / sw, 3))
        print(f"  自動對齊：offset={off}，開頭誤差 {err / sw:.3f}、結尾誤差 {tail / sw:.3f} 肩寬")
        if not (err / sw <= ALIGN_MAX_ERR and tail / sw <= ALIGN_MAX_ERR):
            raise ValueError(f"對齊失敗（誤差超過 {ALIGN_MAX_ERR} 肩寬），不寫檔：{info}")
        frames["video_frame"] = np.arange(len(frames)) + off

    vf = frames["video_frame"].to_numpy()
    if vf.max() >= len(landmarks):
        raise ValueError(f"video_frame 最大 {vf.max()} 超出影片幀數 {len(landmarks)}")
    rows = recompute_rows(frames, [landmarks[v] for v in vf], frame_size)

    # 寫檔
    if out_dir is None:
        for p in (frames_path, trials_path):
            if p.is_file() and not _orig_path(p).is_file():
                shutil.copy2(p, _orig_path(p))
        out_frames, out_trials = frames_path, trials_path
    else:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_frames, out_trials = out_dir / frames_path.name, out_dir / trials_path.name
    w = RawWriter(out_frames)
    for r in rows:
        w.write(r)
    w.close()
    if trials is not None:
        write_trials(out_trials, recompute_trials(trials, rows).to_dict("records"))

    new = pd.DataFrame(rows)
    info["valid_old"] = round(float(frames["valid"].mean()), 3)
    info["valid_new"] = round(float(new["valid"].mean()), 3)
    by_phase = pd.DataFrame({"舊": frames.groupby("phase")["valid"].mean(),
                             "新": new.groupby("phase")["valid"].mean()}).round(2)
    print(f"  有效幀 {info['valid_old']:.1%} → {info['valid_new']:.1%}")
    print("  " + by_phase.to_string().replace("\n", "\n  "))
    print(f"  → {out_frames}")
    return info


def main(argv=None):
    ap = argparse.ArgumentParser(description="用錄製影片重算逐幀特徵")
    ap.add_argument("frames", nargs="*", help="*_frames.csv；不給就處理 --data 底下全部")
    ap.add_argument("--data", default=str(config.DATA_DIR / "raw"))
    ap.add_argument("--out-dir", help="寫到這個資料夾（不給 = 寫回原位，原檔備份成 .orig.csv）")
    args = ap.parse_args(argv)
    paths = [Path(p) for p in args.frames] or sorted(Path(args.data).glob("*_frames.csv"))
    done = 0
    for p in paths:
        if not p.with_name(p.name.replace("_frames.csv", "_video.mp4")).is_file():
            print(f"[略過] {p.name}：沒有影片")
            continue
        reprocess_session(p, Path(args.out_dir) if args.out_dir else None)
        done += 1
    print(f"完成 {done} 個 session。")


if __name__ == "__main__":
    main()
