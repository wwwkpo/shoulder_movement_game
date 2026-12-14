"""錄製資料格式與離線視窗切片（M6）。

資料流程
--------
tools/record.py 錄製時只存「逐幀」特徵（data/raw/*_frames.csv），
離線再用本模組切成任意長度的視窗，因此同一份錄製可以比較 500ms / 1000ms 兩種視窗。

逐幀 CSV 欄位（RAW_COLUMNS）
---------------------------
subject, timestamp_ms, trial_id, target, phase, behavior, valid,
14 個逐幀特徵（FEATURE_NAMES + hip_rise + shoulder_rise）, hip_y_px, shoulder_width_px, shoulder_y_px,
video_frame（影片中的幀編號）, out_of_frame（超出畫面的關鍵點；舊檔沒有這兩欄）

phase：
    prep  提示出現、正在擺姿勢（不當訓練資料）
    hold  保持目標姿勢（視窗標記為 target）
    rest  放下休息（不當訓練資料）
    none  無動作腳本（視窗標記為 none，behavior 記錄是哪種行為）

試次 CSV（*_trials.csv，TRIAL_COLUMNS）記錄每個試次的起訖時間與是否作廢。

事後排除（*_excluded.csv，EXCLUDED_COLUMNS，tools/exclude.py 產生）：
錄完才發現不能用的試次（例如站太近、135° / 180° 手肘被放錯位置）記在獨立的小檔，
load_trials() 讀取時把它們標成 discarded=1（並加 excluded=1 欄）。
原始試次 CSV 不改，刪掉排除紀錄就能還原；tools/reprocess.py 重算時也不會被蓋掉。

視窗標記規則
------------
視窗涵蓋的所有幀（timestamp ∈ [end - window_ms, end]）都屬於「同一個未作廢試次」
且 phase 都是 hold（或都是 none）→ label = target；否則 label = ""（過渡視窗）。
過渡視窗仍保留（features 照算），供 train_eval 模擬即時判定（judge）使用。

transition 欄（過渡實驗用）
--------------------------
視窗完全落在同一個未作廢「動作」試次的 prep 或 rest 內 → transition = 1。
prep 視窗另需在保持開始前 TRANSITION_MARGIN_MS 以上結束（排除已舉到位的尾段）。
train_eval --transition-none 會把這些視窗當 none 加進訓練，教模型「手還在動不算」。
"""
import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
from features import FEATURE_NAMES  # noqa: E402
from window import SlidingWindow, WINDOW_FEATURE_NAMES  # noqa: E402

FRAME_FEATURES = FEATURE_NAMES + ["hip_rise", "shoulder_rise"]

RAW_COLUMNS = [
    "subject", "timestamp_ms", "trial_id", "target", "phase", "behavior", "valid",
    *FRAME_FEATURES, "hip_y_px", "shoulder_width_px", "shoulder_y_px",
    "video_frame",    # 這一幀在 _video.mp4 中的編號（沒存影片時空白）
    "out_of_frame",   # 超出畫面的關鍵點（逗號分隔，空白 = 都在畫面內）
]

TRIAL_COLUMNS = [
    "subject", "trial_id", "target", "behavior", "start_ms", "hold_start_ms",
    "hold_end_ms", "discarded", "hold_frames", "measured_angle_mean",
]

EXCLUDED_COLUMNS = ["trial_id", "target", "reason"]

# 視窗資料集的中繼欄位（特徵欄位接在後面，順序 = WINDOW_FEATURE_NAMES）
WINDOW_META = ["subject", "source", "timestamp_ms", "trial_id", "target",
               "phase", "behavior", "label", "valid_window", "hold_start_ms", "transition",
               "trial_discarded"]

LABELED_PHASES = ("hold", "none")


# ------------------------------------------------------------------ #
# 讀檔

def find_sessions(data_dir) -> list[tuple[Path, Path | None]]:
    """回傳 [(frames_csv, trials_csv_or_None), ...]，依檔名排序。"""
    data_dir = Path(data_dir)
    pairs = []
    for fp in sorted(data_dir.glob("*_frames.csv")):
        tp = fp.with_name(fp.name.replace("_frames.csv", "_trials.csv"))
        pairs.append((fp, tp if tp.is_file() else None))
    return pairs


def load_frames(path) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8-sig", dtype={"subject": str})
    for col in ("target", "phase", "behavior", "out_of_frame"):
        if col in df.columns:
            df[col] = df[col].fillna("").astype(str)
    df["trial_id"] = df["trial_id"].fillna(-1).astype(int)
    for col in FRAME_FEATURES:          # 舊檔沒有 shoulder_rise 等新特徵 → NaN
        if col not in df.columns:
            df[col] = np.nan
    return df


def session_stem(path) -> str:
    """S1_20261207_164300_frames.csv / _trials.orig.csv / _video.mp4 → S1_20261207_164300"""
    name = Path(path).name
    for suffix in ("_frames", "_trials", "_video", "_excluded"):
        if suffix in name:
            return name[:name.rindex(suffix)]
    return Path(path).stem


def excluded_path(path) -> Path:
    """session 的事後排除紀錄檔路徑（與 frames / trials 同資料夾）。"""
    return Path(path).with_name(f"{session_stem(path)}_excluded.csv")


def load_excluded(path) -> pd.DataFrame:
    p = excluded_path(path)
    if not p.is_file():
        return pd.DataFrame(columns=EXCLUDED_COLUMNS)
    df = pd.read_csv(p, encoding="utf-8-sig")
    df["trial_id"] = df["trial_id"].astype(int)
    df["reason"] = df["reason"].fillna("").astype(str)
    return df


def write_excluded(path, df: pd.DataFrame) -> Path:
    p = excluded_path(path)
    if df.empty:
        p.unlink(missing_ok=True)
    else:
        df[EXCLUDED_COLUMNS].sort_values("trial_id").to_csv(p, index=False, encoding="utf-8-sig")
    return p


def load_trials(path, apply_excluded: bool = True) -> pd.DataFrame:
    """讀試次 CSV；apply_excluded=True 時套用 *_excluded.csv（標成 discarded=1、excluded=1）。"""
    df = pd.read_csv(path, encoding="utf-8-sig", dtype={"subject": str})
    df["behavior"] = df["behavior"].fillna("").astype(str)
    if apply_excluded:
        ex = set(load_excluded(path)["trial_id"])
        df["excluded"] = df["trial_id"].astype(int).isin(ex).astype(int)
        df.loc[df["excluded"] == 1, "discarded"] = 1
    return df


# ------------------------------------------------------------------ #
# 切視窗

def _frame_feature_dict(row) -> dict | None:
    """valid=0 → None（整幀無效）；valid=1 時個別特徵可以是 NaN（選用關鍵點看不到）。"""
    if not int(row["valid"]):
        return None
    out = {}
    for f in FRAME_FEATURES:
        v = row[f]
        out[f] = float("nan") if v is None or v == "" else float(v)
    return out


def build_windows(frames: pd.DataFrame, window_ms: int, stride_ms: int | None = None,
                  discarded: set[int] | None = None, source: str = "",
                  margin_ms: int | None = None) -> pd.DataFrame:
    """把一個 session 的逐幀資料依時間順序餵給 SlidingWindow，回傳視窗 DataFrame。

    每產生一個視窗（有效或無效）就輸出一列；無效視窗 valid_window=0、特徵為 NaN。
    """
    discarded = discarded or set()
    margin_ms = config.TRANSITION_MARGIN_MS if margin_ms is None else margin_ms
    frames = frames.sort_values("timestamp_ms").reset_index(drop=True)
    win = SlidingWindow(window_ms=window_ms, stride_ms=stride_ms)

    ts_arr = frames["timestamp_ms"].to_numpy()
    trial_arr = frames["trial_id"].to_numpy()
    phase_arr = frames["phase"].to_numpy()

    # 每個試次的 hold 起點（供判定延遲計算）
    hold_start = (frames[frames["phase"].isin(LABELED_PHASES)]
                  .groupby("trial_id")["timestamp_ms"].min().to_dict())

    rows = []
    for i, row in enumerate(frames.itertuples(index=False)):
        r = row._asdict()
        ts = int(r["timestamp_ms"])
        result = win.feed(ts, _frame_feature_dict(r))
        if not win.last_produced:
            continue

        # 視窗涵蓋的幀：timestamp >= ts - window_ms（與 SlidingWindow._trim 一致）
        lo = int(np.searchsorted(ts_arr, ts - window_ms, side="left"))
        trials = set(trial_arr[lo:i + 1].tolist())
        phases = set(phase_arr[lo:i + 1].tolist())
        tid = int(r["trial_id"])
        label = ""
        transition = 0
        same_trial = len(trials) == 1 and tid >= 0 and tid not in discarded
        phase = next(iter(phases)) if len(phases) == 1 else None
        if same_trial and phase in LABELED_PHASES:
            label = r["target"]
        elif same_trial and r["target"] != "none" and tid in hold_start:
            if phase == "rest" or (phase == "prep" and ts <= hold_start[tid] - margin_ms):
                transition = 1

        out = {
            "subject": str(r["subject"]), "source": source, "timestamp_ms": ts,
            "trial_id": tid, "target": r["target"], "phase": r["phase"],
            "behavior": r["behavior"], "label": label,
            "valid_window": int(result is not None),
            "hold_start_ms": hold_start.get(tid, np.nan),
            "transition": transition,
            "trial_discarded": int(tid in discarded),
        }
        if result is not None:
            out.update(result)
        rows.append(out)

    df = pd.DataFrame(rows, columns=WINDOW_META + WINDOW_FEATURE_NAMES)
    return df


def build_dataset(data_dir, window_ms: int, stride_ms: int | None = None,
                  exclude_subjects=None) -> pd.DataFrame:
    """讀 data_dir 底下所有 session，切成視窗後合併。exclude_subjects 的 session 完全不讀。"""
    parts = []
    skip = set(exclude_subjects or [])
    for fp, tp in find_sessions(data_dir):
        if fp.name.split("_", 1)[0] in skip:
            continue
        frames = load_frames(fp)
        if skip and set(frames["subject"].astype(str)) & skip:
            continue
        file_subj = fp.name.split("_", 1)[0]
        ids = set(frames["subject"].astype(str)) if "subject" in frames.columns else set()
        if ids and ids != {file_subj}:
            # 錄製時檔名和內容用同一個 --subject；不一致代表事後改了檔名
            # （S3_20261210_011454 曾經內容寫 S2，留一人交叉驗證就會把兩人當成同一人）
            print(f"  警告：{fp.name} 檔名是 {file_subj}，內容 subject 欄卻是 {sorted(ids)}；"
                  "以內容為準。若檔名才對，請修正 subject 欄後重跑")
        discarded = set()
        if tp is not None:
            trials = load_trials(tp)
            discarded = set(trials.loc[trials["discarded"] == 1, "trial_id"].astype(int))
        parts.append(build_windows(frames, window_ms, stride_ms, discarded, source=fp.name))
    if not parts:
        raise FileNotFoundError(f"{data_dir} 底下找不到 *_frames.csv")
    return pd.concat(parts, ignore_index=True)


def labeled(df: pd.DataFrame) -> pd.DataFrame:
    """只留有標記且有效的視窗（訓練 / 視窗層級評估用）。"""
    return df[(df["label"] != "") & (df["valid_window"] == 1)].reset_index(drop=True)


def transitions(df: pd.DataFrame) -> pd.DataFrame:
    """過渡視窗（有效），label 改成 none（過渡實驗的額外訓練資料 / 評估用）。"""
    t = df[(df["transition"] == 1) & (df["valid_window"] == 1)].copy()
    t["label"] = "none"
    return t.reset_index(drop=True)


# ------------------------------------------------------------------ #
# 寫檔（record.py 使用）

class RawWriter:
    """逐幀 CSV 寫入器（串流寫入，錄到一半中斷也保留已錄資料）。"""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._stream = path.open("w", encoding="utf-8-sig", newline="")
        self._writer = csv.DictWriter(self._stream, fieldnames=RAW_COLUMNS)
        self._writer.writeheader()

    def write(self, row: dict) -> None:
        self._writer.writerow({k: row.get(k, "") for k in RAW_COLUMNS})

    def close(self) -> None:
        self._stream.close()


def write_trials(path: Path, trials: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=TRIAL_COLUMNS)
        w.writeheader()
        for t in trials:
            w.writerow({k: t.get(k, "") for k in TRIAL_COLUMNS})


# ------------------------------------------------------------------ #
# CLI：匯出視窗資料集 CSV

def main():
    import argparse
    ap = argparse.ArgumentParser(description="把 data/raw 的逐幀錄製切成視窗資料集 CSV")
    ap.add_argument("--data", default=str(config.DATA_DIR / "raw"))
    ap.add_argument("--window-ms", type=int, nargs="+", default=[500, 1000])
    ap.add_argument("--out-dir", default=str(config.DATA_DIR))
    args = ap.parse_args()
    for wms in args.window_ms:
        df = build_dataset(args.data, wms)
        out = Path(args.out_dir) / f"windows_{wms}.csv"
        df.to_csv(out, index=False, encoding="utf-8-sig")
        lab = labeled(df)
        print(f"[{wms}ms] 視窗 {len(df)}，有標記 {len(lab)} → {out}")
        print(lab.groupby(["subject", "label"]).size().unstack(fill_value=0).to_string())


if __name__ == "__main__":
    main()
