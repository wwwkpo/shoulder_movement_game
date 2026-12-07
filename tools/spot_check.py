"""人工抽查工具（M6）：比對目標角度與實測角度，並抽出 20% 試次供看影片確認。

用法：
    python tools/spot_check.py                      # 讀 data/raw 全部 *_trials.csv
    python tools/spot_check.py --ratio 0.2 --seed 0

輸出：
  1. 各側舉類別「目標角度 vs 保持期間實測平均肩角」（平均、標準差、最大偏差）
  2. 實測角度落在別的等級區間的試次（可能標錯或沒舉到位，優先檢查）
  3. 保持期間有關節出畫面的試次（取景問題，資料不可信）
     只看會影響判定的點：手臂動作 / 無動作看肩、手肘；蹲下、跳躍只看肩膀
     （CSV 的 out_of_frame 也記手腕、膝、腳踝，它們是選用點，出畫面不影響）
  4. 隨機抽 ratio 比例的試次清單（含影片中的時間點），寫到 data/spot_check.csv

影片時間點用 frames.csv 的 video_frame ÷ 影片檔的 FPS 計算，和播放器顯示的時間一致。
舊錄製檔沒有 video_frame 欄位時無法對應，video_time_s 留空。
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
from classifiers.rule import _angle_grade  # noqa: E402
from tools.dataset import load_frames, load_trials  # noqa: E402


def _video_fps(path: Path) -> float | None:
    if not path.is_file():
        return None
    import cv2
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return fps if fps and fps > 0 else None


def session_frame_info(frames_path: Path) -> pd.DataFrame:
    """每個試次：保持開始的影片時間（秒）、保持期間出畫面的幀比例。"""
    f = load_frames(frames_path)
    hold = f[f["phase"].isin(["hold", "none"])]
    out = pd.DataFrame({"trial_id": sorted(hold["trial_id"].unique())})
    if "out_of_frame" in f.columns:
        def bad(row):
            pts = ("shoulder",) if row["target"] in ("squat", "jump") else ("shoulder", "elbow")
            return any(p and any(k in p for k in pts) for p in row["out_of_frame"].split(","))
        hold = hold.assign(_bad=hold.apply(bad, axis=1))
        oof = hold.groupby("trial_id")["_bad"].mean()
        out["out_of_frame_ratio"] = out["trial_id"].map(oof).round(2)
    else:
        out["out_of_frame_ratio"] = float("nan")
    fps = _video_fps(frames_path.with_name(frames_path.name.replace("_frames.csv", "_video.mp4")))
    if "video_frame" in f.columns and fps:
        vf = pd.to_numeric(hold["video_frame"], errors="coerce")
        first = vf.groupby(hold["trial_id"]).min()
        out["video_time_s"] = (out["trial_id"].map(first) / fps).round(1)
    else:
        out["video_time_s"] = float("nan")
    return out


def main():
    ap = argparse.ArgumentParser(description="目標角度 vs 實測角度 + 20% 抽查清單")
    ap.add_argument("--data", default=str(config.DATA_DIR / "raw"))
    ap.add_argument("--ratio", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(config.DATA_DIR / "spot_check.csv"))
    args = ap.parse_args()

    files = sorted(Path(args.data).glob("*_trials.csv"))
    if not files:
        sys.exit(f"{args.data} 底下沒有 *_trials.csv")
    parts = []
    for f in files:
        t = load_trials(f)
        t["session"] = f.name.replace("_trials.csv", "")
        fp = f.with_name(f.name.replace("_trials.csv", "_frames.csv"))
        if fp.is_file():
            t = t.merge(session_frame_info(fp), on="trial_id", how="left")
        parts.append(t)
    trials = pd.concat(parts, ignore_index=True)
    trials = trials[trials["discarded"] == 0].copy()

    arm = trials[trials["target"].str.match(r"^(left|right)_\d+$")].copy()
    arm["target_angle"] = arm["target"].str.split("_").str[1].astype(float)
    arm["measured_angle_mean"] = pd.to_numeric(arm["measured_angle_mean"], errors="coerce")
    arm["error"] = arm["measured_angle_mean"] - arm["target_angle"]
    arm["measured_grade"] = arm["measured_angle_mean"].apply(
        lambda a: _angle_grade(a) if pd.notna(a) else None)

    print("== 目標角度 vs 實測平均肩角（保持期間）==")
    summary = arm.groupby("target").agg(
        n=("error", "size"), measured_mean=("measured_angle_mean", "mean"),
        error_mean=("error", "mean"), error_std=("error", "std"),
        error_absmax=("error", lambda e: e.abs().max()))
    print(summary.round(1).to_string())

    off = arm[arm["measured_grade"] != arm["target_angle"]]
    print(f"\n== 實測角度落在其他等級的試次：{len(off)} 筆（優先人工檢查）==")
    if len(off):
        print(off[["session", "trial_id", "target", "measured_angle_mean"]].to_string(index=False))

    if "out_of_frame_ratio" not in trials.columns or trials["out_of_frame_ratio"].isna().all():
        print("\n（舊錄製檔沒有出畫面紀錄，無法檢查取景；影片時間點也無法對應）")
    else:
        bad = trials[trials["out_of_frame_ratio"] > 0.2]
        print(f"\n== 保持期間 > 20% 的幀有肩 / 手肘出畫面：{len(bad)} 筆（取景問題，資料不可信）==")
        if len(bad):
            print(bad[["session", "trial_id", "target", "out_of_frame_ratio", "video_time_s"]]
                  .to_string(index=False))

    sample = pd.concat([g.sample(frac=args.ratio, random_state=args.seed)
                        for _, g in trials.groupby("subject")])
    for col in ("video_time_s", "out_of_frame_ratio"):
        if col not in sample.columns:
            sample[col] = float("nan")
    cols = ["session", "subject", "trial_id", "target", "behavior", "video_time_s",
            "measured_angle_mean", "out_of_frame_ratio"]
    sample[cols].assign(ok="").to_csv(args.out, index=False, encoding="utf-8-sig")
    print(f"\n已抽 {len(sample)} / {len(trials)} 個試次 → {args.out}（看影片後在 ok 欄填 Y/N）")


if __name__ == "__main__":
    main()
