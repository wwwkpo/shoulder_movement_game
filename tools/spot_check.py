"""人工抽查工具（M6）：比對目標角度與實測角度，並抽出 20% 試次供看影片確認。

用法：
    python tools/spot_check.py                      # 讀 data/raw 全部 *_trials.csv
    python tools/spot_check.py --ratio 0.2 --seed 0

輸出：
  1. 各側舉類別「目標角度 vs 保持期間實測平均肩角」（平均、標準差、最大偏差）
  2. 實測角度落在別的等級區間的試次（可能標錯或沒舉到位，優先檢查）
  3. 隨機抽 ratio 比例的試次清單（含影片中的時間點），寫到 data/spot_check.csv
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
from classifiers.rule import _angle_grade  # noqa: E402
from tools.dataset import load_trials  # noqa: E402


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

    sample = trials.groupby("subject", group_keys=False).apply(
        lambda g: g.sample(frac=args.ratio, random_state=args.seed))
    # 影片時間點：影片從錄製開始算，hold_start_ms 即影片中的毫秒位置（近似）
    sample = sample.assign(video_time_s=(pd.to_numeric(sample["hold_start_ms"]) / 1000).round(1))
    cols = ["session", "subject", "trial_id", "target", "behavior", "video_time_s",
            "measured_angle_mean"]
    sample[cols].assign(ok="").to_csv(args.out, index=False, encoding="utf-8-sig")
    print(f"\n已抽 {len(sample)} / {len(trials)} 個試次 → {args.out}（看影片後在 ok 欄填 Y/N）")


if __name__ == "__main__":
    main()
