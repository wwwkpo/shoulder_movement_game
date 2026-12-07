"""事後排除試次：錄完才發現不能用的資料，不改原始 CSV，另存排除紀錄（*_excluded.csv）。

用法：
    python tools/exclude.py --subject S1 --labels left_135 left_180 right_135 right_180 \\
        --reason "站太近，手肘被放錯位置"
    python tools/exclude.py --session S1_20261207_164300 --trials 12 18
    python tools/exclude.py --list                       # 列出目前所有排除紀錄
    python tools/exclude.py --subject S1 --labels left_135 --restore   # 還原（移除排除紀錄）

只影響「之後讀取」：tools/dataset.py、train_eval.py、spot_check.py 讀試次時把這些試次當作廢
（discarded=1）；tools/reprocess.py 重算不會蓋掉排除紀錄。刪掉 *_excluded.csv 就完全還原。
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
from tools.dataset import (  # noqa: E402
    EXCLUDED_COLUMNS, excluded_path, load_excluded, load_trials, session_stem, write_excluded,
)


def trial_files(data_dir, subject: str | None = None, session: str | None = None) -> list[Path]:
    """符合條件的原始試次 CSV（不含 .orig 備份）。"""
    out = []
    for p in sorted(Path(data_dir).glob("*_trials.csv")):
        stem = session_stem(p)
        if session and stem != session:
            continue
        if subject and not stem.startswith(f"{subject}_"):
            continue
        out.append(p)
    return out


def update(trials_path: Path, labels=None, trial_ids=None, reason: str = "",
           restore: bool = False) -> tuple[int, int]:
    """新增（或 restore=True 時移除）排除紀錄。回傳 (影響的試次數, 排除後總數)。"""
    trials = load_trials(trials_path, apply_excluded=False)
    pick = trials
    if labels:
        pick = pick[pick["target"].isin(labels)]
    if trial_ids:
        pick = pick[pick["trial_id"].astype(int).isin(trial_ids)]
    if not restore:
        pick = pick[pick["discarded"] == 0]      # 錄製時已作廢的不必再記
    ids = set(pick["trial_id"].astype(int))

    ex = load_excluded(trials_path)
    if restore:
        changed = int(ex["trial_id"].isin(ids).sum())
        ex = ex[~ex["trial_id"].isin(ids)]
    else:
        new = pick[~pick["trial_id"].astype(int).isin(set(ex["trial_id"]))]
        changed = len(new)
        add = pd.DataFrame({"trial_id": new["trial_id"].astype(int),
                            "target": new["target"], "reason": reason})
        ex = pd.concat([ex, add], ignore_index=True)[EXCLUDED_COLUMNS]
    write_excluded(trials_path, ex)
    return changed, len(ex)


def show(data_dir) -> None:
    found = False
    for p in sorted(Path(data_dir).glob("*_excluded.csv")):
        found = True
        ex = load_excluded(p)
        print(f"[{session_stem(p)}] 排除 {len(ex)} 個試次")
        for (target, reason), g in ex.groupby(["target", "reason"]):
            print(f"  {target:10s} ×{len(g):3d}  {reason}")
    if not found:
        print("沒有排除紀錄。")


def main(argv=None):
    ap = argparse.ArgumentParser(description="事後排除（或還原）試次，不改原始 CSV")
    ap.add_argument("--data", default=str(config.DATA_DIR / "raw"))
    ap.add_argument("--subject", help="只處理這位受試者的 session")
    ap.add_argument("--session", help="只處理這個 session（例如 S1_20261207_164300）")
    ap.add_argument("--labels", nargs="+", help="排除這些類別的試次")
    ap.add_argument("--trials", nargs="+", type=int, help="排除這些 trial_id")
    ap.add_argument("--reason", default="", help="排除原因（記在紀錄檔）")
    ap.add_argument("--restore", action="store_true", help="移除排除紀錄（還原）")
    ap.add_argument("--list", action="store_true", help="列出目前所有排除紀錄")
    args = ap.parse_args(argv)

    if args.list:
        show(args.data)
        return
    if not (args.labels or args.trials):
        ap.error("請指定 --labels 或 --trials（或用 --list 查看）")
    if not (args.subject or args.session):
        ap.error("請指定 --subject 或 --session，避免誤排除所有人的資料")
    files = trial_files(args.data, args.subject, args.session)
    if not files:
        print("找不到符合的 session。")
        return
    for p in files:
        n, total = update(p, args.labels, args.trials, args.reason, args.restore)
        verb = "還原" if args.restore else "排除"
        print(f"[{session_stem(p)}] {verb} {n} 個試次（目前共排除 {total} 個）→ {excluded_path(p).name}")


if __name__ == "__main__":
    main()
