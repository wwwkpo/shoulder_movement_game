"""產生 docs/REPORT.md 用的圖表與數字。

執行：
    python tools/make_report_figures.py
需要：data/raw/（S1–S4 錄製）、outputs/report_v21/（train_eval 結果）、
      outputs/final_loso_s1s4/（v1 / v2 對照）、outputs/ 三回合試玩紀錄（見 PLAYS）。
輸出：docs/figures/*.png、outputs/report_v21/report_numbers.json

圖中不使用任何鏡頭影像：只用特徵數值、示意骨架、空白畫布上的介面元素。
"""
import json
import math
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

import cv2  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import config  # noqa: E402
import ui  # noqa: E402
from classifiers.rule import RuleClassifier  # noqa: E402
from features import FEATURE_NAMES  # noqa: E402
from tools.dataset import build_dataset  # noqa: E402
from tools.train_eval import simulate_trials  # noqa: E402
from window import SlidingWindow, WINDOW_FEATURE_NAMES  # noqa: E402

FIG = ROOT / "docs" / "figures"
OUT = ROOT / "outputs"
EVAL = OUT / "report_v21"
OLD = OUT / "final_loso_s1s4"
PLAYS = {"r1": "20261214_221030", "r2": "20261214_224226", "r3": "20261214_224758"}
PLAY_DESC = {"r1": "第 1 回合（v2、3 秒）", "r2": "第 2 回合（v2.1、4 秒）", "r3": "第 3 回合（v2.1、4 秒）"}

# ---------- 樣式 ----------
for p in ["/System/Library/Fonts/STHeiti Medium.ttc", "/System/Library/Fonts/Hiragino Sans GB.ttc",
          "C:/Windows/Fonts/msjh.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"]:
    if Path(p).exists():
        font_manager.fontManager.addfont(p)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=p).get_name()
        break
plt.rcParams.update({"axes.unicode_minus": False, "figure.dpi": 110, "savefig.dpi": 150,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.alpha": 0.25, "font.size": 10.5})
C = {"v1": "#9aa5b1", "v2": "#5b8def", "v21": "#1f4e9c", "ok": "#2e9e5b", "bad": "#d1495b",
     "thr": "#e07a1f", "raw": "#b8c2cc", "none": "#7f8c8d", "squat": "#8e44ad", "jump": "#16a085"}
LABELS = ["left_45", "left_90", "left_135", "left_180", "right_45", "right_90", "right_135",
          "right_180", "squat", "jump", "none"]
ZH = {k: ui.label_zh(k) for k in LABELS}
ZH["none"] = "無動作"
NUM: dict = {}


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    if fig._suptitle is not None:
        fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(FIG / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("  ", name)


# ------------------------------------------------------------------ #
# 資料
def load_dataset():
    df = build_dataset(ROOT / "data" / "raw", 500)
    feats = df[WINDOW_FEATURE_NAMES].to_dict("records")
    for name, clf in [("p_v21", RuleClassifier()), ("p_v1", RuleClassifier(config.RULE_V1))]:
        df[name] = [clf.predict(r)[0] if v else None for r, v in zip(feats, df.valid_window)]
    return df


def labeled(df):
    return df[(df.valid_window == 1) & (df.label != "") & (df.trial_discarded == 0)]


def trial_stats(df, col):
    res = []
    for _, g in df.groupby("subject"):
        g = g.sort_values("timestamp_ms")
        res.append(simulate_trials(g, g[col].values, np.where(g.valid_window, 1.0, 0.0)))
    n = sum(r["n_trials"] for r in res)
    hit = sum(r["trial_hit_rate"] * r["n_trials"] for r in res) / n
    fpm = float(np.nanmean([r["false_per_min"] for r in res]))
    return hit, fpm


def play(tag):
    s = PLAYS[tag]
    rd = lambda k: pd.read_csv(OUT / f"{k}_{s}.csv", encoding="utf-8-sig")  # noqa: E731
    f = rd("frame_features") if (OUT / f"frame_features_{s}.csv").exists() else None
    return rd("game_results"), rd("window_features"), f


# ------------------------------------------------------------------ #
# 1. 肩角 / 肘角定義示意
def fig_angle_def():
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.6))
    for ax, (title, sh_ang, elb) in zip(axes, [("肩角：上臂與軀幹的夾角", 90, 180),
                                               ("肘角：上臂與前臂的夾角", 135, 120)]):
        draw_stick(ax, l_sh=sh_ang, l_elb=elb, r_sh=15, annotate=True)
        ax.set_title(title, fontsize=12)
    fig.suptitle("角度定義（示意圖，畫面左側是受試者的右手）", fontsize=12.5)
    save(fig, "angle_definition.png")


def draw_stick(ax, l_sh=15, l_elb=180, r_sh=15, r_elb=180, rise=0.0, annotate=False, color="#34495e"):
    """示意骨架（面向鏡頭，鏡像顯示：受試者左手在畫面右邊）。角度單位：度。"""
    sw = 1.0
    sh_y = 2.0 + rise
    hip_y = 0.0 + rise * 1.2
    Ls, Rs = np.array([sw / 2, sh_y]), np.array([-sw / 2, sh_y])
    Lh, Rh = np.array([0.35, hip_y]), np.array([-0.35, hip_y])
    knee_y = -1.0 if rise > -0.3 else hip_y - 0.6
    ax.plot([Rs[0], Ls[0]], [sh_y, sh_y], color=color, lw=3)
    ax.plot([Rh[0], Lh[0]], [hip_y, hip_y], color=color, lw=3)
    for s, h in [(Ls, Lh), (Rs, Rh)]:
        ax.plot([s[0], h[0]], [s[1], h[1]], color=color, lw=3)
    for h, sx in [(Lh, 1), (Rh, -1)]:
        k = np.array([h[0] + sx * (0.15 if rise > -0.3 else 0.5), knee_y])
        ax.plot([h[0], k[0], h[0]], [h[1], k[1], -2.0], color=color, lw=3)
    ax.add_patch(plt.Circle((0, sh_y + 0.6), 0.35, fill=False, lw=3, color=color))
    out = {}
    for s, ang, elb, sx in [(Ls, l_sh, l_elb, 1), (Rs, r_sh, r_elb, -1)]:
        a = math.radians(ang)
        d = np.array([sx * math.sin(a), -math.cos(a)])            # 從「往下」朝外轉 ang
        e = s + d * 1.0
        bend = math.radians(180 - elb)                             # 前臂往上 / 往內彎
        rot = np.array([[math.cos(-sx * bend), -math.sin(-sx * bend)],
                        [math.sin(-sx * bend), math.cos(-sx * bend)]])
        w = e + rot @ d * 0.95
        ax.plot([s[0], e[0], w[0]], [s[1], e[1], w[1]], color=C["v21"], lw=3.5, marker="o", ms=5)
        out[sx] = (s, e, w)
    if annotate:
        s, e, w = out[1]
        h = Lh
        arc_r = 0.45
        a0 = math.degrees(math.atan2(h[1] - s[1], h[0] - s[0]))
        a1 = math.degrees(math.atan2(e[1] - s[1], e[0] - s[0]))
        th = np.radians(np.linspace(min(a0, a1), max(a0, a1), 30))
        ax.plot(s[0] + arc_r * np.cos(th), s[1] + arc_r * np.sin(th), color=C["thr"], lw=2)
        ax.text(s[0] + 0.5, s[1] - 0.75, f"肩角 {l_sh:.0f}°", color=C["thr"], fontsize=11.5)
        if l_elb < 180:
            ax.text(e[0] + 0.15, e[1] + 0.25, f"肘角 {l_elb:.0f}°", color=C["bad"], fontsize=11.5)
        ax.text(h[0] + 0.1, h[1] - 0.1, "髖", fontsize=10)
        ax.text(s[0] - 0.15, s[1] + 0.2, "肩", fontsize=10)
        ax.text(e[0] - 0.05, e[1] - 0.4 if l_elb < 180 else e[1] + 0.2, "肘", fontsize=10)
    ax.set_aspect("equal")
    ax.set_xlim(-2.6, 2.6)
    ax.set_ylim(-2.3, 4.3)
    ax.axis("off")


# ------------------------------------------------------------------ #
# 2. 各目標的肩角分佈 + 分界線
def fig_angle_by_target(df):
    lab = labeled(df)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True)
    bounds = config.ARM_ANGLE_BOUNDARIES
    for ax, side, zh in [(axes[0], "left", "左手"), (axes[1], "right", "右手")]:
        data, names = [], []
        sd = "L" if side == "left" else "R"
        for g in (45, 90, 135, 180):
            v = lab[lab.label == f"{side}_{g}"][f"{sd}_shoulder_angle_mean"].dropna()
            data.append(v.values)
            names.append(f"{g}°\n(n={len(v)})")
        ax.boxplot(data, labels=names, showfliers=False, widths=0.55,
                   medianprops=dict(color=C["v21"], lw=2))
        for i, d in enumerate(data):
            x = np.random.default_rng(i).normal(i + 1, 0.06, len(d))
            ax.scatter(x, d, s=3, alpha=0.25, color=C["v2"])
        for b in bounds:
            ax.axhline(b, color=C["thr"], ls="--", lw=1.3)
        ax.axhline(config.ARM_RAISED_MIN, color=C["none"], ls=":", lw=1.3)
        ax.set_title(f"{zh}：各目標等級的視窗肩角平均")
        ax.set_xlabel("目標等級")
    axes[0].set_ylabel("肩角平均（度）")
    for b in bounds:
        axes[1].text(4.45, b, f"{b:g}°", color=C["thr"], va="center", fontsize=9)
    axes[1].text(4.45, config.ARM_RAISED_MIN, "舉起 30°", color=C["none"], va="center", fontsize=9)
    fig.suptitle("角度等級分界（橘色虛線）落在相鄰等級之間（S1–S4 保持段，500ms 視窗）", fontsize=12)
    save(fig, "angle_by_target.png")
    q = {}
    for side, sd in [("left", "L"), ("right", "R")]:
        for g in (45, 90, 135, 180):
            v = lab[lab.label == f"{side}_{g}"][f"{sd}_shoulder_angle_mean"].dropna()
            q[f"{side}_{g}"] = [round(float(x), 1) for x in v.quantile([0.05, 0.5, 0.95])]
    NUM["angle_quantiles_p5_p50_p95"] = q


# ------------------------------------------------------------------ #
# 3. 蹲下 / 跳躍特徵分佈
def fig_rise(df):
    lab = labeled(df)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    ax = axes[0]
    bins = np.linspace(-2.5, 0.6, 60)
    for k, col in [("none", C["none"]), ("squat", C["squat"])]:
        v = lab[lab.label == k].shoulder_rise_mean.dropna()
        ax.hist(v, bins=bins, alpha=0.6, color=col, label=f"{ZH[k]} (n={len(v)})", density=True)
    ax.axvline(config.SQUAT_SHOULDER_DROP, color=C["thr"], ls="--", lw=1.6)
    ax.text(config.SQUAT_SHOULDER_DROP - 0.05, ax.get_ylim()[1] * 0.9, "−0.3", color=C["thr"], ha="right")
    ax.set_title("蹲下：肩膀高度變化（視窗平均）")
    ax.set_xlabel("shoulder_rise_mean（肩寬，往上為正）")
    ax.legend(fontsize=9)
    ax = axes[1]
    bins = np.linspace(-0.2, 0.8, 50)
    for k, col in [("none", C["none"]), ("jump", C["jump"])]:
        v = lab[lab.label == k].shoulder_rise_max.dropna()
        ax.hist(v, bins=bins, alpha=0.6, color=col, label=f"{ZH[k]} (n={len(v)})", density=True)
    ax.axvline(config.JUMP_SHOULDER_RISE, color=C["thr"], ls="--", lw=1.6)
    ax.text(config.JUMP_SHOULDER_RISE + 0.02, ax.get_ylim()[1] * 0.9, "0.15", color=C["thr"])
    ax.set_title("跳躍：肩膀上升最大值")
    ax.set_xlabel("shoulder_rise_max（肩寬）")
    ax.legend(fontsize=9)
    ax = axes[2]
    arm = lab[lab.label.str.contains("_")]
    jmp = lab[lab.label == "jump"]
    bins = np.linspace(0, 185, 38)
    ax.hist(jmp[["L_shoulder_angle_max", "R_shoulder_angle_max"]].max(axis=1).dropna(), bins=bins,
            alpha=0.6, color=C["jump"], density=True, label="跳躍")
    a180 = arm[arm.label.str.endswith("180")]
    ax.hist(a180[["L_shoulder_angle_max", "R_shoulder_angle_max"]].max(axis=1).dropna(), bins=bins,
            alpha=0.6, color=C["v2"], density=True, label="舉手 180°")
    ax.axvline(config.JUMP_ARM_MAX, color=C["thr"], ls="--", lw=1.6)
    ax.text(config.JUMP_ARM_MAX - 3, ax.get_ylim()[1] * 0.9, "120°", color=C["thr"], ha="right")
    ax.set_title("跳躍排除條件：手臂最大肩角")
    ax.set_xlabel("兩手肩角最大值（度）")
    ax.legend(fontsize=9)
    fig.suptitle("蹲下 / 跳躍的特徵分佈與門檻（S1–S4，500ms 視窗）", fontsize=12)
    save(fig, "rise_by_class.png")
    jm = jmp[["L_shoulder_angle_max", "R_shoulder_angle_max"]].max(axis=1).dropna()
    NUM["jump_arm_max_p99"] = round(float(jm.quantile(0.99)), 1)
    NUM["jump_arm_max_max"] = round(float(jm.max()), 1)
    sq = lab[lab.label == "squat"].shoulder_rise_mean.dropna()
    nn = lab[lab.label == "none"].shoulder_rise_mean.dropna()
    NUM["squat_rise_mean_median"] = round(float(sq.median()), 2)
    NUM["squat_share_below_thr"] = round(float((sq < config.SQUAT_SHOULDER_DROP).mean()), 3)
    NUM["none_share_below_squat_thr"] = round(float((nn < config.SQUAT_SHOULDER_DROP).mean()), 3)


# ------------------------------------------------------------------ #
# 4. 混淆矩陣
def fig_confusion():
    cm = pd.read_csv(EVAL / "confusion_rule_500.csv", encoding="utf-8-sig", index_col=0)
    cm.index = [i.replace("true_", "") for i in cm.index]
    cm = cm.loc[LABELS, LABELS]
    pct = cm.div(cm.sum(axis=1), axis=0) * 100
    fig, ax = plt.subplots(figsize=(8.6, 7.4))
    ax.grid(False)
    im = ax.imshow(pct.values, cmap="Blues", vmin=0, vmax=100)
    for i in range(len(LABELS)):
        for j in range(len(LABELS)):
            v = pct.values[i, j]
            if v >= 0.5:
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=9,
                        color="white" if v > 55 else "#1b2631")
    ax.set_xticks(range(len(LABELS)), [ZH[k] for k in LABELS], rotation=45, ha="right")
    ax.set_yticks(range(len(LABELS)), [f"{ZH[k]} ({int(cm.loc[k].sum())})" for k in LABELS])
    ax.set_xlabel("判定結果")
    ax.set_ylabel("真實動作（視窗數）")
    ax.set_title("規則法 v2.1 混淆矩陣（每列百分比，S1–S4，500ms 視窗）")
    fig.colorbar(im, ax=ax, fraction=0.04, label="%")
    save(fig, "confusion_v21.png")
    off = []
    for t in LABELS:
        for p in LABELS:
            if t != p and cm.loc[t, p] > 0:
                off.append((t, p, int(cm.loc[t, p])))
    off.sort(key=lambda x: -x[2])
    NUM["top_confusions"] = off[:10]
    NUM["n_windows_eval"] = int(cm.values.sum())
    NUM["none_pred_share_of_errors"] = round(sum(c for t, p, c in off if p == "none") / sum(c for *_, c in off), 3)


# ------------------------------------------------------------------ #
# 5. 各類 F1：v1 / v2 / v2.1
def fig_f1():
    old = pd.read_csv(OLD / "per_class_500.csv", encoding="utf-8-sig", index_col=0)
    new = pd.read_csv(EVAL / "per_class_500.csv", encoding="utf-8-sig", index_col=0)
    d = pd.DataFrame({"v1": old["rule_v1"], "v2": old["rule"], "v2.1": new["rule"]}).loc[LABELS]
    fig, ax = plt.subplots(figsize=(11, 4.2))
    x = np.arange(len(LABELS))
    for i, (k, col) in enumerate([("v1", C["v1"]), ("v2", C["v2"]), ("v2.1", C["v21"])]):
        ax.bar(x + (i - 1) * 0.27, d[k], 0.27, color=col, label=f"規則法 {k}")
    ax.set_xticks(x, [ZH[k] for k in LABELS], rotation=30, ha="right")
    ax.set_ylim(0.4, 1.0)
    ax.set_ylabel("F1")
    ax.legend(ncol=3, loc="lower right")
    ax.set_title("各類別 F1（S1–S4 四人留一人，500ms 視窗）")
    save(fig, "f1_by_class.png")
    NUM["f1_by_class"] = d.round(3).to_dict()


# ------------------------------------------------------------------ #
# 6. 各人表現
def fig_per_subject(df):
    rows = []
    fps = {}
    for fp in sorted((ROOT / "data" / "raw").glob("*_frames.csv")):
        r = pd.read_csv(fp, encoding="utf-8-sig", usecols=["subject", "timestamp_ms", "valid"])
        dt = r.timestamp_ms.diff().median()
        fps.setdefault(r.subject.iloc[0], []).append((1000 / dt, len(r), r.valid.mean()))
    for s, g in df.groupby("subject"):
        h1, f1 = trial_stats(g, "p_v1")
        h2, f2 = trial_stats(g, "p_v21")
        lab = labeled(g)
        acc = (lab.p_v21 == lab.label).mean()
        rows.append(dict(subject=s, hit_v1=h1, hit_v21=h2, fpm_v21=f2, win_acc=acc,
                         fps=np.average([x[0] for x in fps[s]], weights=[x[1] for x in fps[s]]),
                         valid=np.average([x[2] for x in fps[s]], weights=[x[1] for x in fps[s]])))
    h1, _ = trial_stats(df, "p_v1")
    h2, f2 = trial_stats(df, "p_v21")
    t = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(8.5, 4))
    x = np.arange(len(t) + 1)
    names = [f"{r.subject}\n{r.fps:.0f} FPS" for r in t.itertuples()] + ["全部"]
    ax.bar(x - 0.2, list(t.hit_v1) + [h1], 0.4, color=C["v1"], label="規則法 v1")
    ax.bar(x + 0.2, list(t.hit_v21) + [h2], 0.4, color=C["v21"], label="規則法 v2.1")
    for i, v in enumerate(list(t.hit_v21) + [h2]):
        ax.text(i + 0.2, v + 0.01, f"{v:.2f}", ha="center", fontsize=9)
    ax.set_xticks(x, names)
    ax.set_ylim(0.5, 1.02)
    ax.set_ylabel("試次命中率")
    ax.axhline(0.85, color=C["thr"], ls=":", lw=1.2)
    ax.text(-0.45, 0.855, "0.85", color=C["thr"], va="bottom", fontsize=9)
    ax.legend(loc="lower left")
    ax.set_title("各受試者的試次命中率（錄製腳本模擬即時判定）")
    save(fig, "per_subject.png")
    NUM["per_subject"] = t.round(3).to_dict("records")
    NUM["overall_hit_v1"], NUM["overall_hit_v21"], NUM["overall_fpm_v21"] = round(h1, 3), round(h2, 3), round(f2, 2)
    # 靜止站立時的肩角穩定度（無動作腳本 stand 段，逐幀）
    st = []
    for fp in sorted((ROOT / "data" / "raw").glob("*_frames.csv")):
        r = pd.read_csv(fp, encoding="utf-8-sig")
        s = r[(r.behavior == "stand") & (r.valid == 1)]
        if len(s) > 30:
            st.append(dict(session=fp.name[:18], L_std=s.L_shoulder_angle.std(), R_std=s.R_shoulder_angle.std(),
                           rise_std=s.shoulder_rise.std(), n=len(s)))
    NUM["standing_stability"] = pd.DataFrame(st).round(3).to_dict("records")


# ------------------------------------------------------------------ #
# 7. 參數掃描
def fig_sweeps(df):
    feats = df[WINDOW_FEATURE_NAMES].to_dict("records")

    trans = (df.valid_window == 1) & (df.transition == 1)

    def run(over):
        clf = RuleClassifier(over)
        col = [clf.predict(r)[0] if v else None for r, v in zip(feats, df.valid_window)]
        d = df.assign(p=col)
        h, f = trial_stats(d, "p")
        return h, f, float((d[trans].p != "none").mean())

    sweeps = [
        ("ELBOW_STRAIGHT_MIN", [80, 90, 100, 110, 120, 130, 140, 150], "手肘打直門檻（度）", 110),
        ("SQUAT_SHOULDER_DROP", [-0.1, -0.2, -0.3, -0.4, -0.5, -0.7], "蹲下門檻（肩寬）", -0.3),
        ("ARM_STABLE_STD", [4, 8, 12, 16, 20, 30], "肩角穩定門檻 std（度）", 12),
    ]
    fig, axes = plt.subplots(3, 3, figsize=(13, 8.2), sharex="col")
    res = {}
    for j, (name, vals, xl, cur) in enumerate(sweeps):
        out = [run({name: v}) for v in vals]
        hits, fpms, trs = zip(*out)
        res[name] = dict(values=vals, hit=[round(h, 3) for h in hits], fpm=[round(f, 2) for f in fpms],
                         transition_false=[round(t, 3) for t in trs])
        for i, (y, yl, col) in enumerate([(hits, "試次命中率 ↑", C["v21"]),
                                          (trs, "過渡誤判率 ↓", C["thr"]),
                                          (fpms, "無動作誤觸（次／分）↓", C["bad"])]):
            ax = axes[i, j]
            ax.plot(vals, y, "o-", color=col)
            ax.axvline(cur, color="#555", ls="--", lw=1.2)
            if j == 0:
                ax.set_ylabel(yl)
        axes[0, j].set_title(f"{xl}\n（{name}，目前 {cur}）", fontsize=10.5)
        axes[2, j].set_xlabel(xl)
    fig.suptitle("參數掃描：命中率與兩種誤判的取捨（S1–S4；虛線為目前值。v2 定案時只用 S1–S3，此圖為事後檢視）",
                 fontsize=11.5)
    save(fig, "param_sweeps.png")
    NUM["sweeps"] = res


# ------------------------------------------------------------------ #
# 8. 閃跳過濾實例（試玩第 2 回合 right_180）
def windows_from_frames(f, spike):
    config.ARM_SPIKE_DEG = spike
    keys = FEATURE_NAMES + ["hip_rise", "shoulder_rise"]
    win, out = SlidingWindow(), []
    for r in f.itertuples(index=False):
        r = r._asdict()
        feat = ({k: (float(r[k]) if pd.notna(r[k]) else float("nan")) for k in keys}
                if r["valid"] == 1 else None)
        res = win.feed(int(r["timestamp_ms"]), feat)
        if win.last_produced and res is not None:
            out.append({"ts": int(r["timestamp_ms"]), **res})
    config.ARM_SPIKE_DEG = 60
    return pd.DataFrame(out)


def fig_spike():
    g, w, f = play("r2")
    q = g[(g.target == "right_180") & (g.result == "correct")].iloc[0]
    t0 = q.prompt_start_ms
    ff = f[(f.timestamp_ms >= t0 - 500) & (f.timestamp_ms < t0 + 4000)]
    a = windows_from_frames(f, None)
    b = windows_from_frames(f, 60)
    a = a[(a.ts >= t0) & (a.ts < t0 + 4000)]
    b = b[(b.ts >= t0) & (b.ts < t0 + 4000)]
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    ax = axes[0]
    ax.plot((ff.timestamp_ms - t0) / 1000, ff.R_shoulder_angle, "o", ms=3.5, color=C["raw"], label="逐幀肩角")
    ax.plot((a.ts - t0) / 1000, a.R_shoulder_angle_mean, "-", color=C["bad"], lw=2, label="視窗平均（不過濾，v2）")
    ax.plot((b.ts - t0) / 1000, b.R_shoulder_angle_mean, "-", color=C["v21"], lw=2, label="視窗平均（過濾閃跳，v2.1）")
    ax.axhline(145, color=C["thr"], ls="--", lw=1.2)
    ax.text(-0.45, 148, "180° 等級 ≥ 145°", color=C["thr"], fontsize=9)
    ax.set_ylabel("右手肩角（度）")
    ax.legend(loc="center right", fontsize=9)
    ax.set_title("實例：右手 180°（試玩第 2 回合）— 偵測幾幀把舉高的手放成垂下")
    ax = axes[1]
    ax.plot((a.ts - t0) / 1000, a.R_shoulder_angle_std, "-o", ms=3, color=C["bad"], label="不過濾")
    ax.plot((b.ts - t0) / 1000, b.R_shoulder_angle_std, "-o", ms=3, color=C["v21"], label="過濾後")
    ax.axhline(config.ARM_STABLE_STD, color=C["thr"], ls="--", lw=1.2)
    ax.text(-0.45, config.ARM_STABLE_STD + 3, "穩定門檻 std ≤ 12", color=C["thr"], fontsize=9)
    ax.axvline(q.reaction_time_s, color=C["ok"], lw=2)
    ax.text(q.reaction_time_s + 0.05, 60, f"判定成立 {q.reaction_time_s:.1f} 秒", color=C["ok"])
    ax.set_ylabel("視窗肩角 std（度）")
    ax.set_xlabel("出題後經過時間（秒）")
    ax.set_ylim(0, 85)
    ax.legend(loc="upper right", fontsize=9)
    save(fig, "spike_filter_example.png")


# ------------------------------------------------------------------ #
# 9. 案例（正確 / 逾時）
def case_panel(ax, ax_fig, tag, idx, title, kind, pose):
    g, w, f = play(tag)
    q = g.iloc[idx]
    t0 = q.prompt_start_ms
    ff = f[(f.timestamp_ms >= t0) & (f.timestamp_ms < t0 + 4000)]
    ww = w[(w.timestamp_ms >= t0) & (w.timestamp_ms < t0 + 4200)]
    t = (ff.timestamp_ms - t0) / 1000
    tw = (ww.timestamp_ms - t0) / 1000
    if kind == "arm":
        sd = "L" if q.target.startswith("left") else "R"
        ax.plot(t, ff[f"{sd}_shoulder_angle"], color=C["v21"], lw=1.8, label="肩角")
        ax.plot(t, ff[f"{sd}_elbow_angle"], color=C["bad"], lw=1.2, alpha=0.8, label="肘角")
        g_ = int(q.target.split("_")[1])
        lo, hi = {45: (30, 67.5), 90: (67.5, 112.5), 135: (112.5, 145), 180: (145, 185)}[g_]
        ax.axhspan(lo, hi, color=C["ok"], alpha=0.12, label="目標等級範圍")
        ax.axhline(config.ELBOW_STRAIGHT_MIN, color=C["bad"], ls=":", lw=1)
        ax.set_ylim(0, 190)
        ax.set_ylabel("角度（度）")
    else:
        ax.plot(t, ff.shoulder_rise, color=C["v21"], lw=1.8, label="肩膀高度變化")
        thr = config.SQUAT_SHOULDER_DROP if q.target == "squat" else config.JUMP_SHOULDER_RISE
        ax.axhline(thr, color=C["thr"], ls="--", lw=1.2, label="門檻")
        ax.set_ylim(-2.3, 0.6)
        ax.set_ylabel("肩寬")
    hitw = tw[ww.pred == q.target]
    for x in hitw:
        ax.axvspan(x - 0.1, x + 0.1, color=C["ok"], alpha=0.25, lw=0)
    if q.result == "correct":
        ax.axvline(q.reaction_time_s, color=C["ok"], lw=2)
    ax.set_xlim(0, 4)
    ax.set_xlabel("出題後（秒）")
    res = f"成功，{q.reaction_time_s:.1f} 秒" if q.result == "correct" else "逾時"
    ax.set_title(f"{title}\n目標 {ZH[q.target]}　{res}", fontsize=10)
    ax.legend(fontsize=7.5, loc="upper left")
    draw_stick(ax_fig, **pose)


def fig_cases():
    correct = [("r3", 1, "左手 180°", "arm", dict(l_sh=176, l_elb=170)),
               ("r3", 16, "蹲下", "rise", dict(rise=-0.9)),
               ("r3", 13, "跳躍", "rise", dict(rise=0.3))]
    bad = [("r2", 12, "停留太短", "arm", dict(r_sh=179, r_elb=175)),
           ("r2", 5, "舉不夠高 / 往前舉", "arm", dict(r_sh=55, r_elb=175)),
           ("r3", 12, "手放在頭後", "arm", dict(l_sh=80, l_elb=25)),
           ("r3", 8, "手沒有舉起", "arm", dict(r_sh=16, r_elb=170)),
           ("r3", 19, "沒有跳", "rise", dict(rise=0.0))]
    for name, cases in [("cases_correct.png", correct), ("cases_timeout.png", bad)]:
        n = len(cases)
        fig = plt.figure(figsize=(3.6 * n, 5.4))
        gs = fig.add_gridspec(2, n, height_ratios=[2.2, 1.3])
        for i, (tag, idx, title, kind, pose) in enumerate(cases):
            case_panel(fig.add_subplot(gs[0, i]), fig.add_subplot(gs[1, i]), tag, idx, title, kind, pose)
        sup = ("正確案例：特徵進入目標範圍並穩定 → 綠色區塊為判成目標的視窗，綠線為判定成立"
               if "correct" in name else
               "逾時案例：上排為逐幀特徵，下排為依特徵畫的示意姿勢（不是影像）")
        fig.suptitle(sup, fontsize=11.5)
        fig.tight_layout()
        save(fig, name)


# ------------------------------------------------------------------ #
# 10. 試玩成績與反應時間
def fig_play():
    fig, ax = plt.subplots(figsize=(9, 3.8))
    rows = {}
    for i, tag in enumerate(PLAYS):
        g, _, _ = play(tag)
        rt = g[g.result == "correct"].reaction_time_s
        y = np.random.default_rng(i).normal(i, 0.07, len(rt))
        ax.scatter(rt, y, color=C["ok"], s=30, alpha=0.8, zorder=3)
        nt = int((g.result != "correct").sum())
        ax.text(4.15, i, f"{len(rt)}/20　逾時 {nt}", va="center", fontsize=10)
        rows[tag] = dict(score=len(rt), rt_median=round(float(rt.median()), 2), rt_max=round(float(rt.max()), 2))
    ax.axvline(3, color=C["bad"], ls="--", lw=1.4)
    ax.axvline(4, color=C["ok"], ls="--", lw=1.4)
    ax.text(3.02, 2.45, "原限時 3 秒", color=C["bad"], fontsize=9)
    ax.text(4.02, 2.45, "現限時 4 秒", color=C["ok"], fontsize=9)
    ax.set_yticks(range(len(PLAYS)), [PLAY_DESC[t] for t in PLAYS])
    ax.set_xlim(0, 4.9)
    ax.set_ylim(-0.5, 2.7)
    ax.set_xlabel("反應時間：出題 → 判定成立（秒），每點為一題答對")
    ax.set_title("S1 實際試玩三回合")
    save(fig, "play_reaction_time.png")
    NUM["plays"] = rows
    # 系統延遲（到位 → 判定）
    g, _, f = play("r3")
    lat = []
    for _, q in g[g.result == "correct"].iterrows():
        t0 = q.prompt_start_ms
        conf = t0 + q.reaction_time_s * 1000
        ff = f[(f.timestamp_ms >= t0) & (f.timestamp_ms <= conf)]
        if q.target.startswith(("left", "right")):
            sd = "L" if q.target[0] == "l" else "R"
            lo = {45: 30, 90: 67.5, 135: 112.5, 180: 145}[int(q.target.split("_")[1])]
            idx = ff[ff[f"{sd}_shoulder_angle"].rolling(3, min_periods=1).median() >= lo].index
        elif q.target == "squat":
            idx = ff[ff.shoulder_rise < config.SQUAT_SHOULDER_DROP].index
        else:
            idx = ff[ff.shoulder_rise > config.JUMP_SHOULDER_RISE].index
        if len(idx):
            lat.append((conf - f.timestamp_ms[idx[0]]) / 1000)
    NUM["system_latency_r3"] = dict(median=round(float(np.median(lat)), 2), max=round(float(np.max(lat)), 2), n=len(lat))
    NUM["play_fps"] = {t: round(1000 / play(t)[2].timestamp_ms.diff().median(), 1)
                       for t in PLAYS if play(t)[2] is not None}


# ------------------------------------------------------------------ #
# 11. 介面示意（空白畫布 + 示意骨架）
def synth_landmarks(l_arm=15, r_arm=15, W=1280, H=720, scale=0.85):
    from tests.test_features import make_pose
    lm = make_pose(l_arm=l_arm, r_arm=r_arm)
    c = np.array([650, 400])
    lm[:, :2] = (lm[:, :2] - c) * scale + np.array([W / 2, H / 2 + 40])
    return lm


def canvas(W=1280, H=720):
    img = np.full((H, W, 3), 58, np.uint8)
    cv2.putText(img, "(camera image not shown)", (W - 330, H - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (110, 110, 110), 1, cv2.LINE_AA)
    return img


def mirrored_skeleton(img, lm):
    m = lm.copy()
    m[:, 0] = img.shape[1] - m[:, 0]
    ui.draw_skeleton(img, m, 0.5)


def fig_ui():
    from framing import check_framing, draw_framing_guide
    from game import GameState
    from features import compute_frame_features
    shots = []
    # 1 取景檢查
    img = canvas()
    lm = synth_landmarks()
    mirrored_skeleton(img, lm)
    res = check_framing(lm, img.shape[1], img.shape[0])
    draw_framing_guide(img, res, True)
    ui.put_text_pil(img, "取景檢查：請自然站立", (640, 50), ui.CYAN, 40, center=True)
    msg = res.problems[0] if res.problems else "取景 OK，請保持不動…"
    ui.put_text_pil(img, msg, (640, 720 - ui.BOTTOM_MSG_OFFSET), ui.GREEN if res.ok else ui.RED, 32, center=True)
    shots.append(("① 取景檢查", img))
    # 2 校正
    img = canvas()
    mirrored_skeleton(img, lm)
    ui.put_text_pil(img, "請自然站立，校正中… 1.8s", (640, 720 - ui.BOTTOM_MSG_OFFSET), ui.YELLOW, 36, center=True)
    ui.put_text(img, "FPS 15.0", (10, 25))
    shots.append(("② 站立校正 3 秒", img))
    # 3–7 遊戲字卡（game_hud.py）；結果取第 3 回合實際成績
    import game_hud
    g, _, _ = play("r3")
    results = [dict(prompt_idx=r.prompt_idx, target=r.target, result=r.result, predicted=r.predicted,
                    reaction_time_ms=(r.reaction_time_s * 1000 if r.result == "correct" else None),
                    prompt_start_ms=r.prompt_start_ms) for r in g.itertuples()]
    ok_i = next(i for i, r in enumerate(results) if r["result"] == "correct")
    miss_i = next(i for i, r in enumerate(results) if r["result"] != "correct")

    def game_shot(snap, l_arm=15, r_arm=15):
        img = canvas()
        lm = synth_landmarks(l_arm=l_arm, r_arm=r_arm)
        mirrored_skeleton(img, lm)
        feats, _, _ = compute_frame_features(lm)
        ui.draw_angle_labels(img, lm, feats, True, names=ui.SHOULDER_ANGLES)
        game_hud.draw_game_hud(img, snap, "OK", 15.0, lm, True, feats)
        return img

    def snap(state, target=None, done=0, time_left_ms=0):
        res = results[:done]
        return dict(state=state, target=target, prompt_idx=done, n_prompts=len(results),
                    time_left_ms=time_left_ms, score=sum(r["result"] == "correct" for r in res),
                    results=res, done=False)

    shots.append(("③ 開局倒數", game_shot(snap(GameState.COUNTDOWN, time_left_ms=2400))))
    shots.append(("④ 出題：圖示、目標角度、目前角度、剩餘秒數",
                  game_shot(snap(GameState.PROMPT, "left_135", 4, 2600), l_arm=60)))
    side, _, deg = results[ok_i]["target"].partition("_")
    arms = {f"{side[0]}_arm": int(deg)} if deg else {}
    shots.append(("⑤ 答對：GOOD! 與反應時間", game_shot(snap(GameState.FEEDBACK, done=ok_i + 1), **arms)))
    shots.append(("⑥ 逾時：MISS! 與判成的動作", game_shot(snap(GameState.FEEDBACK, done=miss_i + 1))))
    shots.append(("⑦ 放鬆站好後出下一題", game_shot(snap(GameState.WAIT_NEUTRAL, done=5))))
    img = canvas()
    game_hud.draw_round_result(img, results, player="S1", round_id=1, stamp=PLAYS["r3"])
    shots.append(("⑧ 關卡結算（第 3 回合實際成績）", img))
    fig, axes = plt.subplots(2, 4, figsize=(20, 7.6))
    for ax, (title, im) in zip(axes.ravel(), shots):
        ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        ax.set_title(title, fontsize=11.5)
        ax.axis("off")
    fig.suptitle("遊戲畫面流程（介面元素為程式實際繪製；骨架為示意，不含鏡頭影像）", fontsize=13)
    fig.subplots_adjust(hspace=0.22, wspace=0.04)
    save(fig, "ui_flow.png")


# ------------------------------------------------------------------ #
def main():
    print("建立資料集…")
    df = load_dataset()
    print("產生圖表：")
    fig_angle_def()
    fig_angle_by_target(df)
    fig_rise(df)
    fig_confusion()
    fig_f1()
    fig_per_subject(df)
    fig_sweeps(df)
    fig_spike()
    fig_cases()
    fig_play()
    fig_ui()
    summ = pd.read_csv(EVAL / "summary.csv", encoding="utf-8-sig")
    NUM["summary"] = summ.round(4).to_dict("records")
    NUM["dataset_counts"] = pd.read_csv(EVAL / "dataset_counts_500.csv", encoding="utf-8-sig").to_dict("records")
    (EVAL / "report_numbers.json").write_text(json.dumps(NUM, ensure_ascii=False, indent=1, default=float))
    print("數字：", EVAL / "report_numbers.json")


if __name__ == "__main__":
    main()
