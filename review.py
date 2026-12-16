"""成績回顧資料：讀 outputs/ 的遊戲紀錄，整理成一局一筆（選單的排行、結算、重播用）。

來源（game 模式加 --log 時由 logger.py 寫出；選單預設開啟記錄）：
    game_results_{stamp}.csv    每題結果；同一個檔可能有多局（round_id，按 r 再玩一次）
    frame_features_{stamp}.csv  逐幀紀錄；video_frame 欄是該幀在影片中的幀編號
    game_video_{stamp}.mp4      原始影片（--save-video）；同一次執行的所有局都在這支影片裡

這裡只有純資料處理，不碰畫面，方便單元測試。
"""
import bisect
import csv
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import config

GAME_RESULTS_PREFIX = "game_results_"

# 評等門檻（以 20 題換算）：S ≥ 19、A ≥ 16、B ≥ 12，其餘 C
GRADE_THRESHOLDS = (("S", 19), ("A", 16), ("B", 12))


def grade(score: int, total: int) -> str:
    if total <= 0:
        return "C"
    scaled = score / total * 20
    for letter, need in GRADE_THRESHOLDS:
        if scaled >= need - 1e-9:
            return letter
    return "C"


@dataclass
class Prompt:
    prompt_idx: int
    target: str
    result: str                 # correct / timeout
    predicted: str
    reaction_time_s: float | None
    prompt_start_ms: int

    @property
    def correct(self) -> bool:
        return self.result == "correct"


@dataclass
class Session:
    """一局（20 題）的紀錄。"""
    stamp: str                  # 檔名時間戳 YYYYmmdd_HHMMSS（同一次執行的多局共用）
    round_id: int
    player: str
    prompts: list[Prompt] = field(default_factory=list)
    results_path: Path | None = None
    frames_path: Path | None = None
    video_path: Path | None = None

    @property
    def key(self) -> str:
        return f"{self.stamp}#{self.round_id}"

    @property
    def started_at(self) -> datetime:
        try:
            return datetime.strptime(self.stamp, "%Y%m%d_%H%M%S")
        except ValueError:
            return datetime.min

    @property
    def total(self) -> int:
        return len(self.prompts)

    @property
    def score(self) -> int:
        return sum(p.correct for p in self.prompts)

    @property
    def misses(self) -> int:
        return self.total - self.score

    @property
    def accuracy(self) -> float:
        return self.score / self.total if self.total else 0.0

    @property
    def avg_reaction_s(self) -> float | None:
        rts = [p.reaction_time_s for p in self.prompts if p.correct and p.reaction_time_s is not None]
        return sum(rts) / len(rts) if rts else None

    @property
    def grade(self) -> str:
        return grade(self.score, self.total)

    @property
    def has_video(self) -> bool:
        return (self.video_path is not None and self.video_path.is_file()
                and self.frames_path is not None and self.frames_path.is_file())

    def per_label(self) -> dict[str, list[bool]]:
        """各動作每一題的對錯（依題目出現順序）。"""
        out: dict[str, list[bool]] = {}
        for p in self.prompts:
            out.setdefault(p.target, []).append(p.correct)
        return out

    def errors(self) -> Counter:
        """逾時題目的系統判定（none＝沒判到動作）。"""
        return Counter(p.predicted or "none" for p in self.prompts if not p.correct)


# ------------------------------------------------------------------ #
# 讀取

def _to_float(v: str) -> float | None:
    try:
        return float(v) if v not in ("", None) else None
    except ValueError:
        return None


def _to_int(v: str, default: int = 0) -> int:
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return default


def load_results_file(path: Path) -> list[Session]:
    """讀一個 game_results CSV，依 round_id 拆成多局（沒有題目的局不回傳）。"""
    path = Path(path)
    stamp = path.stem[len(GAME_RESULTS_PREFIX):] if path.stem.startswith(GAME_RESULTS_PREFIX) else path.stem
    out_dir = path.parent
    frames = out_dir / f"frame_features_{stamp}.csv"
    video = out_dir / f"game_video_{stamp}.mp4"
    sessions: dict[int, Session] = {}
    try:
        with path.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                rid = _to_int(row.get("round_id"), 1)
                s = sessions.get(rid)
                if s is None:
                    s = sessions[rid] = Session(
                        stamp=stamp, round_id=rid, player=(row.get("player") or "").strip(),
                        results_path=path,
                        frames_path=frames if frames.is_file() else None,
                        video_path=video if video.is_file() else None)
                s.prompts.append(Prompt(
                    prompt_idx=_to_int(row.get("prompt_idx")),
                    target=row.get("target", ""),
                    result=row.get("result", ""),
                    predicted=row.get("predicted", ""),
                    reaction_time_s=_to_float(row.get("reaction_time_s", "")),
                    prompt_start_ms=_to_int(row.get("prompt_start_ms")),
                ))
    except (OSError, csv.Error):
        return []
    return [sessions[k] for k in sorted(sessions) if sessions[k].prompts]


def list_sessions(output_dir: Path | None = None, sort: str = "score") -> list[Session]:
    """outputs/ 底下全部的局。sort="score"：分數高→低（同分較新的在前）；"date"：新→舊。"""
    output_dir = Path(output_dir or config.OUTPUT_DIR)
    sessions: list[Session] = []
    for p in sorted(output_dir.glob(f"{GAME_RESULTS_PREFIX}*.csv")):
        sessions.extend(load_results_file(p))
    return sort_sessions(sessions, sort)


def sort_sessions(sessions: list[Session], sort: str = "score") -> list[Session]:
    by_date = sorted(sessions, key=lambda s: (s.stamp, s.round_id), reverse=True)
    if sort == "date":
        return by_date
    return sorted(by_date, key=lambda s: s.accuracy * 20, reverse=True)   # stable：同分保持新→舊


def high_score(sessions: list[Session]) -> int:
    return max((s.score for s in sessions), default=0)


# ------------------------------------------------------------------ #
# 重播：題目 ↔ 影片幀

def load_frame_map(frames_path: Path) -> tuple[list[int], list[int]]:
    """逐幀 CSV 中有影片幀編號的列，回傳 (timestamp_ms 遞增, video_frame)。"""
    ts_list: list[int] = []
    vf_list: list[int] = []
    with Path(frames_path).open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            vf = row.get("video_frame", "")
            if vf in ("", None):
                continue
            ts_list.append(_to_int(row.get("timestamp_ms")))
            vf_list.append(_to_int(vf))
    order = sorted(range(len(ts_list)), key=ts_list.__getitem__)
    return [ts_list[i] for i in order], [vf_list[i] for i in order]


def ts_to_frame(ts_ms: int, ts_list: list[int], vf_list: list[int]) -> int | None:
    """最接近 ts_ms 的那一幀的影片幀編號；沒有對照資料時回傳 None。"""
    if not ts_list:
        return None
    i = bisect.bisect_left(ts_list, ts_ms)
    if i == 0:
        return vf_list[0]
    if i >= len(ts_list):
        return vf_list[-1]
    return vf_list[i] if ts_list[i] - ts_ms < ts_ms - ts_list[i - 1] else vf_list[i - 1]


def prompt_video_frames(session: Session) -> list[tuple[int, int]]:
    """每題在影片中的 (起始幀, 結束幀)。結束 = 作答時間 + 回饋顯示結束，最多到下一題開始。
    沒有影片或對照資料時回傳空清單。"""
    if not session.has_video:
        return []
    ts_list, vf_list = load_frame_map(session.frames_path)
    if not ts_list:
        return []
    spans = []
    prompts = sorted(session.prompts, key=lambda p: p.prompt_start_ms)
    for i, p in enumerate(prompts):
        start = ts_to_frame(p.prompt_start_ms, ts_list, vf_list)
        answer_ms = (p.reaction_time_s * 1000 if p.correct and p.reaction_time_s is not None
                     else config.GAME_PROMPT_MS)
        end_ms = p.prompt_start_ms + answer_ms + config.GAME_FEEDBACK_MS
        if i + 1 < len(prompts):
            end_ms = min(end_ms, prompts[i + 1].prompt_start_ms)
        end = ts_to_frame(int(end_ms), ts_list, vf_list)
        spans.append((start, max(start, end)))
    return spans
