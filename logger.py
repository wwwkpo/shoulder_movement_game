"""遊戲結果與視窗特徵記錄器（M5）。

產生兩個 CSV 到 outputs/ 目錄：
- game_results_YYYYmmdd_HHMMSS.csv    : 每題結果
- window_features_YYYYmmdd_HHMMSS.csv : 逐視窗特徵（ML 訓練資料格式）
- frame_features_YYYYmmdd_HHMMSS.csv  : 逐幀特徵（校正後每幀一列；查肩角閃跳等偵測問題用）
"""
import csv
from datetime import datetime
from pathlib import Path

import config
from features import FEATURE_NAMES
from window import WINDOW_FEATURE_NAMES

# 遊戲結果 CSV 欄位
_GAME_COLS = [
    "player", "round_id", "prompt_idx", "target",
    "result", "predicted", "reaction_time_s", "prompt_start_ms",
]

# 視窗特徵 CSV 欄位（ML 訓練資料格式，target 欄非遊戲時留空）
_WIN_COLS = [
    "timestamp_ms", "target", "pred", "prob", "confirmed",
    *WINDOW_FEATURE_NAMES,
]

# 逐幀 CSV 欄位：video_frame 對應 --save-video 影片的幀編號；out_of_frame 為出畫面的關鍵點
FRAME_COLS = [
    "timestamp_ms", "target", "valid", *FEATURE_NAMES, "hip_rise", "shoulder_rise",
    "hip_y_px", "shoulder_width_px", "shoulder_y_px", "out_of_frame", "video_frame",
]


class GameLogger:
    """遊戲 CSV 記錄器。建立時開啟新檔，close() 關閉並回傳路徑。

    Parameters
    ----------
    player : str
        玩家代號（對應 --player 參數），空字串表示未指定
    """

    def __init__(self, player: str = ""):
        self._player = player
        self._round_id = 1  # 第一局從 1 開始

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

        self._game_path = config.OUTPUT_DIR / f"game_results_{stamp}.csv"
        self._game_stream = self._game_path.open("w", encoding="utf-8-sig", newline="")
        self._game_writer = csv.DictWriter(self._game_stream, fieldnames=_GAME_COLS)
        self._game_writer.writeheader()

        self._win_path = config.OUTPUT_DIR / f"window_features_{stamp}.csv"
        self._win_stream = self._win_path.open("w", encoding="utf-8-sig", newline="")
        self._win_writer = csv.DictWriter(self._win_stream, fieldnames=_WIN_COLS)
        self._win_writer.writeheader()

        self.stamp = stamp
        self._frame_path = config.OUTPUT_DIR / f"frame_features_{stamp}.csv"
        self._frame_stream = self._frame_path.open("w", encoding="utf-8-sig", newline="")
        self._frame_writer = csv.DictWriter(self._frame_stream, fieldnames=FRAME_COLS,
                                            extrasaction="ignore", restval="")
        self._frame_writer.writeheader()

    # ------------------------------------------------------------------ #
    @property
    def round_id(self) -> int:
        return self._round_id

    def new_round(self) -> None:
        """每次按 r 再玩一次時呼叫，回合編號遞增。"""
        self._round_id += 1

    # ------------------------------------------------------------------ #
    def log_result(
        self,
        prompt_idx: int,
        target: str,
        result: str,
        predicted: str,
        reaction_time_ms: int | None,
        prompt_start_ms: int,
    ) -> None:
        """記錄一題的結果到 game_results CSV。"""
        self._game_writer.writerow({
            "player":          self._player,
            "round_id":        self._round_id,
            "prompt_idx":      prompt_idx,
            "target":          target,
            "result":          result,
            "predicted":       predicted,
            "reaction_time_s": (round(reaction_time_ms / 1000, 3)
                                if reaction_time_ms is not None else ""),
            "prompt_start_ms": prompt_start_ms,
        })

    def log_window(
        self,
        ts_ms: int,
        target: str,
        pred: str,
        prob: float,
        confirmed: bool,
        win_result: dict,
    ) -> None:
        """記錄一個視窗的特徵到 window_features CSV（ML 訓練資料格式）。

        Parameters
        ----------
        target : str
            遊戲 PROMPT 狀態下的目標類別；非 PROMPT 時傳空字串 ""
        """
        row: dict = {
            "timestamp_ms": ts_ms,
            "target":       target,
            "pred":         pred,
            "prob":         prob,
            "confirmed":    1 if confirmed else 0,
        }
        row.update(win_result)
        self._win_writer.writerow(row)

    # ------------------------------------------------------------------ #
    def log_frame(self, row: dict) -> None:
        """記錄一幀（欄位見 FRAME_COLS，缺的欄位留空）。"""
        self._frame_writer.writerow(row)

    @property
    def frame_path(self) -> Path:
        return self._frame_path

    def close(self) -> tuple[Path, Path]:
        """關閉所有檔案，回傳 (game_results_path, window_features_path)；逐幀檔見 frame_path。"""
        self._game_stream.close()
        self._win_stream.close()
        self._frame_stream.close()
        return self._game_path, self._win_path
