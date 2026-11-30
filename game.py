"""遊戲狀態機（M4）。

狀態流程：
    COUNTDOWN(3s) → PROMPT(3s) → FEEDBACK(1s) → WAIT_NEUTRAL(≤2s) → PROMPT … → RESULT

PROMPT 規則：
  - 只有判定為目標類別才算成功（舉到 135° 途中確認到 45°/90° 不算錯）
  - 逾時則該題失敗；predicted 記錄出現最多次的非目標類別（無則記 "none"）

WAIT_NEUTRAL：
  - 等 judge 判到 "none"（最多 GAME_WAIT_NEUTRAL_MS）再出下一題
  - 換題時呼叫 judge.reset()

用法（單元測試）：
    judge = FakeJudge()
    game = Game(judge, seed=42)
    game.start(ts_ms=0)
    snapshot = game.update(ts_ms, confirmed_label_or_None)
"""
import random
from enum import Enum

import config

# 10 個非 none 類別（遊戲題目）
GAME_LABELS: list[str] = [
    "left_45", "left_90", "left_135", "left_180",
    "right_45", "right_90", "right_135", "right_180",
    "squat", "jump",
]


def generate_prompts(seed=None) -> list[str]:
    """20 題提示：10 類各出 2 次，打亂且不連續重複同一類。"""
    rng = random.Random(seed)
    bag = list(GAME_LABELS) * 2   # 20 個
    result: list[str] = []
    while bag:
        last = result[-1] if result else None
        candidates = [i for i, x in enumerate(bag) if x != last]
        if not candidates:          # 理論上不會發生（10 類 × 2）
            candidates = list(range(len(bag)))
        idx = rng.choice(candidates)
        result.append(bag.pop(idx))
    return result


class GameState(Enum):
    COUNTDOWN    = "countdown"
    PROMPT       = "prompt"
    FEEDBACK     = "feedback"
    WAIT_NEUTRAL = "wait_neutral"
    RESULT       = "result"


class Game:
    """
    遊戲狀態機。

    judge 物件只需要有 reset() 方法（生產環境傳入 Judge 實例，
    單元測試可傳入任何具有 reset() 方法的物件）。
    """

    def __init__(self, judge, seed=None):
        self._judge = judge
        self._prompts: list[str] = generate_prompts(seed)
        self._prompt_idx: int = 0
        self._state: GameState = GameState.COUNTDOWN
        self._state_start_ms: int = 0
        self._score: int = 0
        self._results: list[dict] = []
        self._last_result: str | None = None      # "correct" | "timeout" | None
        self._non_target_counts: dict[str, int] = {}  # PROMPT 期間的非目標確認

    # ------------------------------------------------------------------ #
    @property
    def state(self) -> GameState:
        return self._state

    @property
    def prompts(self) -> list[str]:
        return list(self._prompts)

    @property
    def current_target(self) -> str | None:
        """PROMPT 狀態下的當前目標；其他狀態回傳 None。"""
        if self._state == GameState.PROMPT:
            return self._prompts[self._prompt_idx]
        return None

    # ------------------------------------------------------------------ #
    def start(self, ts_ms: int) -> None:
        """校正完成後呼叫一次，啟動倒數。"""
        self._state_start_ms = ts_ms

    # ------------------------------------------------------------------ #
    def update(self, ts_ms: int, confirmed_label: str | None) -> dict:
        """
        驅動狀態機。

        Parameters
        ----------
        ts_ms           : 當前時間戳（毫秒）
        confirmed_label : judge 本幀回傳的確認標籤，None 表示本幀無確認

        Returns
        -------
        snapshot dict（見 _snapshot）
        """
        elapsed = ts_ms - self._state_start_ms

        # ---- COUNTDOWN ----
        if self._state == GameState.COUNTDOWN:
            if elapsed >= config.GAME_COUNTDOWN_MS:
                self._enter_prompt(ts_ms)

        # ---- PROMPT ----
        elif self._state == GameState.PROMPT:
            target = self._prompts[self._prompt_idx]

            if confirmed_label is not None:
                if confirmed_label == target:
                    # 判定成功
                    reaction_ms = ts_ms - self._state_start_ms
                    self._results.append({
                        "prompt_idx":       self._prompt_idx,
                        "target":           target,
                        "result":           "correct",
                        "predicted":        target,
                        "reaction_time_ms": reaction_ms,
                        "prompt_start_ms":  self._state_start_ms,
                    })
                    self._score += 1
                    self._last_result = "correct"
                    self._enter_feedback(ts_ms)
                elif confirmed_label != "none":
                    # 途中確認到非目標標籤，記錄（不算錯）
                    self._non_target_counts[confirmed_label] = (
                        self._non_target_counts.get(confirmed_label, 0) + 1
                    )

            elif elapsed >= config.GAME_PROMPT_MS:
                # 逾時
                if self._non_target_counts:
                    predicted = max(self._non_target_counts,
                                    key=self._non_target_counts.get)
                else:
                    predicted = "none"
                self._results.append({
                    "prompt_idx":       self._prompt_idx,
                    "target":           target,
                    "result":           "timeout",
                    "predicted":        predicted,
                    "reaction_time_ms": None,
                    "prompt_start_ms":  self._state_start_ms,
                })
                self._last_result = "timeout"
                self._enter_feedback(ts_ms)

        # ---- FEEDBACK ----
        elif self._state == GameState.FEEDBACK:
            if elapsed >= config.GAME_FEEDBACK_MS:
                self._enter_wait_neutral(ts_ms)

        # ---- WAIT_NEUTRAL ----
        elif self._state == GameState.WAIT_NEUTRAL:
            if confirmed_label == "none" or elapsed >= config.GAME_WAIT_NEUTRAL_MS:
                self._advance_prompt(ts_ms)

        return self._snapshot(ts_ms)

    # ------------------------------------------------------------------ #
    def _enter_prompt(self, ts_ms: int) -> None:
        self._state = GameState.PROMPT
        self._state_start_ms = ts_ms
        self._non_target_counts = {}
        self._last_result = None

    def _enter_feedback(self, ts_ms: int) -> None:
        self._state = GameState.FEEDBACK
        self._state_start_ms = ts_ms

    def _enter_wait_neutral(self, ts_ms: int) -> None:
        self._state = GameState.WAIT_NEUTRAL
        self._state_start_ms = ts_ms

    def _advance_prompt(self, ts_ms: int) -> None:
        """從 WAIT_NEUTRAL 推進到下一題或 RESULT。換題時呼叫 judge.reset()。"""
        self._prompt_idx += 1
        self._judge.reset()       # 換題：清除 judge 狀態，讓下一題從零開始
        if self._prompt_idx >= len(self._prompts):
            self._state = GameState.RESULT
            self._state_start_ms = ts_ms
        else:
            self._enter_prompt(ts_ms)

    # ------------------------------------------------------------------ #
    def _snapshot(self, ts_ms: int) -> dict:
        """回傳當前狀態的快照 dict，供 main.py 和 test_game.py 使用。"""
        elapsed = ts_ms - self._state_start_ms
        time_limits = {
            GameState.COUNTDOWN:    config.GAME_COUNTDOWN_MS,
            GameState.PROMPT:       config.GAME_PROMPT_MS,
            GameState.FEEDBACK:     config.GAME_FEEDBACK_MS,
            GameState.WAIT_NEUTRAL: config.GAME_WAIT_NEUTRAL_MS,
            GameState.RESULT:       0,
        }
        time_left_ms = max(0, time_limits[self._state] - elapsed)

        idx = min(self._prompt_idx, len(self._prompts) - 1)
        target = self._prompts[idx] if self._prompts else None

        return {
            "state":        self._state,
            "target":       target,
            "prompt_idx":   self._prompt_idx,       # 0-based；等於 len(prompts) 時在 RESULT
            "n_prompts":    len(self._prompts),
            "time_left_ms": time_left_ms,
            "score":        self._score,
            "last_result":  self._last_result,      # "correct" | "timeout" | None
            "results":      list(self._results),    # 每題結果
            "done":         self._state == GameState.RESULT,
        }
