"""滑動視窗：把逐幀特徵彙整成統計特徵供分類器使用。

視窗定義
--------
- 長度：WINDOW_MS 毫秒（預設 1000ms）
- 步距：WINDOW_STRIDE_MS 毫秒（預設 200ms），每隔此時間輸出一個視窗
- 第一個視窗必須等到緩衝涵蓋完整 WINDOW_MS 才輸出

有效幀判斷
----------
- 無效幀（features=None）也要放入緩衝，佔一個位置
- 有效幀比例 = 有效幀數 / 視窗內總幀數
- 比例 < MIN_VALID_RATIO → 該視窗無效，回傳 None，不送分類器

統計量（每個特徵各算五個）
--------------------------
- mean：有效幀的算術平均
- std：有效幀的標準差（ddof=0，即 np.std 預設值）
- max：有效幀最大值
- min：有效幀最小值
- delta：視窗內「最後一個有效幀」- 「第一個有效幀」

缺值（NaN）
----------
手腕、膝蓋、腳踝是選用關鍵點，看不到時相關特徵為 NaN（見 features.py）。
統計量只用該特徵有值的幀計算；視窗內該特徵完全沒有值 → 五個統計量都是 NaN。
（舊版填 0.0，會讓「肘角 = 0」被誤認成手彎到底。）

肩角閃跳過濾（v2.1，ARM_SPIKE_DEG）
----------------------------------
手舉過頭時 MediaPipe 偶爾把手臂放成垂下的位置，單幀肩角從 ~170° 掉到 ~10° 再跳回
（S1 試玩：視窗肩角平均 110–155°、最小值 7–17°、std 50–79 → 永遠不算「維持住」）。
計算統計前，左右各自：視窗內有肩角的幀 >= ARM_SPIKE_MIN_FRAMES 時，與視窗中位數差
> ARM_SPIKE_DEG 的幀當作偵測錯誤，該幀該側手臂特徵（肩角、肘角、手腕 dx/dy）不列入統計。
閃跳幀超過 ARM_SPIKE_MAX_SHARE（1/3）時不過濾：兩群差不多多就分不出哪邊是錯的。
只影響「少數幀和多數幀差很多」的視窗；ARM_SPIKE_DEG = None 時不過濾。

特徵欄位共 14 × 5 = 70 維，欄位名格式 {feature}_{stat}，
例如 L_shoulder_angle_mean。欄位順序固定於 WINDOW_FEATURE_NAMES。

ML 訓練資料與規則法使用同一份 window_features，不得改動此格式。
"""
from collections import deque

import math

import numpy as np

import config
from features import FEATURE_NAMES

# 14 個逐幀特徵（12 個基本 + hip_rise、shoulder_rise，由 CalibrationResult.add_hip_rise 加入）
_FRAME_FEATURES = FEATURE_NAMES + ["hip_rise", "shoulder_rise"]
_STATS = ["mean", "std", "max", "min", "delta"]

# 視窗特徵欄位順序（固定，ML 訓練資料與規則法共用）
WINDOW_FEATURE_NAMES = [
    f"{feat}_{stat}"
    for feat in _FRAME_FEATURES
    for stat in _STATS
]


def _arm_feats(side: str) -> list[str]:
    return [f"{side}_shoulder_angle", f"{side}_elbow_angle", f"{side}_wrist_dx", f"{side}_wrist_dy"]


def spike_frames(angles: list[float], spike_deg: float | None, min_frames: int,
                 max_share: float = 1.0) -> set[int]:
    """肩角閃跳幀的索引：與視窗中位數差 > spike_deg（NaN 幀不算、不參與中位數）。

    閃跳幀占有效幀比例 > max_share 時回傳空集合（不是「少數幀出錯」，不過濾）。
    """
    if spike_deg is None:
        return set()
    idx = [i for i, a in enumerate(angles) if a is not None and not math.isnan(a)]
    if len(idx) < min_frames:
        return set()
    med = float(np.median([angles[i] for i in idx]))
    bad = {i for i in idx if abs(angles[i] - med) > spike_deg}
    return bad if len(bad) <= max_share * len(idx) else set()


def _compute_stats(values: list[float]) -> dict[str, float]:
    """對一組有效幀數值算五個統計量。values 長度保證 >= 1。"""
    arr = np.array(values, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),       # ddof=0
        "max": float(np.max(arr)),
        "min": float(np.min(arr)),
        "delta": float(arr[-1] - arr[0]),  # 最後有效幀 − 最先有效幀
    }


class SlidingWindow:
    """
    逐幀 feed 資料，定期（每 WINDOW_STRIDE_MS）輸出一個視窗特徵 dict。

    用法：
        win = SlidingWindow()
        for frame, ts in ...:
            result = win.feed(ts, features_with_hip_rise)
            # result 為 dict（有效視窗）或 None（無效視窗或尚未到輸出時間）
    """

    def __init__(self, window_ms: int | None = None, stride_ms: int | None = None):
        # 視窗長度 / 步距：預設讀 config；離線建資料集時可指定（比較 500 / 1000ms）
        self.window_ms = window_ms if window_ms is not None else config.WINDOW_MS
        self.stride_ms = stride_ms if stride_ms is not None else config.WINDOW_STRIDE_MS
        # 緩衝：每項為 (timestamp_ms, features_dict_or_None)
        self._buffer: deque[tuple[int, dict | None]] = deque()
        self._next_output_ts: int | None = None   # 下一次該輸出視窗的時間戳
        self._start_ts: int | None = None          # 第一幀的時間戳（_trim 後 earliest_ts 會變動，需另行記錄）
        self._last_produced: bool = False          # 上次 feed() 是否產生了視窗（有效或無效均算）

    @property
    def last_produced(self) -> bool:
        """上次 feed() 呼叫是否恰好產生了一個視窗（有效或無效均算）。
        主要供 judge 只在視窗邊界更新，而非每幀都更新。"""
        return self._last_produced

    # ------------------------------------------------------------------ #
    def feed(self, timestamp_ms: int, features: dict | None) -> dict | None:
        """
        餵入一幀，回傳視窗特徵 dict 或 None。
        features 為 None 表示該幀無效（遮擋 / 關鍵點不足），仍需放入緩衝。
        """
        self._last_produced = False   # 每次 feed 先重設

        if self._start_ts is None:
            self._start_ts = timestamp_ms

        self._buffer.append((timestamp_ms, features))
        self._trim(timestamp_ms)

        # 決定是否該輸出
        if self._next_output_ts is None:
            # 第一次：等到距第一幀已累積完整 WINDOW_MS 才開始輸出
            # 注意：不能用 buffer[0][0] 判斷，因為 _trim 後 earliest_ts 已前移
            if timestamp_ms - self._start_ts < self.window_ms:
                return None
            self._next_output_ts = timestamp_ms

        if timestamp_ms < self._next_output_ts:
            return None

        self._next_output_ts = timestamp_ms + self.stride_ms
        self._last_produced = True    # 本次確實產生了視窗（不論有效無效）
        return self._compute_window()

    # ------------------------------------------------------------------ #
    def _trim(self, current_ts: int):
        """移除超出視窗長度的舊幀。"""
        cutoff = current_ts - self.window_ms
        while self._buffer and self._buffer[0][0] < cutoff:
            self._buffer.popleft()

    # ------------------------------------------------------------------ #
    def _compute_window(self) -> dict | None:
        """
        計算目前緩衝的視窗特徵。
        有效幀比例 < MIN_VALID_RATIO → 回傳 None。
        """
        total = len(self._buffer)
        valid_frames = [(ts, f) for ts, f in self._buffer if f is not None]
        n_valid = len(valid_frames)

        if total == 0 or n_valid / total < config.MIN_VALID_RATIO:
            return None

        # 肩角閃跳幀：該側手臂特徵不列入統計
        skip: dict[str, set[int]] = {}
        for side in ("L", "R"):
            bad = spike_frames([f.get(f"{side}_shoulder_angle") for _, f in valid_frames],
                               config.ARM_SPIKE_DEG, config.ARM_SPIKE_MIN_FRAMES,
                               config.ARM_SPIKE_MAX_SHARE)
            for feat in _arm_feats(side):
                skip[feat] = bad

        # 對每個特徵收集有效幀的值（按時間順序，delta 才能正確算首-末）
        feature_values: dict[str, list[float]] = {feat: [] for feat in _FRAME_FEATURES}
        for k, (_, f) in enumerate(valid_frames):
            for feat in _FRAME_FEATURES:
                if k in skip.get(feat, ()):
                    continue
                val = f.get(feat)
                if val is not None and not math.isnan(val):
                    feature_values[feat].append(float(val))

        result = {}
        for feat in _FRAME_FEATURES:
            vals = feature_values[feat]
            if not vals:
                # 該特徵在視窗內完全沒有值（例如手腕一直在畫面外）→ NaN
                for stat in _STATS:
                    result[f"{feat}_{stat}"] = float("nan")
            else:
                stats = _compute_stats(vals)
                for stat in _STATS:
                    result[f"{feat}_{stat}"] = stats[stat]

        return result

    # ------------------------------------------------------------------ #
    def reset(self):
        """清空緩衝（換題時呼叫）。"""
        self._buffer.clear()
        self._next_output_ts = None
        self._start_ts = None
        self._last_produced = False
