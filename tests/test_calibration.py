"""test_calibration.py：CalibrationResult.update_base_hip() 與 baseline_update_ok() 的單元測試。

執行：python tests/test_calibration.py
"""
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config
from calibration import CalibrationResult, baseline_update_ok


class TestBaselineUpdate(unittest.TestCase):

    def setUp(self):
        self._orig_tau    = config.BASELINE_UPDATE_TAU
        self._orig_max_std    = config.BASELINE_UPDATE_MAX_STD
        self._orig_max_offset = config.BASELINE_UPDATE_MAX_OFFSET
        config.BASELINE_UPDATE_TAU        = 15.0
        config.BASELINE_UPDATE_MAX_STD    = 0.05
        config.BASELINE_UPDATE_MAX_OFFSET = 0.3

    def tearDown(self):
        config.BASELINE_UPDATE_TAU        = self._orig_tau
        config.BASELINE_UPDATE_MAX_STD    = self._orig_max_std
        config.BASELINE_UPDATE_MAX_OFFSET = self._orig_max_offset

    # ------------------------------------------------------------------ #
    # EMA 數學驗證
    # ------------------------------------------------------------------ #

    def test_ema_moves_toward_actual(self):
        """update_base_hip 一步後，基準應往實際值靠近（不超過）。"""
        cal = CalibrationResult(500.0, 100.0, 0.0)
        cal.update_base_hip(520.0, dt_s=0.033)
        self.assertGreater(cal.base_hip_y_px, 500.0, "基準應往 520 移動")
        self.assertLess(cal.base_hip_y_px, 520.0, "基準不應一步跳過 520")

    def test_ema_alpha_one_tau(self):
        """dt = 1 tau 時，alpha = 1 - exp(-1) ≈ 0.6321，基準移動量正確。"""
        cal = CalibrationResult(500.0, 100.0, 0.0)
        tau = config.BASELINE_UPDATE_TAU      # 15.0
        cal.update_base_hip(520.0, dt_s=tau)  # dt = tau → alpha ≈ 0.6321
        alpha = 1.0 - math.exp(-1.0)
        expected = 500.0 + alpha * (520.0 - 500.0)
        self.assertAlmostEqual(cal.base_hip_y_px, expected, places=5)

    def test_ema_converges_over_many_frames(self):
        """連續更新 450 幀（dt=0.033s × 450 ≈ 15s = 1 tau）後，基準應移動超過 50%。"""
        cal = CalibrationResult(500.0, 100.0, 0.0)
        actual = 520.0
        for _ in range(450):
            cal.update_base_hip(actual, dt_s=0.033)
        # 1 tau → 約 63.2% 修正；允許誤差
        self.assertGreater(cal.base_hip_y_px, 500.0 + 0.5 * (actual - 500.0),
                           "1 tau 後應修正超過 50%")

    # ------------------------------------------------------------------ #
    # baseline_update_ok 條件驗證
    # ------------------------------------------------------------------ #

    def test_stable_standing_allows_update(self):
        """站穩時（none, 低 std, 小偏移）→ 允許更新。"""
        win = {"hip_rise_std": 0.02, "hip_rise_mean": -0.05}
        self.assertTrue(baseline_update_ok("none", win))

    def test_non_none_prediction_blocks_update(self):
        """非 none 預測（蹲下、跳躍等）→ 不更新。"""
        win = {"hip_rise_std": 0.02, "hip_rise_mean": -0.05}
        self.assertFalse(baseline_update_ok("squat", win))
        self.assertFalse(baseline_update_ok("jump",  win))
        self.assertFalse(baseline_update_ok("left_90", win))

    def test_large_hip_offset_blocks_update(self):
        """hip_rise_mean 絕對值超過 BASELINE_UPDATE_MAX_OFFSET → 不更新（蹲/落地）。"""
        win_squat = {"hip_rise_std": 0.02, "hip_rise_mean": -0.35}
        win_jump  = {"hip_rise_std": 0.02, "hip_rise_mean":  0.35}
        self.assertFalse(baseline_update_ok("none", win_squat))
        self.assertFalse(baseline_update_ok("none", win_jump))

    def test_large_std_blocks_update(self):
        """hip_rise_std 超過 BASELINE_UPDATE_MAX_STD → 不更新（身體晃動）。"""
        win = {"hip_rise_std": 0.08, "hip_rise_mean": -0.05}
        self.assertFalse(baseline_update_ok("none", win))


class TestShoulderRise(unittest.TestCase):

    def test_shoulder_rise_and_nan_hip(self):
        cal = CalibrationResult(500.0, 100.0, 0.0, base_shoulder_y_px=300.0)
        f = cal.add_hip_rise({}, {"hip_y_px": float("nan"), "shoulder_y_px": 360.0,
                                  "shoulder_width_px": 100.0})
        self.assertTrue(math.isnan(f["hip_rise"]))
        self.assertAlmostEqual(f["shoulder_rise"], -0.6)

    def test_update_skips_nan(self):
        cal = CalibrationResult(500.0, 100.0, 0.0, base_shoulder_y_px=300.0)
        cal.update_base_hip(float("nan"), 1.0, 320.0)
        self.assertEqual(cal.base_hip_y_px, 500.0)
        self.assertGreater(cal.base_shoulder_y_px, 300.0)

    def test_old_signature(self):
        cal = CalibrationResult(500.0, 100.0, 0.0)          # 沒有肩膀基準 → shoulder_rise NaN
        f = cal.add_hip_rise({}, {"hip_y_px": 500.0, "shoulder_y_px": 300.0})
        self.assertEqual(f["hip_rise"], 0.0)
        self.assertTrue(math.isnan(f["shoulder_rise"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
