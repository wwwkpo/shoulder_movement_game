"""取景檢查（framing.py）與錄製工具的 FPS 提醒。

執行：python tests/test_framing.py
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

import config  # noqa: E402
from framing import FramingGate, check_framing, out_of_frame, upper_arm_length  # noqa: E402
from pose import L_ELBOW, L_WRIST  # noqa: E402
from tests.test_features import ARM, make_pose  # noqa: E402
from tools.dataset import RAW_COLUMNS  # noqa: E402
from tools.record import rec_fps_warn  # noqa: E402

# make_pose：肩 y=300、髖 y=500、肩寬 100px、肩 x=600/700、上臂 80px
W, H = 1280, 800


def zoom(lm, factor, center=(650, 400)):
    """模擬人往鏡頭走近（factor > 1）：以 center 為中心放大座標。"""
    out = lm.copy()
    out[:, :2] = (out[:, :2] - center) * factor + center
    return out


class TestFraming(unittest.TestCase):

    def test_upper_arm_length(self):
        self.assertAlmostEqual(upper_arm_length(make_pose()), ARM, places=3)

    def test_good_framing(self):
        r = check_framing(make_pose(), W, H)
        self.assertTrue(r.ok, r.problems)
        self.assertAlmostEqual(r.elbow_top_y, 300 - ARM * 1.1, places=3)
        self.assertAlmostEqual(r.squat_hip_y, 500 + 100 * 1.5, places=3)

    def test_ankles_not_required(self):
        # 腳踝 / 手腕出畫面不影響取景合格（S1 那種近距離只要髖部蹲下還在畫面內就好）
        r = check_framing(make_pose(), W, 680)   # 腳踝 y=700 已出畫面
        self.assertTrue(r.ok, r.problems)

    def test_too_close(self):
        # 走近 3 倍：蹲下髖部出下緣、舉手手肘出上緣（都超過容許量）
        r = check_framing(zoom(make_pose(), 3), W, H)
        self.assertFalse(r.ok)
        self.assertTrue(any("下方" in p for p in r.problems))
        self.assertTrue(any("上方" in p for p in r.problems))

    def test_squat_room(self):
        # 蹲下髖部預估 y=650；容許 50px
        self.assertTrue(check_framing(make_pose(), W, 640).ok)    # 超出 23px：容許
        r = check_framing(make_pose(), W, 590)                    # 超出 73px
        self.assertFalse(r.ok)
        self.assertEqual(len(r.problems), 1)
        self.assertIn("下方", r.problems[0])

    def test_elbow_top_tolerance(self):
        # 肘最高點預估 y=212；畫面往上裁 220px → 超出 8+16 邊界 < 50 容許
        lm = make_pose()
        lm[:, 1] -= 220
        self.assertTrue(check_framing(lm, W, H).ok)
        lm[:, 1] -= 60
        r = check_framing(lm, W, H)
        self.assertFalse(r.ok)
        self.assertTrue(any("上方" in p for p in r.problems))

    def test_not_centered(self):
        lm = make_pose()
        lm[:, 0] += 560   # 往右邊站：右側伸手會出畫面
        r = check_framing(lm, W, H)
        self.assertFalse(r.ok)
        self.assertTrue(any("左右" in p for p in r.problems))

    def test_out_of_frame(self):
        lm = make_pose()
        self.assertEqual(out_of_frame(lm, W, H), [])
        lm[L_WRIST, 1] = -20
        self.assertEqual(out_of_frame(lm, W, H), [])           # 手腕是選用點
        self.assertEqual(out_of_frame(lm, W, H, include_optional=True), ["L_wrist"])
        self.assertNotIn("L_ankle", out_of_frame(lm, W, 650))
        lm[L_ELBOW, 1] = -5
        self.assertEqual(out_of_frame(lm, W, H), ["L_elbow"])
        self.assertEqual(out_of_frame(lm, W, H, tolerant=True), [])   # 容許 50px
        lm[L_ELBOW, 1] = -60
        self.assertEqual(out_of_frame(lm, W, H, tolerant=True), ["L_elbow"])


class TestRecorderExtras(unittest.TestCase):

    def test_fps_warning(self):
        self.assertIsNone(rec_fps_warn(list(range(0, 3000, 33))))      # 30 FPS
        low = rec_fps_warn(list(range(0, 3000, 67)))                   # 15 FPS
        self.assertIsNotNone(low)
        self.assertAlmostEqual(low, 15, delta=0.5)
        self.assertIsNone(rec_fps_warn([0]))

    def test_gate_needs_sustained_ok(self):
        """取景要連續合格 FRAMING_OK_MS 才放行；中途站太近或沒偵測到人就重新計時。"""
        disp = np.zeros((H, W, 3), np.uint8)
        g = FramingGate()
        ok_ms = config.FRAMING_OK_MS
        self.assertFalse(g.feed(disp, make_pose(), 0, True))
        self.assertFalse(g.feed(disp, zoom(make_pose(), 3.0), ok_ms // 2, True))    # 太近 → 重來
        self.assertFalse(g.feed(disp, make_pose(), ok_ms, True))
        self.assertFalse(g.feed(disp, None, ok_ms + 100, True))                      # 沒人 → 重來
        self.assertFalse(g.feed(disp, make_pose(), ok_ms + 200, True))
        self.assertTrue(g.feed(disp, make_pose(), 2 * ok_ms + 200, True))
        self.assertTrue(g.feed(disp, None, 2 * ok_ms + 300, True))                   # 通過後不再檢查
        self.assertTrue(FramingGate(skip=True).feed(disp, None, 0, True))

    def test_raw_columns(self):
        # 新欄位接在最後，舊檔（沒有這兩欄）仍可讀
        self.assertEqual(RAW_COLUMNS[-2:], ["video_frame", "out_of_frame"])


if __name__ == "__main__":
    unittest.main(verbosity=1)
