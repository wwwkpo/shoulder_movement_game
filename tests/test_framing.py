"""取景檢查（framing.py）與錄製工具的 FPS 提醒。

執行：python tests/test_framing.py
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from framing import arm_length, check_framing, out_of_frame  # noqa: E402
from pose import L_WRIST  # noqa: E402
from tests.test_features import ARM, make_pose  # noqa: E402
from tools.dataset import RAW_COLUMNS  # noqa: E402
from tools.record import rec_fps_warn  # noqa: E402

# make_pose：肩 y=300、腳踝 y=700、肩 x=600/700、手臂長 160px
W, H = 1280, 800


def zoom(lm, factor, center=(650, 500)):
    """模擬人往鏡頭走近（factor > 1）：以 center 為中心放大座標。"""
    out = lm.copy()
    out[:, :2] = (out[:, :2] - center) * factor + center
    return out


class TestFraming(unittest.TestCase):

    def test_arm_length(self):
        self.assertAlmostEqual(arm_length(make_pose()), 2 * ARM, places=3)

    def test_good_framing(self):
        r = check_framing(make_pose(), W, H)
        self.assertTrue(r.ok, r.problems)
        self.assertAlmostEqual(r.hand_top_y, 300 - 2 * ARM * 1.1, places=3)

    def test_too_close(self):
        # 走近 1.6 倍：腳踝出下緣、舉手會出上緣（S1 的狀況）
        r = check_framing(zoom(make_pose(), 1.6), W, H)
        self.assertFalse(r.ok)
        self.assertEqual(len(r.problems), 2)
        self.assertTrue(any("腳踝" in p for p in r.problems))
        self.assertTrue(any("上方" in p for p in r.problems))

    def test_ankles_cut(self):
        r = check_framing(make_pose(), W, 705)   # 腳踝 y=700 落在下緣邊界內
        self.assertFalse(r.ok)
        self.assertEqual(len(r.problems), 1)
        self.assertIn("腳踝", r.problems[0])

    def test_not_centered(self):
        lm = make_pose()
        lm[:, 0] += 480   # 往右邊站：右側伸手會出畫面
        r = check_framing(lm, W, H)
        self.assertFalse(r.ok)
        self.assertTrue(any("左右" in p for p in r.problems))

    def test_out_of_frame(self):
        lm = make_pose()
        self.assertEqual(out_of_frame(lm, W, H), [])
        lm[L_WRIST, 1] = -20
        self.assertEqual(out_of_frame(lm, W, H), ["L_wrist"])
        self.assertIn("L_ankle", out_of_frame(lm, W, 650))


class TestRecorderExtras(unittest.TestCase):

    def test_fps_warning(self):
        self.assertIsNone(rec_fps_warn(list(range(0, 3000, 33))))      # 30 FPS
        low = rec_fps_warn(list(range(0, 3000, 67)))                   # 15 FPS
        self.assertIsNotNone(low)
        self.assertAlmostEqual(low, 15, delta=0.5)
        self.assertIsNone(rec_fps_warn([0]))

    def test_raw_columns(self):
        # 新欄位接在最後，舊檔（沒有這兩欄）仍可讀
        self.assertEqual(RAW_COLUMNS[-2:], ["video_frame", "out_of_frame"])


if __name__ == "__main__":
    unittest.main(verbosity=1)
