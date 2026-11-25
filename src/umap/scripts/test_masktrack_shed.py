"""Unit test of the masktrack load-shedding selection (instsel.select_frame). Plain unittest, no ROS: python3 -m unittest test_masktrack_shed"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from instsel import select_frame  # noqa: E402

TOL = 5e-3


class SelectFrame(unittest.TestCase):
    def test_none_ready_gives_head(self):
        self.assertEqual(select_frame([1.0, 1.0667, 1.1333], 0.9, TOL), 0)

    def test_head_only_ready(self):
        self.assertEqual(select_frame([1.0, 1.0667, 1.1333], 1.0, TOL), 0)

    def test_several_ready_gives_last_ready(self):
        self.assertEqual(select_frame([1.0, 1.0667, 1.1333, 1.2], 1.1333, TOL), 2)
        self.assertEqual(select_frame([1.0, 1.0667, 1.1333, 1.2], 5.0, TOL), 3)

    def test_tolerance_counts_as_ready(self):
        self.assertEqual(select_frame([1.0, 1.0667], 1.0667 - 0.004, TOL), 1)
        self.assertEqual(select_frame([1.0, 1.0667], 1.0667 - 0.006, TOL), 0)

    def test_gap_between_frames(self):
        # frames with no message of their own stamp, but a later message (stamp 1.4) exists: every frame up to it is ready
        self.assertEqual(select_frame([1.0, 1.0667, 1.2, 1.3, 1.5], 1.4, TOL), 3)
        # message stamps lag behind: nothing ready, head (timeout case)
        self.assertEqual(select_frame([1.0, 1.0667], 0.5, TOL), 0)

    def test_single_and_empty(self):
        self.assertEqual(select_frame([1.0], 2.0, TOL), 0)
        self.assertEqual(select_frame([], 2.0, TOL), 0)


if __name__ == '__main__':
    unittest.main()
