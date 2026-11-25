"""Unit test of the M2 stamp-keyed image buffer of para_clipnode (stampbuf.py). Plain unittest, no ROS: python3 -m unittest test_stampbuf
Queue bound: the Obstacles subscriber's queue_size is a rospy argument and is checked by reading para_clipnode.py (no ROS here)."""
import os
import re
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stampbuf import StampImageBuffer, StampStats  # noqa: E402


class Lookup(unittest.TestCase):
    def setUp(self):
        self.b = StampImageBuffer(30)
        for k in (100, 200, 300):
            self.b.put(k, "img%d" % k)

    def test_exact_hit_is_not_the_latest(self):
        img, kind, used = self.b.lookup(200)
        self.assertEqual((img, kind, used), ("img200", "exact", 200))
        self.assertEqual(self.b.latest(), ("img300", 300))      # the old code would have used this one

    def test_miss_gives_nearest_older(self):
        self.assertEqual(self.b.lookup(250), ("img200", "older", 200))
        self.assertEqual(self.b.lookup(999), ("img300", "older", 300))

    def test_stamp_before_buffer_gives_nearest_newer(self):
        self.assertEqual(self.b.lookup(50), ("img100", "newer", 100))

    def test_empty(self):
        self.assertEqual(StampImageBuffer(3).lookup(1), (None, "none", None))
        self.assertEqual(StampImageBuffer(3).latest(), (None, None))

    def test_eviction_keeps_last_n(self):
        b = StampImageBuffer(3)
        for k in range(10):
            b.put(k, k)
        self.assertEqual(len(b), 3)
        self.assertEqual(b.lookup(9)[1], "exact")
        self.assertEqual(b.lookup(7)[1], "exact")
        self.assertEqual(b.lookup(6), (7, "newer", 7))          # evicted: 6 precedes the buffer

    def test_out_of_order_arrival(self):
        b = StampImageBuffer(5)
        b.put(2, "b"); b.put(1, "a")                             # a late frame arrives after a newer one
        self.assertEqual(b.latest(), ("a", 1))                   # latest ARRIVED, as the old attribute
        self.assertEqual(b.lookup(2), ("b", "exact", 2))

    def test_same_stamp_replaced(self):
        b = StampImageBuffer(2)
        b.put(1, "x"); b.put(1, "y")
        self.assertEqual(len(b), 1)
        self.assertEqual(b.lookup(1)[0], "y")

    def test_bad_size(self):
        with self.assertRaises(ValueError):
            StampImageBuffer(0)


class Stats(unittest.TestCase):
    def test_counts(self):
        s = StampStats()
        s.add("exact", 300, 300, 2)      # matches the latest: the old code was right
        s.add("exact", 200, 300, 3)      # the bug's footprint
        s.add("older", 200, 300, 1)      # miss, also differs from latest
        s.add("older", 300, 300, 4)      # miss, but the older image IS the latest: no difference
        self.assertEqual((s.msgs, s.crops, s.msgs_differ, s.crops_differ, s.msgs_miss), (4, 10, 2, 4, 2))
        self.assertIn("msgs=4", s.line())


class QueueBound(unittest.TestCase):
    def test_obstacle_subscriber_is_bounded(self):
        src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "para_clipnode.py")).read()
        m = re.search(r"'tracker/dynamic_obstacles'.*?queue_size=int\(rospy\.get_param\('~obstacle_queue_size', (\d+)\)\)", src, re.S)
        self.assertIsNotNone(m, "dynamic_obstacles subscriber has no queue_size")
        self.assertEqual(int(m.group(1)), 5)


if __name__ == '__main__':
    unittest.main()
