"""Tests of the 2026-11-25 masktrack_node edits: the FastSAM-None path and the default-off ~diag_dump. Plain unittest, no ROS / torch / GPU / FastSAM weights:
python3 -m unittest test_masktrack_diag   (needs numpy, scipy, opencv; rospy, torch, tf2_ros, message_filters, cv_bridge, fastsam and umap.msg are replaced by stubs).

MaskTrackNode is built through its real __init__ with a dict-backed rospy.get_param, then driven frame by frame through _process_frame with a synthetic stream
(textured image translating by ~1 px per frame, piecewise-plane depth, two box obstacles, a fake FastSAM whose masks are the obstacle boxes).
"""
import collections
import glob
import gzip
import os
import sys
import tempfile
import types
import unittest

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
H, W, FX, CX, CY = 480, 640, 605.3289, 320.0, 240.0
FIELDS = ('box_ids', 'centroid_x', 'centroid_y', 'centroid_z', 'thickness', 'height', 'width', 'box_x', 'box_y', 'box_width', 'box_height',
          'observed', 'confidence', 'meas_x', 'meas_y', 'meas_z', 'meas_depth', 'meas_cov')
PARAMS = {}


class Stamp:
    def __init__(self, t):
        self.t = float(t)

    def to_sec(self):
        return self.t


class Header:
    def __init__(self, t, frame_id='camera_color_optical_frame'):
        self.stamp, self.frame_id = Stamp(t), frame_id


class Obstacles:
    def __init__(self):
        self.header = Header(0.0)
        for a in FIELDS + ('meas_vel', 'meas_vel_cov', 'meas_vel_n'):
            setattr(self, a, [])


class Pub:
    def __init__(self, *a, **k):
        self.msgs = []

    def publish(self, m):
        self.msgs.append(m)


class Sub:
    def __init__(self, *a, **k):
        pass

    def registerCallback(self, *a):
        pass


class Prompt:
    def __init__(self, img, res, device=None):
        pass

    def box_prompt(self, bbox):
        x0, y0, x1, y1 = [int(round(b)) for b in bbox]
        m = np.zeros((H, W), bool)
        m[max(y0, 0):y1, max(x0, 0):x1] = True
        return [m]


class FakeModel:
    """FastSAM stand-in: returns None ("No object detected"), raises (the old failure), or a result with masks."""
    mode = 'masks'

    def __init__(self, *a, **k):
        pass

    def __call__(self, img, **kw):
        if FakeModel.mode == 'none':
            return None
        if FakeModel.mode == 'raise':
            nothing = None
            return nothing[0]               # what `res[0].masks` did: TypeError
        return [types.SimpleNamespace(masks=object())]


class Bridge:
    def imgmsg_to_cv2(self, msg, enc):
        return msg.arr


def install_stubs():
    def mod(name, **kw):
        m = types.ModuleType(name)
        m.__dict__.update(kw)
        sys.modules[name] = m
    log = lambda *a, **k: None
    mod('torch', load=lambda *a, **k: None, cuda=types.SimpleNamespace(synchronize=lambda: None, is_available=lambda: False), Tensor=type('Tensor', (), {}))
    mod('rospy', loginfo=log, logerr=log, logwarn=log, logwarn_throttle=log, get_param=lambda n, d=None: PARAMS.get(n, d), is_shutdown=lambda: False,
        on_shutdown=log, Publisher=Pub, Subscriber=Sub, Time=types.SimpleNamespace(from_sec=lambda s: s), Duration=lambda s: s)
    mod('message_filters', Subscriber=Sub, ApproximateTimeSynchronizer=Sub)
    mod('tf2_ros', Buffer=object, TransformListener=lambda b: None)
    mod('cv_bridge', CvBridge=Bridge)
    mod('sensor_msgs')
    mod('sensor_msgs.msg', Image=object)
    mod('fastsam', FastSAM=FakeModel, FastSAMPrompt=Prompt)
    mod('umap')
    mod('umap.msg', Obstacles=Obstacles, TrackFeedbackArray=object)
    mod('node_helpers', _OBSTACLE_FIELDS=FIELDS)
    mod('config_manager', ExtractorConfig=types.SimpleNamespace(FASTSAM_LIB_PATH='/nonexistent', FASTSAM_WEIGHTS_PATH='x'))


install_stubs()
sys.path.insert(0, HERE)
import masktrack_node as MT  # noqa: E402
from scipy.spatial.transform import Rotation as Rot  # noqa: E402


def stream(nframes, seed=0, hz=15.0):
    rng = np.random.RandomState(seed)
    tex = cv2.normalize(cv2.GaussianBlur(rng.randint(0, 255, (H + 80, W + 80, 3)).astype(np.float32), (0, 0), 1.6), None, 20, 235, cv2.NORM_MINMAX)
    patches = [cv2.GaussianBlur(rng.randint(0, 255, (260, 140, 3)).astype(np.float32), (0, 0), 1.4) for _ in range(2)]
    out = []
    for k in range(nframes):
        t = 100.0 + k / hz
        img = cv2.warpAffine(tex, np.float32([[1, 0, -(40 + 0.9 * k)], [0, 1, -40.0]]), (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        depth = np.full((H, W), 4.0, np.float32)
        m = Obstacles()
        m.header = Header(t)
        for j in range(2):
            bx, by, bw, bh, z = 120 + 250 * j + (k % 5), 120, 110, 220, 2.0 + 0.3 * j
            img[by:by + bh, bx:bx + bw] = np.clip(0.55 * img[by:by + bh, bx:bx + bw] + 0.45 * patches[j][:bh, :bw], 0, 255)
            depth[by:by + bh, bx:bx + bw] = z
            m.box_ids.append(j)
            m.box_x.append(bx)
            m.box_y.append(by)
            m.box_width.append(bw)
            m.box_height.append(bh)
            m.thickness.append(0.4)
            m.meas_depth.append(z)
            m.observed.append(not (j == 1 and k % 7 == 3))        # an unusable entry now and then
            for a in ('centroid_x', 'centroid_y', 'centroid_z', 'height', 'width', 'confidence', 'meas_x', 'meas_y', 'meas_z'):
                getattr(m, a).append(0.1 * j)
            m.meas_cov.extend([0.01, 0, 0, 0, 0.01, 0, 0, 0, 0.01])
        out.append((t, np.clip(img, 0, 255).astype(np.uint8), np.round(depth * 1000).astype(np.uint16), m))
    return out


class Msg:
    def __init__(self, arr, t):
        self.arr, self.header = arr, Header(t)


def fake_tf(target, source, stamp):
    if target == source:
        return np.eye(3), np.zeros(3)
    return Rot.from_euler('z', 0.02 * np.sin(0.7 * stamp)).as_matrix(), np.array([0.3 * (stamp - 100.0), 0.0, 0.0])


def make_node(log_dir, **params):
    PARAMS.clear()
    PARAMS.update({'/umap_node/camera': dict(fx=FX, fy=FX, cx=CX, cy=CY), '~log_dir': log_dir})
    PARAMS.update({'~' + k: v for k, v in params.items()})
    n = MT.MaskTrackNode()
    n._tf = fake_tf
    return n


def drive(node, frames, modes):
    """_process_frame for every frame; modes[k] = FakeModel mode of frame k. An exception does what MaskTrackNode._run does with it."""
    for k, (t, img, d16, m) in enumerate(frames):
        FakeModel.mode = modes[k]
        try:
            node._process_frame(t, Msg(img, t), Msg(d16, t), [m])
        except Exception:
            node._publish(m, None)
            if node.dd is not None:
                node._dd_skipped(m, 'frame_failed')


def key(m):
    return (m.header.stamp.to_sec(), tuple(m.box_ids), tuple(m.meas_vel), tuple(m.meas_vel_cov), tuple(m.meas_vel_n))


def rows_of(node, log_dir):
    node.log.flush()
    node.log.close()
    with gzip.open(os.path.join(log_dir, 'masktrack.csv.gz'), 'rt') as f:
        lines = f.read().splitlines()
    return [','.join(l.split(',')[:16] + l.split(',')[19:]) for l in lines[1:]]      # drop ms_fastsam, ms_klt, ms_total


class NonePath(unittest.TestCase):
    def test_none_equals_old_exception_path(self):
        frames = stream(40)
        modes_none = ['masks'] * 40
        modes_exc = ['masks'] * 40
        for k in (6, 7, 19, 30):
            modes_none[k], modes_exc[k] = 'none', 'raise'
        with tempfile.TemporaryDirectory() as da, tempfile.TemporaryDirectory() as db:
            a, b = make_node(da), make_node(db)
            drive(a, frames, modes_none)
            drive(b, frames, modes_exc)
            self.assertEqual(a.n_sam_none, 4)
            self.assertEqual([key(m) for m in a.pub.msgs], [key(m) for m in b.pub.msgs])
            self.assertEqual(len(a.pub.msgs), 40)
            self.assertEqual(rows_of(a, da), rows_of(b, db))
            self.assertTrue(np.array_equal(a.pts, b.pts) and np.array_equal(a.pid, b.pid))
            self.assertEqual(sorted(a.hist), sorted(b.hist))
            for p in a.hist:
                self.assertTrue(all(x[0] == y[0] and np.array_equal(x[1], y[1]) for x, y in zip(a.hist[p], b.hist[p])))
            # the None frames carry no velocity and no log rows
            for k in (6, 7, 19, 30):
                self.assertEqual(list(a.pub.msgs[k].meas_vel_n), [0, 0])
            self.assertGreater(sum(sum(m.meas_vel_n) for m in a.pub.msgs), 0)       # and the other frames do

    def test_empty_result_list(self):
        class R(list):
            pass
        for res in (None, [], [None]):
            n = make_node('')
            n.model = lambda img, _r=res, **kw: _r
            t, img, d16, m = stream(2)[0]
            n._process_frame(t, Msg(img, t), Msg(d16, t), [m])        # must not raise
            self.assertEqual(n.n_sam_none, 1)
            self.assertEqual(len(n.pub.msgs), 1)


class DiagDump(unittest.TestCase):
    def test_off_writes_nothing_and_changes_nothing(self):
        frames = stream(30)
        modes = ['masks'] * 30
        with tempfile.TemporaryDirectory() as da:
            a = make_node(da)
            self.assertIsNone(a.dd)
            drive(a, frames, modes)
            self.assertEqual(sorted(os.listdir(da)), ['masktrack.csv.gz', 'masktrack_seed_consts.json'])      # no diag dir, no extra file
            self.assertIsNone(a._dd_klt)
            self.assertEqual(a._dd_seed, {})
            self.assertFalse(os.path.exists(os.path.join(da, 'masktrack_diag')))

    def test_on_smoke_and_outputs_unchanged(self):
        frames = stream(30)
        modes = ['masks'] * 30
        modes[9] = 'none'
        with tempfile.TemporaryDirectory() as da, tempfile.TemporaryDirectory() as db, tempfile.TemporaryDirectory() as dd:
            off = make_node(da)
            on = make_node(db, diag_dump=True, diag_dump_dir=dd)
            self.assertIsNotNone(on.dd)
            drive(off, frames, modes)
            drive(on, frames, modes)
            self.assertEqual([key(m) for m in off.pub.msgs], [key(m) for m in on.pub.msgs])      # the dump changes no published message
            self.assertEqual(rows_of(off, da), rows_of(on, db))                                  # nor a masktrack.csv row
            on.dd.close()
            with gzip.open(os.path.join(dd, 'masktrack_diag.csv.gz'), 'rt') as f:
                lines = f.read().splitlines()
            self.assertEqual(lines[0].split(','), list(MT.DD_COLS))
            body = [l.split(',') for l in lines[1:]]
            self.assertEqual(len(body), 30 * 2)                                                  # one row per entry per frame
            col = {c: i for i, c in enumerate(MT.DD_COLS)}
            reasons = collections.Counter(r[col['reason']] for r in body)
            self.assertTrue(set(reasons) <= {'ok', 'few_points', 'short_span', 'no_tf', 'no_mask', 'fastsam_none', 'unusable', 'skipped', 'frame_failed'}, reasons)
            self.assertEqual(reasons['fastsam_none'] + reasons['unusable'] >= 2, True)
            self.assertGreater(reasons['ok'], 0)
            self.assertTrue(any(int(r[col['n_seeded']]) > 0 for r in body))
            self.assertTrue(any(r[col['reseed']] == '1' for r in body))
            self.assertTrue(all(r[col['max_chain_age_s']] == 'nan' or float(r[col['max_chain_age_s']]) >= 0 for r in body))
            npz = sorted(glob.glob(os.path.join(dd, 'crops', '*.npz')))
            self.assertGreater(len(npz), 0)
            frames_with_crops = {os.path.basename(p).split('_')[0] for p in npz}
            self.assertLessEqual(len(frames_with_crops), 10)                                     # every 3rd of 30 frames
            z = np.load(npz[-1])
            for k in ('stamp', 'box_id', 'box', 'origin', 'reason', 'rgb', 'mask', 'seeds', 'tracked', 'tracked_in_mask', 'fb_rej_p0', 'fb_rej_p1', 'depth_rej_p0'):
                self.assertIn(k, z.files)
            self.assertEqual(z['rgb'].shape[:2], z['mask'].shape)
            bx, by, bw, bh = z['box']
            self.assertGreaterEqual(z['rgb'].shape[1], bw)                                       # box + margin
            self.assertEqual(z['tracked'].shape[1], 2)

    def test_on_without_dir_stays_off(self):
        n = make_node('', diag_dump=True)
        self.assertIsNone(n.dd)


if __name__ == '__main__':
    unittest.main()
