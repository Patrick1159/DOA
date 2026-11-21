// Build: g++ -std=c++14 -O2 -Wall -Wextra -isystem <eigen-3.3.7> -Isrc/umap/include src/umap/test/v5v6_test.cpp -o /tmp/v5v6_test && /tmp/v5v6_test
// Standalone tests of the tracker side of V5 (coast_mover: keep | drop) and V6 (Detection::truncated_um, umap_continuation_censor)
// of track_store.h (no gtest, no ROS, no OpenCV). The U-map side of V6 (uvBoxContinuation) is tested in umap_core_test.cpp.
// Exit code != 0 on failure.
#include <umap/scot/dodt_vote.h>
#include <umap/scot/track_store.h>

#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

using namespace scot;
using Eigen::Matrix2d;
using Eigen::Matrix3d;
using Eigen::Vector2d;
using Eigen::Vector3d;

static int g_fail = 0;
static void report(const char* name, bool ok, const char* detail = "") {
  std::printf("%s  %s  %s\n", ok ? "PASS" : "FAIL", name, detail);
  if (!ok) ++g_fail;
}

static const double kDt = 1.0 / 15.0;

static Matrix3d camRot() {  // camera looking along +x
  Matrix3d R;
  R << 0, 0, 1, -1, 0, 0, 0, -1, 0;
  return R;
}

static Detection makeDet(int id, const Vector2d& z, double zh, const std::vector<Vector3d>& pts, double sigma = 0.1) {
  Detection d;
  d.id = id;
  d.z = z;
  d.R = Matrix2d::Identity() * sigma * sigma;
  d.width = 0.5;
  d.height = 1.7;
  d.thickness = 0.4;
  d.z_height = zh;
  d.pts = pts;
  return d;
}

static std::vector<Vector3d> patch(double x0, double yc, double w, double z0, double z1) {
  std::vector<Vector3d> out;
  for (double y = yc - 0.5 * w; y <= yc + 0.5 * w + 1e-9; y += 0.05)
    for (double z = z0; z <= z1 + 1e-9; z += 0.05) out.push_back(Vector3d(x0, y, z));
  return out;
}

// The export rule of scot_tracker_node.cpp publishTracks (publish_static: false): a track is exported iff its published flag is set.
static int nExported(const TrackStore& s) {
  int n = 0;
  for (const Track& t : s.tracks())
    if (t.mover_out) ++n;
  return n;
}

// One mover (GLRT or voting) walking toward the camera at 1.2 m/s; frames [0, k_walk) detections, [k_walk, k_walk + k_gap) none (occluded),
// then detections again for k_back frames. Returns per-phase facts.
struct Phases {
  bool mover_before = false;          // internal decision at the end of the walk
  int coast_frames = 0;               // frames with status COASTING
  int coast_out_true = 0;             // ... of which published as mover
  int coast_exported = 0;             // ... of which the track is exported
  bool internal_kept = true;          // internal decision stays true while coasting
  bool back_out_first_frame = false;  // published flag right on the first associated frame after the gap
  bool back_internal = false;
};
static Phases walkOccludeReturn(int mover_test, int coast_mover, int k_walk, int k_gap, int k_back) {
  TrackStoreParams p;
  p.mover_test = mover_test;
  p.dv.consistency = 1;
  p.coast_mover = coast_mover;
  TrackStore s(p);
  std::mt19937 rng(5);
  std::normal_distribution<double> n01(0.0, 1.0);
  Phases ph;
  const int total = k_walk + k_gap + k_back;
  for (int k = 0; k < total; ++k) {
    const double t = 20.0 + k * kDt;
    const double px = 6.0 - 1.2 * k * kDt, py = -1.0;
    TrackStore::DetVec dets;
    const bool occluded = k >= k_walk && k < k_walk + k_gap;
    if (!occluded) dets.push_back(makeDet(0, Vector2d(px + 0.2 + 0.02 * n01(rng), py + 0.02 * n01(rng)), 0.9, patch(px, py, 0.5, 0.2, 1.75), 0.03));
    s.setCameraPose(Vector3d(0, 0, 0.55), camRot());
    s.process(t, dets, FovPredicate(), [](const Track&, const Vector2d&) { return 0.05; });
    if (s.tracks().empty()) continue;
    const Track& tr = s.tracks()[0];
    if (k == k_walk - 1) ph.mover_before = tr.mover;
    if (occluded) {
      if (tr.status == Track::COASTING) {
        ++ph.coast_frames;
        if (tr.mover_out) ++ph.coast_out_true;
        if (nExported(s) > 0) ++ph.coast_exported;
        if (!tr.mover) ph.internal_kept = false;
      }
    }
    if (k == k_walk + k_gap) {
      ph.back_out_first_frame = tr.mover_out;
      ph.back_internal = tr.mover;
    }
  }
  return ph;
}

static void testV5() {
  char buf[200];
  for (int mt = 0; mt < 2; ++mt) {
    const char* name = mt == 0 ? "glrt" : "dodt_vote";
    const int walk = mt == 0 ? 40 : 20;
    const Phases keep = walkOccludeReturn(mt, 0, walk, 4, 6), drop = walkOccludeReturn(mt, 1, walk, 4, 6);
    std::snprintf(buf, sizeof buf, "[%s] keep: coast %d, published %d, exported %d; drop: coast %d, published %d, exported %d", name,
                  keep.coast_frames, keep.coast_out_true, keep.coast_exported, drop.coast_frames, drop.coast_out_true, drop.coast_exported);
    report((std::string("5a ") + name + ": keep (default) publishes the mover flag while coasting, drop does not").c_str(),
           keep.mover_before && keep.coast_frames >= 3 && keep.coast_out_true == keep.coast_frames && keep.coast_exported == keep.coast_frames &&
               drop.mover_before && drop.coast_frames >= 3 && drop.coast_out_true == 0 && drop.coast_exported == 0, buf);
    std::snprintf(buf, sizeof buf, "[%s] internal decision kept while coasting: %d; back after the gap: published %d, decision %d", name,
                  drop.internal_kept ? 1 : 0, drop.back_out_first_frame ? 1 : 0, drop.back_internal ? 1 : 0);
    report((std::string("5b ") + name + ": drop keeps the decision and re-publishes it on the first associated frame").c_str(),
           drop.internal_kept && drop.back_out_first_frame && drop.back_internal, buf);
  }
  // 5c: without any miss drop and keep are identical frame by frame (the flag only differs on coasting frames); keep: mover_out == mover always.
  bool same = true, keep_eq = true;
  TrackStoreParams pk, pd;
  pd.coast_mover = 1;
  TrackStore a(pk), b(pd);
  std::mt19937 rng(3);
  std::normal_distribution<double> n01(0.0, 1.0);
  for (int k = 0; k < 80; ++k) {
    const double t = 5.0 + k * kDt;
    TrackStore::DetVec da, db;
    for (int i = 0; i < 3; ++i) {
      const Vector2d z(3.0 + 0.9 * i + (i == 1 ? 1.0 * k * kDt : 0.0) + 0.03 * n01(rng), -1.0 + 1.4 * i + 0.03 * n01(rng));
      da.push_back(makeDet(i, z, 0.9, std::vector<Vector3d>(), 0.05));
      db.push_back(makeDet(i, z, 0.9, std::vector<Vector3d>(), 0.05));
    }
    a.process(t, da, FovPredicate(), PdFunction());
    b.process(t, db, FovPredicate(), PdFunction());
    if (a.tracks().size() != b.tracks().size()) {
      same = false;
      break;
    }
    for (std::size_t i = 0; i < a.tracks().size(); ++i) {
      const Track &x = a.tracks()[i], &y = b.tracks()[i];
      keep_eq = keep_eq && (x.mover_out == x.mover);
      same = same && x.id == y.id && x.mover == y.mover && x.mover_out == y.mover_out && (x.kf.x - y.kf.x).norm() == 0.0;
    }
  }
  report("5c coast_mover keep == drop when no track ever coasts; keep always publishes the decision", same && keep_eq);
}

// ---- V6: a camera-pinned wall fragment (the points stay in the world, the box slides at the robot's speed) ----
// width 0.4 m at 1.5 m/s: a point moves 0.5 m in the 5 frames of the DODT comparison, more than the fragment is wide, so every point of the
// current fragment is "new" and votes dynamic (the failure of the Gazebo runs: V4 report, far false movers).
static bool slidingWallMover(int mover_test, bool truncated_um, int* n_trunc_frames) {
  std::vector<Vector3d> wall;
  for (double x = -10; x < 60; x += 0.05)
    for (double z = 0.25; z <= 1.8; z += 0.05) wall.push_back(Vector3d(x, -2.3, z));
  TrackStoreParams p;
  p.mover_test = mover_test;
  TrackStore s(p);
  std::mt19937 rng(9);
  std::normal_distribution<double> n01(0.0, 1.0);
  bool ever = false;
  int n_tr = 0;
  const double v = 1.5;
  for (int k = 0; k < 90; ++k) {
    const double cx = v * k * kDt;
    std::vector<Vector3d> pts;
    for (const Vector3d& q : wall)
      if (q.x() - cx >= 2.8 && q.x() - cx <= 3.2) pts.push_back(q);
    TrackStore::DetVec dets;
    Detection d = makeDet(0, Vector2d(cx + 3.0 + 0.02 * n01(rng), -2.3 + 0.02 * n01(rng)), 0.9, pts, 0.03);
    d.truncated_um = truncated_um;
    dets.push_back(d);
    s.setCameraPose(Vector3d(cx, 0, 0.55), camRot());
    s.process(10.0 + k * kDt, dets, FovPredicate(), PdFunction());
    if (!s.tracks().empty()) {
      ever = ever || s.tracks()[0].mover;
      if (s.tracks()[0].um_trunc_last) ++n_tr;
    }
  }
  if (n_trunc_frames != nullptr) *n_trunc_frames = n_tr;
  return ever;
}

static void testV6() {
  char buf[160];
  for (int mt = 1; mt >= 0; --mt) {
    const char* name = mt == 1 ? "dodt_vote" : "glrt";
    int n_off = 0, n_on = 0;
    const bool off = slidingWallMover(mt, false, &n_off), on = slidingWallMover(mt, true, &n_on);
    std::snprintf(buf, sizeof buf, "[%s] sliding wall fragment mover: unflagged %d, flagged %d (flagged frames %d)", name, off ? 1 : 0, on ? 1 : 0, n_on);
    report((std::string("6a ") + name + ": a continuation-truncated sliding wall fragment never becomes a mover; unflagged it does").c_str(),
           off && !on && n_off == 0 && n_on > 60, buf);
  }
  // 6b: a real mover whose detections are flagged keeps its flag while flagged frames come (held, not cleared), and a flagged frame casts no vote.
  {
    TrackStoreParams p;
    p.mover_test = 1;
    p.dv.consistency = 1;
    TrackStore s(p);
    bool held = true, was = false;
    int n_unevaluated_flagged = 0, n_flagged = 0;
    for (int k = 0; k < 45; ++k) {
      const double px = 6.0 - 1.2 * k * kDt;
      TrackStore::DetVec dets;
      Detection d = makeDet(0, Vector2d(px + 0.2, -1.0), 0.9, patch(px, -1.0, 0.5, 0.2, 1.75), 0.03);
      d.truncated_um = (k >= 25 && k < 31);
      dets.push_back(d);
      s.setCameraPose(Vector3d(0, 0, 0.55), camRot());
      s.process(30.0 + k * kDt, dets, FovPredicate(), PdFunction());
      const Track& tr = s.tracks()[0];
      if (k == 24) was = tr.mover;
      if (d.truncated_um) {
        ++n_flagged;
        if (!tr.dv.evaluated) ++n_unevaluated_flagged;
        if (!tr.mover) held = false;
      }
    }
    std::snprintf(buf, sizeof buf, "mover before the flagged frames %d, %d flagged frames, %d without a vote, flag held %d", was ? 1 : 0, n_flagged,
                  n_unevaluated_flagged, held ? 1 : 0);
    report("6b voting: flagged frames cast no vote and the flag keeps its state", was && n_flagged == 6 && n_unevaluated_flagged == 6 && held, buf);
  }
}

int main() {
  testV5();
  testV6();
  std::printf(g_fail == 0 ? "ALL PASS\n" : "FAILURES: %d\n", g_fail);
  return g_fail == 0 ? 0 : 1;
}
