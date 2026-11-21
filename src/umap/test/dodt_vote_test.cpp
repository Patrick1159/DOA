// Build: g++ -std=c++14 -O2 -Wall -Wextra -isystem <eigen-3.3.7> -Isrc/umap/include src/umap/test/dodt_vote_test.cpp -o /tmp/dodt_vote_test && /tmp/dodt_vote_test
// Standalone tests for umap/scot/dodt_vote.h and mover_test = dodt_vote of track_store.h (no gtest, no ROS). Exit code != 0 on failure.
#include <umap/scot/dodt_vote.h>
#include <umap/scot/track_store.h>

#include <chrono>
#include <cmath>
#include <cstdio>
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

// Camera looking along +x (optical z -> odom x, optical x -> odom -y, optical y -> odom -z).
static Matrix3d camRot() {
  Matrix3d R;
  R << 0, 0, 1, -1, 0, 0, 0, -1, 0;
  return R;
}

static Detection makeDet(int id, const Vector2d& z, double zh, const std::vector<Vector3d>& pts) {
  Detection d;
  d.id = id;
  d.z = z;
  d.R = Matrix2d::Identity() * 0.01;
  d.width = 0.5;
  d.height = 1.7;
  d.thickness = 0.4;
  d.z_height = zh;
  d.pts = pts;
  return d;
}

static TrackStoreParams dvParams(int consistency = 1) {
  TrackStoreParams p;
  p.mover_test = 1;
  p.dv.consistency = consistency;
  return p;
}

// Flat surface patch facing the camera: x = x0, y in [yc - w/2, yc + w/2], z in [z0, z1], 0.05 m lattice.
static std::vector<Vector3d> patch(double x0, double yc, double w, double z0, double z1) {
  std::vector<Vector3d> out;
  for (double y = yc - 0.5 * w; y <= yc + 0.5 * w + 1e-9; y += 0.05)
    for (double z = z0; z <= z1 + 1e-9; z += 0.05) out.push_back(Vector3d(x0, y, z));
  return out;
}

// ---- 1. sliding wall fragment: the points stay in the world, the centroid moves at the robot's speed ----
static void testSlidingWall() {
  std::vector<Vector3d> wall;  // static corridor wall at y = -2.3 (odom)
  for (double x = -10; x < 60; x += 0.05)
    for (double z = 0.25; z <= 1.8; z += 0.05) wall.push_back(Vector3d(x, -2.3, z));
  TrackStore dv(dvParams()), gl;  // gl: default parameters = GLRT
  bool dv_mover_ever = false, gl_mover_ever = false;
  double max_ratio = 0.0, min_kf = 1e9;
  int n_eval = 0;
  for (int k = 0; k < 90; ++k) {
    const double t = 10.0 + k * kDt, cx = 0.6 * k * kDt;
    std::vector<Vector3d> pts;
    for (const Vector3d& p : wall)
      if (p.x() - cx >= 2.6 && p.x() - cx <= 3.4) pts.push_back(p);  // fragment pinned to a depth bin
    TrackStore::DetVec dets;
    dets.push_back(makeDet(0, Vector2d(cx + 3.0, -2.3), 0.9, pts));
    dv.setCameraPose(Vector3d(cx, 0, 0.55), camRot());
    dv.process(t, dets, FovPredicate(), PdFunction());
    TrackStore::DetVec dets2;
    dets2.push_back(makeDet(0, Vector2d(cx + 3.0, -2.3), 0.9, std::vector<Vector3d>()));
    gl.process(t, dets2, FovPredicate(), PdFunction());
    if (!dv.tracks().empty()) {
      const Track& tr = dv.tracks()[0];
      dv_mover_ever |= tr.mover;
      if (tr.dv.evaluated) {
        ++n_eval;
        max_ratio = std::max(max_ratio, tr.dv.vote_ratio);
      }
      if (k > 30) min_kf = std::min(min_kf, tr.dv.v_kf);
    }
    if (!gl.tracks().empty()) gl_mover_ever |= gl.tracks()[0].mover;
  }
  char buf[160];
  std::snprintf(buf, sizeof buf, "max vote ratio %.2f over %d evaluations, min KF speed %.2f m/s", max_ratio, n_eval, min_kf);
  report("1a sliding wall fragment is never dynamic (dodt_vote)", !dv_mover_ever && n_eval > 60 && max_ratio < 0.8 && min_kf > 0.35, buf);
  report("1b the same centroid track IS a mover under glrt (the bug being addressed)", gl_mover_ever);
}

// ---- 2. walking person (points move) becomes dynamic after the consistency frames ----
static int firstDynamic(const TrackStoreParams& p, double vy, bool* stays, double* ratio_out) {
  TrackStore s(p);
  int first = -1;
  bool always_after = true;
  for (int k = 0; k < 60; ++k) {
    const double t = 20.0 + k * kDt;
    const double px = 4.6 - 1.2 * (vy == 0.0 ? k * kDt : 0.0), py = vy * k * kDt - 1.0;
    TrackStore::DetVec dets;
    dets.push_back(makeDet(0, Vector2d(px + 0.2, py), 0.9, patch(px, py, 0.5, 0.2, 1.75)));
    s.setCameraPose(Vector3d(0, 0, 0.55), camRot());
    s.process(t, dets, FovPredicate(), PdFunction());
    const Track& tr = s.tracks()[0];
    if (tr.mover && first < 0) first = k;
    if (first >= 0 && !tr.mover) always_after = false;
    if (ratio_out != nullptr && k == 40) *ratio_out = tr.dv.vote_ratio;
  }
  if (stays != nullptr) *stays = always_after;
  return first;
}
static void testWalker() {
  bool stays = false;
  const int f1 = firstDynamic(dvParams(1), 0.0, &stays, nullptr);
  char buf[160];
  std::snprintf(buf, sizeof buf, "first dynamic frame %d (consistency 1), stays dynamic: %d", f1, stays ? 1 : 0);
  report("2a person walking toward the camera becomes dynamic (consistency 1)", f1 >= 1 && f1 <= 5 && stays, buf);
  const int f3 = firstDynamic(dvParams(3), 0.0, &stays, nullptr);
  std::snprintf(buf, sizeof buf, "first dynamic frame %d (consistency 3) vs %d (consistency 1)", f3, f1);
  report("2b consistency 3 delays the first dynamic decision by two frames", f3 == f1 + 2 && stays, buf);
  // lateral crossing at 1.2 m/s: informational (a 0.5 m wide body moves 0.4 m per 5 frames, so most points overlap the old cloud)
  double ratio = -1;
  const int fl = firstDynamic(dvParams(1), 1.2, &stays, &ratio);
  std::printf("INFO  lateral crossing at 1.2 m/s: vote ratio %.2f, first dynamic frame %d (DODT rule; not an assertion)\n", ratio, fl);
}

// ---- 3. FOV skip and the candidate rule at unit level ----
static DvEntry entry(double t, const Vector3d& cam, const std::vector<Vector3d>& pts, const Vector3d& box) {
  DvEntry e;
  e.t = t;
  e.cam_pos = cam;
  e.cam_rot = camRot();
  e.pts = pts;
  e.box = box;
  return e;
}
static void testFovSkip() {
  const DodtVoteParams p;
  report("3a in-FOV / out-of-FOV points (depth, bearing, elevation)",
         dodtInFov(p, Vector3d(0, 0, 0), camRot(), Vector3d(3, 0, 0)) && !dodtInFov(p, Vector3d(0, 0, 0), camRot(), Vector3d(3, 4, 0)) &&
             !dodtInFov(p, Vector3d(0, 0, 0), camRot(), Vector3d(3, 0, 3)) && !dodtInFov(p, Vector3d(0, 0, 0), camRot(), Vector3d(5.5, 0, 0)));
  // two entries, previous cloud at x = 3 (flat patch), current cloud 0.1 m closer (v = 1.5 m/s toward -x over one frame)
  auto build = [&](int n_out) {
    DvHistory h;
    const std::vector<Vector3d> prev = patch(3.0, 0.0, 1.0, 0.3, 1.0);
    std::vector<Vector3d> cur = patch(2.9, 0.0, 1.0, 0.3, 1.0);
    for (int i = 0; i < n_out; ++i) cur.push_back(Vector3d(2.9, 6.0 + 0.05 * i, 0.5));  // outside the earlier FOV (bearing 64 deg)
    h.push_back(entry(0.0, Vector3d(0, 0, 0.55), prev, Vector3d(3.0, 0, 0.9)));
    h.push_front(entry(kDt, Vector3d(0, 0, 0.55), cur, Vector3d(2.9, 0, 0.9)));
    return h;
  };
  const int n_in = static_cast<int>(patch(2.9, 0.0, 1.0, 0.3, 1.0).size());
  DvHistory h0 = build(0), h1 = build(n_in / 3), h2 = build(2 * n_in);
  const DvResult r0 = dodtClassify(h0, p, Vector2d(-1.5, 0));
  const DvResult r1 = dodtClassify(h1, p, Vector2d(-1.5, 0));
  const DvResult r2 = dodtClassify(h2, p, Vector2d(-1.5, 0));
  char buf[200];
  std::snprintf(buf, sizeof buf, "skip %d/%d ratio %.2f; skip %d ratio %.2f cand %d; skip %d ratio %.2f cand %d", r0.n_skip, r0.n_pts, r0.vote_ratio, r1.n_skip, r1.skip_ratio, r1.candidate ? 1 : 0, r2.n_skip, r2.skip_ratio, r2.candidate ? 1 : 0);
  report("3b points outside the earlier FOV are skipped and counted; skipped/used >= 0.5 blocks the candidate",
         r0.candidate && r0.n_skip == 0 && r0.vote_ratio > 0.95 && r1.n_skip == n_in / 3 && r1.candidate && r2.n_skip == 2 * n_in && !r2.candidate, buf);
  // points moving against the box velocity are skipped too
  DvHistory h3 = build(0);
  const DvResult r3 = dodtClassify(h3, p, Vector2d(1.5, 0));  // KF velocity irrelevant for velSim; use a box that moves away instead
  (void)r3;
  DvHistory h4;
  h4.push_back(entry(0.0, Vector3d(0, 0, 0.55), patch(3.0, 0, 1.0, 0.3, 1.0), Vector3d(2.8, 0, 0.9)));  // box moved +x, points moved -x
  h4.push_front(entry(kDt, Vector3d(0, 0, 0.55), patch(2.9, 0, 1.0, 0.3, 1.0), Vector3d(3.0, 0, 0.9)));
  const DvResult r4 = dodtClassify(h4, p, Vector2d(1.5, 0));
  report("3c points moving against the box velocity are skipped, not voted", r4.n_eff == 0 && r4.votes == 0 && !r4.candidate);
}

// ---- 4. consistency rule, force-dynamic rule, short history ----
static void testRules() {
  DodtVoteParams p;
  p.consistency = 3;
  // history of 4 entries with flags: build by hand and classify the newest with moving points
  auto moving = [&](int flags_old) {  // flags_old bit0 = entry1 candidate, bit1 = entry2 candidate
    DvHistory h;
    for (int k = 5; k >= 0; --k) {
      DvEntry e = entry((5 - k) * kDt, Vector3d(0, 0, 0.55), patch(3.0 - 0.1 * (5 - k), 0, 1.0, 0.3, 1.0), Vector3d(3.0 - 0.1 * (5 - k), 0, 0.9));
      h.push_front(e);
    }
    h[1].candidate = (flags_old & 1) != 0;
    h[2].candidate = (flags_old & 2) != 0;
    return h;
  };
  DvHistory ha = moving(3), hb = moving(1), hc = moving(0);
  const DvResult ra = dodtClassify(ha, p, Vector2d(-1.5, 0)), rb = dodtClassify(hb, p, Vector2d(-1.5, 0)), rc = dodtClassify(hc, p, Vector2d(-1.5, 0));
  report("4a dynamic only if the candidate flag held in each of the last 3 entries", ra.candidate && ra.dynamic && rb.candidate && !rb.dynamic && rc.candidate && !rc.dynamic);
  // force dynamic: 31 entries, static points, KF speed 0; 10 of entries 1..30 dynamic -> forced; 9 -> not
  auto longHist = [&](int n_dyn) {
    DvHistory h;
    for (int k = 0; k < 31; ++k) {
      DvEntry e = entry((30 - k) * kDt, Vector3d(0, 0, 0.55), patch(3.0, 0, 1.0, 0.3, 1.0), Vector3d(3.0, 0, 0.9));
      h.push_back(e);
    }
    for (int j = 1; j <= n_dyn; ++j) h[static_cast<std::size_t>(j * 3)].dynamic = true;
    return h;
  };
  const DodtVoteParams pf;  // defaults: force 10 of 30
  DvHistory f10 = longHist(10), f9 = longHist(9);
  const DvResult r10 = dodtClassify(f10, pf, Vector2d(0, 0)), r9 = dodtClassify(f9, pf, Vector2d(0, 0));
  report("4b force-dynamic: >= 10 dynamic entries among the previous 30 keeps a static box dynamic; 9 do not", r10.forced && r10.dynamic && !r9.dynamic && !r9.forced);
  // short history: gap = size - 1; first entry is not evaluated
  DvHistory hs;
  hs.push_front(entry(0.0, Vector3d(0, 0, 0.55), patch(3.0, 0, 1.0, 0.3, 1.0), Vector3d(3.0, 0, 0.9)));
  const DvResult r_first = dodtClassify(hs, pf, Vector2d(-1.0, 0));
  hs.push_front(entry(kDt, Vector3d(0, 0, 0.55), patch(2.9, 0, 1.0, 0.3, 1.0), Vector3d(2.9, 0, 0.9)));
  hs.push_front(entry(2 * kDt, Vector3d(0, 0, 0.55), patch(2.8, 0, 1.0, 0.3, 1.0), Vector3d(2.8, 0, 0.9)));
  const DvResult r_third = dodtClassify(hs, pf, Vector2d(-1.5, 0));
  report("4c short history: first entry not evaluated, then gap = size - 1", !r_first.evaluated && r_third.gap == 2 && r_third.evaluated && r_third.candidate);
}

// ---- 5. coasting: the flag is re-evaluated only on associated frames ----
static void testCoasting() {
  TrackStore s(dvParams());
  for (int k = 0; k < 12; ++k) {
    const double px = 4.6 - 1.2 * k * kDt;
    TrackStore::DetVec dets;
    dets.push_back(makeDet(0, Vector2d(px + 0.2, -1.0), 0.9, patch(px, -1.0, 0.5, 0.2, 1.75)));
    s.setCameraPose(Vector3d(0, 0, 0.55), camRot());
    s.process(30.0 + k * kDt, dets, FovPredicate(), PdFunction());
  }
  const bool was = !s.tracks().empty() && s.tracks()[0].mover;
  bool kept = true;
  int n_coast = 0;
  for (int k = 12; k < 14; ++k) {  // no detection: the track coasts
    TrackStore::DetVec none;
    s.setCameraPose(Vector3d(0, 0, 0.55), camRot());
    s.process(30.0 + k * kDt, none, FovPredicate(), PdFunction());
    if (!s.tracks().empty()) {
      ++n_coast;
      kept = kept && s.tracks()[0].mover;
    }
  }
  report("5 mover flag persists while the track coasts (no associated detection, no re-evaluation)", was && kept && n_coast >= 1);
}

// ---- 6. mover_test = glrt is untouched by the new inputs (points and camera pose are ignored) ----
static void testGlrtUnaffected() {
  TrackStoreParams pa;           // default
  TrackStoreParams pb;
  pb.mover_test = 0;
  pb.dv.consistency = 7;         // dodt parameters have no effect in glrt mode
  TrackStore a(pa), b(pb);
  bool same = true;
  for (int k = 0; k < 60; ++k) {
    const double t = 40.0 + k * kDt;
    TrackStore::DetVec da, db;
    for (int i = 0; i < 3; ++i) {
      const Vector2d z(3.0 + 0.8 * i + (i == 1 ? 0.5 * k * kDt : 0.0), -1.0 + 1.5 * i);
      da.push_back(makeDet(i, z, 0.9, std::vector<Vector3d>()));
      db.push_back(makeDet(i, z, 0.9, patch(3.0, 0.0, 0.5, 0.2, 1.7)));
    }
    b.setCameraPose(Vector3d(0, 0, 0.55), camRot());
    a.process(t, da, FovPredicate(), PdFunction());
    b.process(t, db, FovPredicate(), PdFunction());
    if (a.tracks().size() != b.tracks().size()) {
      same = false;
      break;
    }
    for (std::size_t i = 0; i < a.tracks().size(); ++i) {
      const Track &x = a.tracks()[i], &y = b.tracks()[i];
      same = same && x.id == y.id && x.mover == y.mover && x.on_count == y.on_count && x.off_count == y.off_count &&
             x.r == y.r && x.motion_m == y.motion_m && (x.kf.x - y.kf.x).norm() == 0.0 && (x.kf.P - y.kf.P).norm() == 0.0;
    }
  }
  report("6 glrt mode: identical track states with and without points / camera pose / dodt parameters", same);
}

// ---- 7. member points from a depth image, and cost ----
static void testPointsAndCost() {
  const int W = 640, H = 480;
  std::vector<float> img(static_cast<std::size_t>(W) * H, 0.0f);
  const double fx = 337.2, cx = 320.5, cy = 240.5;
  for (int v = 0; v < H; ++v)
    for (int u = 0; u < W; ++u) img[static_cast<std::size_t>(v) * W + u] = (u >= 200 && u < 300) ? 3.0f : 6.0f;  // a 3 m object column in front of a 6 m wall
  DepthView dv;
  dv.data = img.data();
  dv.width = W;
  dv.height = H;
  dv.stride = W;
  Pinhole cam;
  cam.fx = cam.fy = fx;
  cam.cx = cx;
  cam.cy = cy;
  // camera at z = 0.55 looking along +x; box = columns 190..310 (10 px margin), all rows; slab [2.8, 3.2]; ground cut z >= 0.2
  const std::vector<Vector3d> pts = dodtBoxPoints(dv, cam, camRot(), Vector3d(0, 0, 0.55), 190, 0, 120, H, 2.8, 3.2, 0.2, 2, 0.05);
  bool all_slab = !pts.empty(), all_above = true;
  for (const Vector3d& p : pts) {
    all_slab = all_slab && std::fabs(p.x() - 3.0) < 1e-6;
    all_above = all_above && p.z() >= 0.2 - 1e-9;
  }
  char buf[120];
  std::snprintf(buf, sizeof buf, "%zu points (voxel-averaged)", pts.size());
  report("7a box points: only the slab depth, only above the ground cut, one point per 5 cm voxel", all_slab && all_above && pts.size() > 100 && pts.size() < 2000, buf);
  // cost of one classification at the largest realistic size
  std::vector<Vector3d> a = patch(3.0, 0, 2.0, 0.2, 2.0), b = patch(2.9, 0, 2.0, 0.2, 2.0);
  DvHistory h;
  h.push_back(entry(0.0, Vector3d(0, 0, 0.55), a, Vector3d(3.0, 0, 0.9)));
  h.push_front(entry(kDt, Vector3d(0, 0, 0.55), b, Vector3d(2.9, 0, 0.9)));
  const std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
  const int reps = 20;
  for (int i = 0; i < reps; ++i) {
    DvHistory hh = h;
    dodtClassify(hh, DodtVoteParams(), Vector2d(-1.5, 0));
  }
  const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / reps;
  std::printf("INFO  dodtClassify with %zu x %zu points: %.2f ms\n", b.size(), a.size(), ms);
}

int main() {
  testPointsAndCost();
  testSlidingWall();
  testWalker();
  testFovSkip();
  testRules();
  testCoasting();
  testGlrtUnaffected();
  std::printf(g_fail == 0 ? "ALL PASS\n" : "FAILURES: %d\n", g_fail);
  return g_fail == 0 ? 0 : 1;
}
