// Build: g++ -std=c++14 -O2 -Wall -Wextra -isystem <eigen> -Isrc/umap/include src/umap/test/measurement_model_test.cpp -o /tmp/mm_test
// Standalone tests (no gtest, no ROS) for the measurement covariance with the detection's extent,
// the image-border truncation handling (censored mover test) and the effect on the tracker:
//   1  covariance terms: w^2/12 and t^2/12 in camera axes, rotated into odom, truncation, legacy call
//   2  glrt(): censored samples are ignored
//   3  static 1.2 m box seen from a moving camera with the measured centroid drift: never a mover
//      (the extent-free model of 2026-11-06 is run on the same data for comparison)
//   4  pedestrian crossing at 1.2 m/s: mover latency with / without the extent term
//   5  truncated pedestrian at the FOV border: position kept, no spurious velocity, mover flag held
//      (deployed sigma_a 0.15, 3 s of untruncated detections first so the velocity is determined)
//   6  low-pass width: a truncated detection cannot shrink it
//   7  range-edge censoring (depth cutoff = max_dist, margin one U-map depth bin): geometry, R on the depth axis,
//      a fragment pinned at the edge is censored (never a mover), one bin inside is not (control)
// Exit code != 0 if any test fails.
#include <umap/scot/track_store.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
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

// Camera at (cx, cy, 0.46) looking along odom heading yaw; optical axes x right, y down, z forward.
static Matrix3d opticalRotation(double yaw) {
  Matrix3d R;
  R.col(0) << std::sin(yaw), -std::cos(yaw), 0.0;
  R.col(1) << 0.0, 0.0, -1.0;
  R.col(2) << std::cos(yaw), std::sin(yaw), 0.0;
  return R;
}

struct Cam {
  Vector3d pos;
  double yaw;
};

// Detection of an object whose visible centroid is `c` (odom x, y) with extent w x t, seen from `cam`.
static Detection makeDetection(int id, const Cam& cam, const Vector2d& c, double w, double t, bool truncated,
                               const DepthNoiseParams& noise, bool extent_model) {
  const Matrix3d Rc = opticalRotation(cam.yaw);
  const Vector3d p_odom(c.x(), c.y(), 0.9);
  const Vector3d p_cam = Rc.transpose() * (p_odom - cam.pos);
  Detection d;
  d.id = id;
  d.z = c;
  d.width = w;
  d.height = 1.7;
  d.thickness = t;
  d.z_height = 0.9;
  d.depth = p_cam.z();
  d.truncated_lr = truncated;
  if (extent_model) {
    MeasurementExtent ext;
    ext.width = w;
    ext.thickness = t;
    ext.truncated_lr = truncated;
    d.R = measurementCovariance(p_cam, Rc, noise, ext);
  } else {
    d.R = measurementCovariance(p_cam, Rc, noise);  // extent-free model of 2026-11-06
  }
  return d;
}

static double lerp(double a, double b, double f) { return a + f * (b - a); }

// ---------------------------------------------------------------------------------------------
static void testCovariance() {
  char buf[256];
  DepthNoiseParams p;  // sigma_body 0.10, sigma_trunc 1.0
  const double yaw = 0.0;  // looking along +x: lateral = odom -y, depth = odom +x
  const Matrix3d Rc = opticalRotation(yaw);
  const Vector3d pc(0.0, 0.0, 4.0);
  MeasurementExtent e0;
  const Matrix2d C0 = measurementCovariance(pc, Rc, p);
  const Matrix2d C0b = measurementCovariance(pc, Rc, p, e0);
  report("1a extent-free call == extent call with w = t = 0", (C0 - C0b).cwiseAbs().maxCoeff() < 1e-15);

  MeasurementExtent e;
  e.width = 1.2;
  e.thickness = 0.8;
  const Matrix2d C = measurementCovariance(pc, Rc, p, e);
  const double sl = 4.0 * p.sigma_px / p.fx, sd = p.depth_quad * 16.0;
  const double lat = sl * sl + 0.01 + 1.2 * 1.2 / 12.0;
  const double dep = sd * sd + 0.01 + 0.8 * 0.8 / 12.0;
  std::snprintf(buf, sizeof buf, "var_lat(odom y)=%.5f (expect %.5f, sigma %.3f) var_depth(odom x)=%.5f (expect %.5f) offdiag=%.1e",
                C(1, 1), lat, std::sqrt(C(1, 1)), C(0, 0), dep, std::fabs(C(0, 1)));
  report("1b w^2/12 enters the lateral axis, t^2/12 the depth axis, rotated into odom (1.2 m box: sigma_lat ~ 0.36 m)",
         std::fabs(C(1, 1) - lat) < 1e-12 && std::fabs(C(0, 0) - dep) < 1e-12 && std::fabs(C(0, 1)) < 1e-15, buf);

  MeasurementExtent ped;
  ped.width = 0.4;
  ped.thickness = 0.4;
  const Matrix2d Cp = measurementCovariance(pc, Rc, p, ped);
  std::snprintf(buf, sizeof buf, "pedestrian sigma_lat %.3f m (extent-free %.3f m)", std::sqrt(Cp(1, 1)), std::sqrt(C0(1, 1)));
  report("1c pedestrian (w 0.4 m) changes little: sigma_lat < 0.16 m", std::sqrt(Cp(1, 1)) < 0.16 && std::sqrt(Cp(1, 1)) > std::sqrt(C0(1, 1)), buf);

  MeasurementExtent tr = e;
  tr.truncated_lr = true;
  const Matrix2d Ct = measurementCovariance(pc, Rc, p, tr);
  const double lat_t = sl * sl + p.sigma_trunc * p.sigma_trunc;
  std::snprintf(buf, sizeof buf, "var_lat %.5f (expect %.5f), depth var %.5f (unchanged %.5f)", Ct(1, 1), lat_t, Ct(0, 0), C(0, 0));
  report("1d truncated detection: lateral sigma = sigma_trunc, depth term unchanged", std::fabs(Ct(1, 1) - lat_t) < 1e-12 && std::fabs(Ct(0, 0) - C(0, 0)) < 1e-15, buf);

  // lateral axis follows the view direction: camera looking along +y -> lateral = odom x
  const Matrix2d Cy = measurementCovariance(pc, opticalRotation(M_PI / 2), p, e);
  report("1e covariance rotates with the camera heading (looking along +y: lateral variance in odom x)",
         std::fabs(Cy(0, 0) - lat) < 1e-12 && std::fabs(Cy(1, 1) - dep) < 1e-12);
}

static void testGlrtCensoring() {
  char buf[200];
  const Matrix2d R = Matrix2d::Identity() * 0.01;
  History h, hc;
  std::mt19937 rng(5);
  std::normal_distribution<double> n(0.0, 0.1);
  for (int k = 0; k < 20; ++k) {
    HistSample s;
    s.t = k * 0.07;
    s.R = R;
    s.z = Vector2d(2.0 + n(rng), 1.0 + n(rng));
    h.push_back(s);
    hc.push_back(s);
    if (k >= 12) {  // censored samples that drift away (visible centroid sliding): would fake a velocity
      HistSample c = s;
      c.t = s.t + 0.01;
      c.z = Vector2d(2.0 + 0.4 * (k - 11), 1.0);
      c.censored = true;
      hc.push_back(c);
    }
  }
  const double t_now = 19 * 0.07 + 0.02;
  const GlrtResult a = glrt(h, t_now, 1.5), b = glrt(hc, t_now, 1.5);
  std::snprintf(buf, sizeof buf, "T=%.4f vs %.4f, n=%d vs %d", a.stat, b.stat, a.n, b.n);
  report("2 glrt(): censored samples do not enter the window (statistic and n unchanged)",
         std::fabs(a.stat - b.stat) < 1e-12 && a.n == b.n && b.valid, buf);
}

// ---------------------------------------------------------------------------------------------
// 3. Static 1.2 m box (about 1.0 x 0.8 m footprint) approached at 1.2 m/s. Measured on Arena
//    (arena-scot-20261107-r1-A1, box occ2): detection centroid moved (9.57,9.80) -> (10.12,10.07)
//    in 2.7 s while the detection width went 1.09 -> 1.53 -> 0.64 m (viewpoint change, then
//    truncation at the left image border). Frames at 15 Hz; extra noise 0.03 m.
struct BoxResult {
  int movers = 0;
  double max_speed = 0.0;
};

static BoxResult runBox(bool extent_model, int seeds) {
  BoxResult out;
  const DepthNoiseParams noise;
  const double dt = 1.0 / 15.0, T = 3.3;
  for (int s = 0; s < seeds; ++s) {
    std::mt19937 rng(7000 + s);
    std::normal_distribution<double> n01(0.0, 1.0);
    TrackStore st;
    bool was_mover = false;
    for (int k = 0; k * dt <= T; ++k) {
      const double t = k * dt;
      const Cam cam{Vector3d(14.0, 4.5 + 1.2 * t, 0.46), M_PI / 2};  // heading +y, box on the left
      const double f = std::min(1.0, t / 2.7);
      Vector2d c(lerp(9.57, 10.12, f), lerp(9.80, 10.07, f));
      if (t > 2.7) c += Vector2d(0.25 * (t - 2.7) / 0.6, 0.0);  // truncated frames: visible part shrinks
      c += Vector2d(0.03 * n01(rng), 0.03 * n01(rng));
      const double w = t < 1.35 ? lerp(1.09, 1.53, t / 1.35) : (t < 2.7 ? lerp(1.53, 0.64, (t - 1.35) / 1.35) : 0.64);
      const bool trunc = t > 2.7;
      TrackStore::DetVec d;
      d.push_back(makeDetection(0, cam, c, w, 0.8, trunc, noise, extent_model));
      st.process(10.0 + t, d, FovPredicate());
      if (!st.tracks().empty()) {
        if (st.tracks()[0].mover) was_mover = true;
        out.max_speed = std::max(out.max_speed, st.tracks()[0].kf.x.tail<2>().norm());
      }
    }
    out.movers += was_mover ? 1 : 0;
  }
  return out;
}

static void testStaticBox() {
  char buf[256];
  const int N = 200;
  const BoxResult before = runBox(false, N), after = runBox(true, N);
  std::snprintf(buf, sizeof buf, "extent-free R: %d/%d runs declared a mover (max |v| %.2f m/s); with extent + truncation: %d/%d (max |v| %.2f m/s)",
                before.movers, N, before.max_speed, after.movers, N, after.max_speed);
  report("3 static 1.2 m box with measured centroid drift and truncation is never a mover", after.movers == 0 && before.movers > N / 2, buf);
}

// ---------------------------------------------------------------------------------------------
// 4. Pedestrian crossing at 1.2 m/s (side view, w 0.4 m) at 5 m, camera static, 15 Hz.
//    The centroid error is 0.05 m (std), smaller than either model assumes.
static double firstMoverTime(bool extent_model, int seed) {
  const DepthNoiseParams noise;
  std::mt19937 rng(9000 + seed);
  std::normal_distribution<double> n01(0.0, 1.0);
  const double dt = 1.0 / 15.0;
  const Cam cam{Vector3d(0.0, 0.0, 0.46), M_PI / 2};
  TrackStore st;
  for (int k = 0; k < 60; ++k) {
    const double t = k * dt;
    const Vector2d c(-2.0 + 1.2 * t + 0.05 * n01(rng), 5.0 + 0.05 * n01(rng));
    TrackStore::DetVec d;
    d.push_back(makeDetection(0, cam, c, 0.4, 0.4, false, noise, extent_model));
    st.process(10.0 + t, d, FovPredicate());
    if (!st.tracks().empty() && st.tracks()[0].mover) return t;
  }
  return -1.0;
}

static void testPedestrianLatency() {
  char buf[256];
  const int N = 200;
  double sum_old = 0.0, sum_new = 0.0, worst_diff = 0.0;
  int miss_old = 0, miss_new = 0;
  for (int s = 0; s < N; ++s) {
    const double a = firstMoverTime(false, s), b = firstMoverTime(true, s);
    if (a < 0) ++miss_old; else sum_old += a;
    if (b < 0) ++miss_new; else sum_new += b;
    if (a >= 0 && b >= 0) worst_diff = std::max(worst_diff, b - a);
  }
  const double mo = sum_old / std::max(1, N - miss_old), mn = sum_new / std::max(1, N - miss_new);
  std::snprintf(buf, sizeof buf, "mean first-mover time %.3f s (extent-free) -> %.3f s (extent), +%.3f s mean, worst per-seed +%.3f s (1 frame = 0.067 s); missed %d -> %d of %d",
                mo, mn, mn - mo, worst_diff, miss_old, miss_new, N);
  report("4 pedestrian crossing at 1.2 m/s: mover latency not worse by more than 1 frame", miss_new == 0 && (mn - mo) <= 1.0 / 15.0 + 1e-9, buf);
}

// ---------------------------------------------------------------------------------------------
// 5. Pedestrian standing at the left image border: 3 s fully visible, then 1.5 s cut by the border
//    with the visible centroid sliding 0.4 m inward. Position kept, no velocity, no mover.
//    Second case: a real mover (1.2 m/s along the view axis) keeps its flag through 1 s of truncation.
static void testTruncatedPedestrian() {
  char buf[256];
  const DepthNoiseParams noise;
  const double dt = 1.0 / 15.0;
  const Cam cam{Vector3d(0.0, 0.0, 0.46), M_PI / 2};
  int n_mover = 0, n_lost = 0;
  double max_speed = 0.0, max_shift = 0.0, max_shift_naive = 0.0;
  const int N = 100;
  for (int pass = 0; pass < 2; ++pass) {  // pass 0: with truncation handling, pass 1: flag ignored (reference)
    for (int s = 0; s < N; ++s) {
      std::mt19937 rng(11000 + s);
      std::normal_distribution<double> n01(0.0, 1.0);
      Vector2d p_before(0, 0);
      TrackStoreParams sp;
      sp.sigma_a = 0.15;  // deployed value (config/scot_tracker.yaml); the C++ default 1.0 would let any measurement drag the state
      TrackStore st(sp);
      for (int k = 0; k <= 67; ++k) {
        const double t = k * dt;
        const bool trunc = t >= 3.0;
        Vector2d c(-3.0, 4.0);
        if (trunc) c.x() += 0.4 * std::min(1.0, (t - 3.0) / 1.0);  // visible centroid slides inward
        c += Vector2d(0.03 * n01(rng), 0.03 * n01(rng));
        TrackStore::DetVec d;
        d.push_back(makeDetection(0, cam, c, trunc ? 0.25 : 0.45, 0.4, trunc && pass == 0, noise, true));
        st.process(10.0 + t, d, FovPredicate());
        if (st.tracks().empty()) continue;
        if (k == 44) p_before = st.tracks()[0].kf.x.head<2>();
        if (pass == 0 && k >= 45) {
          max_speed = std::max(max_speed, st.tracks()[0].kf.x.tail<2>().norm());
          if (st.tracks()[0].mover) ++n_mover;
        }
      }
      if (st.tracks().empty()) {
        if (pass == 0) ++n_lost;
        continue;
      }
      const double shift = (st.tracks()[0].kf.x.head<2>() - p_before).norm();
      (pass == 0 ? max_shift : max_shift_naive) = std::max(pass == 0 ? max_shift : max_shift_naive, shift);
    }
  }
  std::snprintf(buf, sizeof buf, "movers %d, tracks lost %d, max |v| %.2f m/s, max position shift %.2f m (flag ignored: %.2f m)", n_mover, n_lost,
                max_speed, max_shift, max_shift_naive);
  // The 0.4 m inward slide of the visible centroid is not followed (shift = coasting of the pre-truncation velocity
  // estimate, whose noise is ~0.1 m/s here, plus a little pull); ignoring the flag follows it (overshoot).
  report("5a truncated static pedestrian: track kept, no mover, |v| < 0.2 m/s, position moves < 0.3 m and < 0.6 x the shift without the flag",
         n_mover == 0 && n_lost == 0 && max_speed < 0.2 && max_shift < 0.3 && max_shift < 0.6 * max_shift_naive, buf);

  int held = 0, total = 0;
  for (int s = 0; s < N; ++s) {
    std::mt19937 rng(12000 + s);
    std::normal_distribution<double> n01(0.0, 1.0);
    TrackStore st;
    bool mover_at_trunc = false, mover_end = false;
    for (int k = 0; k <= 45; ++k) {
      const double t = k * dt;
      const bool trunc = t >= 2.0;
      const Vector2d c(-3.0 + 0.05 * n01(rng), 4.0 + 1.0 * t + 0.05 * n01(rng));  // walking along the view axis
      TrackStore::DetVec d;
      d.push_back(makeDetection(0, cam, c, 0.45, 0.4, trunc, noise, true));
      st.process(10.0 + t, d, FovPredicate());
      if (st.tracks().empty()) continue;
      if (k == 29) mover_at_trunc = st.tracks()[0].mover;
      if (k == 45) mover_end = st.tracks()[0].mover;
    }
    if (mover_at_trunc) {
      ++total;
      if (mover_end) ++held;
    }
  }
  std::snprintf(buf, sizeof buf, "%d of %d movers still movers after 1 s of truncated frames", held, total);
  report("5b a mover stays a mover while its detections are truncated (mover test censored, state held)", total >= N * 9 / 10 && held == total, buf);
}

// ---------------------------------------------------------------------------------------------
static void testWidthLowerBound() {
  TrackStore st;
  const Cam cam{Vector3d(0.0, 0.0, 0.46), M_PI / 2};
  const DepthNoiseParams noise;
  const double dt = 1.0 / 15.0;
  for (int k = 0; k < 10; ++k) {
    TrackStore::DetVec d;
    d.push_back(makeDetection(0, cam, Vector2d(1.0, 4.0), 1.2, 0.8, false, noise, true));
    st.process(1.0 + k * dt, d, FovPredicate());
  }
  const double w0 = st.tracks()[0].width;
  for (int k = 10; k < 20; ++k) {
    TrackStore::DetVec d;
    d.push_back(makeDetection(0, cam, Vector2d(1.0, 4.0), 0.3, 0.8, true, noise, true));
    st.process(1.0 + k * dt, d, FovPredicate());
  }
  const double w1 = st.tracks()[0].width;
  for (int k = 20; k < 30; ++k) {
    TrackStore::DetVec d;
    d.push_back(makeDetection(0, cam, Vector2d(1.0, 4.0), 0.3, 0.8, false, noise, true));
    st.process(1.0 + k * dt, d, FovPredicate());
  }
  const double w2 = st.tracks()[0].width;
  char buf[160];
  std::snprintf(buf, sizeof buf, "width %.3f -> after 10 truncated 0.3 m frames %.3f -> after 10 untruncated %.3f", w0, w1, w2);
  report("6 truncated detections do not shrink the low-pass width (untruncated ones still do)", std::fabs(w1 - w0) < 1e-9 && w2 < w0 - 0.3, buf);
}


// ---------------------------------------------------------------------------------------------
// 7. Range-edge censoring. U-map: max_dist 7.0 m, hist_size 175 -> bin 0.04 m (umap_core.h binWidthM).
static const double kMaxDist = 7.0, kBin = 7.0 / 175.0;

// Detection of a camera-pinned wall fragment: front face at axial depth d_near, thickness t (the 0.4 m prior
// floor), centre half a thickness behind (box_geometry.h), straight ahead. Camera looks along +y.
static Detection makeRangeDetection(int id, const Cam& cam, double d_near, double t, bool apply_flag, const DepthNoiseParams& noise) {
  const Matrix3d Rc = opticalRotation(cam.yaw);
  const Vector3d p_cam(0.0, 0.0, d_near + 0.5 * t);
  const Vector3d p_odom = Rc * p_cam + cam.pos;
  Detection d;
  d.id = id;
  d.z = p_odom.head<2>();
  d.width = 0.5;
  d.height = 1.7;
  d.thickness = t;
  d.z_height = p_odom.z();
  d.depth = p_cam.z();
  d.truncated_range = apply_flag && rangeEdgeTruncated(p_cam, t, kMaxDist, kBin);
  MeasurementExtent ext;
  ext.width = d.width;
  ext.thickness = t;
  ext.truncated_range = d.truncated_range;
  d.R = measurementCovariance(p_cam, Rc, noise, ext);
  return d;
}

static void testRangeEdge() {
  char buf[256];
  const double t = 0.4;
  // 7a geometry: far face = d_near + t (axial). Pinned at max_dist - bin -> censored; one bin further inside -> not.
  // The message values are built as box_geometry.h does: front point scaled along the view ray, thickness along the ray.
  struct Msg { Vector3d p; double tv; };
  auto box = [&](double bearing, double d_near) {
    const double fn = d_near / std::cos(bearing), tv = t * fn / d_near, scale = (fn + 0.5 * tv) / fn;
    Msg m;
    m.p = Vector3d(d_near * std::tan(bearing) * scale, 0.0, d_near * scale);
    m.tv = tv;
    return m;
  };
  const double d_edge = kMaxDist - kBin - t, d_in = kMaxDist - 2 * kBin - t;
  bool e[4];
  int i = 0;
  for (double bearing : {0.0, 30.0 * M_PI / 180.0})
    for (double d_near : {d_edge, d_in}) {
      const Msg m = box(bearing, d_near);
      e[i++] = rangeEdgeTruncated(m.p, m.tv, kMaxDist, kBin);
    }
  std::snprintf(buf, sizeof buf, "on axis: edge %d, 1 bin inside %d; 30 deg bearing: edge %d, 1 bin inside %d", e[0], e[1], e[2], e[3]);
  report("7a far face at max_dist - 1 bin is range-edge truncated, 1 bin further inside is not (on axis and off axis)", e[0] && !e[1] && e[2] && !e[3], buf);

  // 7b R: depth variance of a truncated detection = sd^2 + sigma_trunc^2, lateral unchanged, rotation as for the lateral case
  DepthNoiseParams p;
  const Matrix3d Rc = opticalRotation(0.0);
  const Vector3d pc(0.0, 0.0, 6.8);
  MeasurementExtent ex;
  ex.width = 0.5;
  ex.thickness = 0.4;
  MeasurementExtent er = ex;
  er.truncated_range = true;
  const Matrix2d C = measurementCovariance(pc, Rc, p, ex), Cr = measurementCovariance(pc, Rc, p, er);
  const double sd = p.depth_quad * 6.8 * 6.8;
  const double dep_r = sd * sd + p.sigma_trunc * p.sigma_trunc;
  std::snprintf(buf, sizeof buf, "depth var %.5f (expect %.5f; untruncated %.5f), lateral var %.5f (unchanged %.5f)", Cr(0, 0), dep_r, C(0, 0), Cr(1, 1), C(1, 1));
  report("7b range-edge truncated detection: depth sigma = sigma_trunc, lateral term unchanged", std::fabs(Cr(0, 0) - dep_r) < 1e-12 && std::fabs(Cr(1, 1) - C(1, 1)) < 1e-15, buf);

  // 7c tracker: camera drives +y at 0.6 m/s, a static wall fragment is pinned to the range edge (its measured
  // position moves with the camera). Pinned (far face on max_dist): censored, never a mover. One bin
  // inside the margin (far face max_dist - 2 bins): not censored, the same apparent motion makes it a mover (control: the flag is what removes it).
  const double dt = 1.0 / 15.0;
  const int N = 100;
  int mov_edge = 0, mov_in = 0, mov_off = 0;
  double vmax_edge = 0.0;
  for (int s = 0; s < N; ++s) {
    std::mt19937 rng(9000 + s);
    std::normal_distribution<double> n01(0.0, 1.0);
    for (int variant = 0; variant < 3; ++variant) {
      TrackStore st;
      bool was_mover = false;
      for (int k = 0; k * dt <= 3.0; ++k) {
        const double tt = k * dt;
        const Cam cam{Vector3d(0.0, 0.6 * tt, 0.46), M_PI / 2};
        const double d_near = (variant == 1) ? kMaxDist - 2 * kBin - t : kMaxDist - t;  // far face 2 bins inside the cutoff (1 bin inside the margin) / on the cutoff
        Detection d = makeRangeDetection(0, cam, d_near + 0.01 * n01(rng), t, variant != 2, p);  // variant 2: edge, flag off
        TrackStore::DetVec dv;
        dv.push_back(d);
        st.process(10.0 + tt, dv, FovPredicate());
        if (!st.tracks().empty()) {
          if (st.tracks()[0].mover) was_mover = true;
          if (variant == 0) vmax_edge = std::max(vmax_edge, st.tracks()[0].kf.x.tail<2>().norm());
        }
      }
      (variant == 0 ? mov_edge : variant == 1 ? mov_in : mov_off) += was_mover ? 1 : 0;
    }
  }
  std::snprintf(buf, sizeof buf, "movers of %d runs: pinned at the edge, censored %d (max |v| %.2f m/s); 1 bin inside %d; at the edge with the switch off %d", N, mov_edge, vmax_edge, mov_in, mov_off);
  report("7c camera-pinned fragment at the range edge is censored (never a mover); 1 bin inside and switch-off are not (they become movers)", mov_edge == 0 && mov_in > N / 2 && mov_off > N / 2, buf);
}

int main() {
  testCovariance();
  testGlrtCensoring();
  testStaticBox();
  testPedestrianLatency();
  testTruncatedPedestrian();
  testWidthLowerBound();
  testRangeEdge();
  std::printf(g_fail == 0 ? "ALL PASS\n" : "%d TEST(S) FAILED\n", g_fail);
  return g_fail == 0 ? 0 : 1;
}
