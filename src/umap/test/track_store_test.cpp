// Build: g++ -std=c++14  (also compiles with -std=c++11)
//   g++ -std=c++14 -O2 -Wall -Wextra -isystem /home/tina-pat/.claude/jobs/e4adde1c/tmp/eigen/eigen-3.3.7 -Isrc/umap/include src/umap/test/track_store_test.cpp -o /tmp/track_store_test && /tmp/track_store_test
// Standalone tests for umap/scot/track_store.h (no gtest, no ROS). Exit code != 0 if any test fails.
#include <umap/scot/track_store.h>
#include <umap/scot/visibility.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <vector>

using namespace scot;
using Eigen::Matrix2d;
using Eigen::Matrix4d;
using Eigen::Vector2d;
using Eigen::Vector3d;
using Eigen::Vector4d;

static int g_fail = 0;
static void report(const char* name, bool ok, const char* detail = "") {
  std::printf("%s  %s  %s\n", ok ? "PASS" : "FAIL", name, detail);
  if (!ok) ++g_fail;
}

static Matrix2d isoR(double sigma) { return Matrix2d::Identity() * sigma * sigma; }

static Detection makeDet(int id, const Vector2d& z, const Matrix2d& R) {
  Detection d;
  d.id = id;
  d.z = z;
  d.R = R;
  d.width = 0.5;
  d.height = 1.7;
  d.thickness = 0.4;
  d.z_height = 0.9;
  return d;
}

template <typename Mat>
static Eigen::Matrix<double, Mat::RowsAtCompileTime, 1> sampleZeroMean(const Mat& C, std::mt19937& rng) {
  std::normal_distribution<double> n01(0.0, 1.0);
  const Eigen::LLT<Mat> llt(C);
  Eigen::Matrix<double, Mat::RowsAtCompileTime, 1> w;
  for (int i = 0; i < w.size(); ++i) w(i) = n01(rng);
  return llt.matrixL() * w;
}

static const Track* findTrack(const TrackStore& s, int id) {
  for (const Track& t : s.tracks())
    if (t.id == id) return &t;
  return nullptr;
}

// Track whose position is closest to p (nullptr if none).
static const Track* nearestTrack(const TrackStore& s, const Vector2d& p) {
  const Track* best = nullptr;
  double bd = 1e18;
  for (const Track& t : s.tracks()) {
    const double d = (t.kf.x.head<2>() - p).norm();
    if (d < bd) {
      bd = d;
      best = &t;
    }
  }
  return best;
}

// 1. One CV target with white-noise-acceleration truth (same sigma_a as the filter) and noisy
//    detections: confirmed, and the ensemble-mean NEES of the published state is within the
//    3-sigma chi^2 bound (4 dof for the full state, 2 dof for the position block).
static void testSingleTargetNees() {
  const int kRuns = 300, kFrames = 60;
  const double dt = 0.1, sa = 1.0, sig = 0.15, t0 = 50.0;
  const int checkpoints[3] = {10, 30, 59};
  double sum4[3] = {0, 0, 0}, sum2[3] = {0, 0, 0};
  int n_ok[3] = {0, 0, 0};
  int confirmed_runs = 0;
  for (int run = 0; run < kRuns; ++run) {
    std::mt19937 rng(1000 + run);
    std::normal_distribution<double> n01(0.0, 1.0);
    TrackStoreParams p;
    p.sigma_a = sa;
    TrackStore store(p);
    Vector4d truth;
    truth << 2.0, 1.0, n01(rng) * p.sigma_v0, n01(rng) * p.sigma_v0;
    const Matrix2d R = isoR(sig);
    for (int k = 0; k < kFrames; ++k) {
      if (k > 0) truth = transition(dt) * truth + sampleZeroMean(processNoise(dt, sa), rng);
      const Vector2d z = truth.head<2>() + sampleZeroMean(R, rng);
      TrackStore::DetVec dets;
      dets.push_back(makeDet(0, z, R));
      store.process(t0 + k * dt, dets, FovPredicate());
      for (int c = 0; c < 3; ++c) {
        if (k != checkpoints[c]) continue;
        // A true measurement falls outside the 0.997 gate in 0.3 % of the frames, so the id of
        // the track can legitimately change; score the track nearest to the truth.
        const Track* t = nearestTrack(store, truth.head<2>());
        if (!t) continue;
        const Vector4d e = truth - t->kf.x;
        sum4[c] += e.dot(Matrix4d(t->kf.P).ldlt().solve(e));
        const Vector2d ep = e.head<2>();
        sum2[c] += ep.dot(Matrix2d(t->kf.P.topLeftCorner<2, 2>()).ldlt().solve(ep));
        ++n_ok[c];
      }
    }
    const Track* t = nearestTrack(store, truth.head<2>());
    if (t && t->confirmed) ++confirmed_runs;
  }
  char buf[200];
  std::snprintf(buf, sizeof buf, "confirmed %d/%d", confirmed_runs, kRuns);
  report("single target confirmed", confirmed_runs == kRuns, buf);
  for (int c = 0; c < 3; ++c) {
    const double N = n_ok[c];
    const double m4 = sum4[c] / N, m2 = sum2[c] / N;
    const double b4 = 3.0 * std::sqrt(8.0 / N), b2 = 3.0 * std::sqrt(4.0 / N);
    const bool ok = N == kRuns && std::fabs(m4 - 4.0) < b4 && std::fabs(m2 - 2.0) < b2;
    std::snprintf(buf, sizeof buf, "frame %d: mean NEES4=%.3f (4+-%.2f) NEES2=%.3f (2+-%.2f) n=%d", checkpoints[c],
                  m4, b4, m2, b2, static_cast<int>(N));
    report("single target NEES within chi2 bounds", ok, buf);
  }
}

// 2. Occlusion / out of FOV for 2 s (20 frames at 10 Hz).
//    mode 0: inside the FOV but occluded (visibility P_D = p_d_occluded = 0.05): existence is kept;
//    mode 1: outside the FOV (P_D = 0): existence only decays with p_survive;
//    mode 2: inside the FOV, nothing occludes (P_D = 0.9): a missed visible target is deleted
//            (D1 semantic change: the occlusion exemption now comes from the visibility P_D).
//    In modes 0 and 1 the state equals a reference filter that predicts once over the gap.
static void testOcclusion() {
  const double dt = 0.1, t0 = 123.4, sig = 0.15, p_occ = 0.05;
  const Matrix2d R = isoR(sig);
  std::mt19937 rng(7);
  auto truthPos = [](double t) { return Vector2d(-1.0 + 0.8 * t, 0.5 * t); };
  std::vector<Vector2d> zs;
  for (int k = 0; k <= 60; ++k) zs.push_back(truthPos(k * dt) + sampleZeroMean(R, rng));
  const int gap0 = 30, gap1 = 50;  // gap = frames 30..49

  for (int mode = 0; mode < 3; ++mode) {
    TrackStoreParams p;
    TrackStore store(p);
    CVState ref;
    double r_before = 0.0, r_gap_end = 0.0;
    bool alive_in_gap = true, coasting_ok = true;
    int id0 = -1;
    for (int k = 0; k <= 60; ++k) {
      const bool detect = (k < gap0) || (k >= gap1);
      TrackStore::DetVec dets;
      if (detect) dets.push_back(makeDet(k, zs[static_cast<std::size_t>(k)], R));
      const bool gap = (k >= gap0 && k < gap1);
      FovPredicate fov = [&](const Vector2d&) { return !(mode == 1 && gap); };
      PdFunction pdf;
      if (mode == 0) pdf = [&](const Track&, const Vector2d&) { return gap ? p_occ : p.p_d; };
      store.process(t0 + k * dt, dets, fov, pdf);
      if (detect) {
        if (k == 0) ref = initState(zs[0], R, t0, p.sigma_v0);
        else {
          predictTo(ref, t0 + k * dt, p.sigma_a);
          update(ref, zs[static_cast<std::size_t>(k)], R);
        }
      }
      if (k == 0) id0 = store.tracks().empty() ? -1 : store.tracks()[0].id;
      if (k == gap0 - 1) r_before = store.tracks().empty() ? 0.0 : store.tracks()[0].r;
      if (gap && mode != 2) {
        const Track* t = findTrack(store, id0);
        if (!t) alive_in_gap = false;
        else if (t->status != Track::COASTING) coasting_ok = false;
        if (k == gap1 - 1 && t) r_gap_end = t->r;
      }
    }
    const Track* t = findTrack(store, id0);
    char buf[200];
    std::snprintf(buf, sizeof buf, "mode=%d r_before=%.6f r_gap_end=%.4f", mode, r_before, r_gap_end);
    if (mode == 2) {
      report("visible missed target (P_D 0.9) is deleted during the gap", t == nullptr && r_gap_end == 0.0, buf);
      continue;
    }
    const bool single = store.tracks().size() == 1 && t != nullptr;
    report(mode == 0 ? "occluded 2 s (P_D 0.05): survives, same id, single track"
                     : "outside FOV 2 s: survives, same id, single track",
           single && alive_in_gap && coasting_ok, buf);
    if (mode == 0) report("occluded 2 s: existence kept > 0.9", r_gap_end > 0.9 && r_gap_end <= r_before, buf);
    else report("outside FOV 2 s: existence = p_survive^2 s", std::fabs(r_gap_end / r_before - std::pow(p.p_survive, 2.0)) < 5e-3, buf);
    if (t) {
      const double ex = (t->kf.x - ref.x).cwiseAbs().maxCoeff();
      const double eP = (t->kf.P - ref.P).cwiseAbs().maxCoeff();
      std::snprintf(buf, sizeof buf, "mode=%d max|dx|=%.2e max|dP|=%.2e", mode, ex, eP);
      report("no double prediction: state equals single-predict reference", ex < 1e-9 && eP < 1e-9, buf);
    } else {
      report("no double prediction: state equals single-predict reference", false, "track lost");
    }
  }
}

// 3. Two targets passing with 0.6 m lateral offset: ambiguity near the crossing, none far away,
//    IDs preserved. Detections are noise-free for the exact checks (sigma 0.3 m so that a 0.6 m
//    offset is two sigma); noisy runs with a realistic sigma check the IDs only.
struct CrossResult {
  double max_amb_near, max_amb_far;
  bool ids_ok, always_two;
};
static CrossResult runCrossing(double sig, bool noisy, unsigned seed) {
  const double dt = 0.1, t0 = 10.0, v = 1.0, off = 0.3;
  const int frames = 61;
  const Matrix2d R = isoR(sig);
  std::mt19937 rng(seed);
  TrackStoreParams p;
  TrackStore store(p);
  CrossResult res = {0.0, 0.0, true, true};
  for (int k = 0; k < frames; ++k) {
    const double t = k * dt;
    Vector2d a(-3.0 + v * t, off), b(3.0 - v * t, -off);
    if (noisy) {
      a += sampleZeroMean(R, rng);
      b += sampleZeroMean(R, rng);
    }
    TrackStore::DetVec dets;
    dets.push_back(makeDet(0, a, R));
    dets.push_back(makeDet(1, b, R));
    store.process(t0 + t, dets, FovPredicate());
    if (k >= 5 && store.tracks().size() != 2) res.always_two = false;
    double amb = 0.0;
    for (const Track& tr : store.tracks()) amb = std::max(amb, tr.ambiguity_mass);
    if (k >= 5 && std::fabs(t - 3.0) <= 0.3) res.max_amb_near = std::max(res.max_amb_near, amb);
    if (k >= 5 && (t < 1.5 || t > 5.3)) res.max_amb_far = std::max(res.max_amb_far, amb);
  }
  // id 0 started at the left and must end at the right (x ~ +3), id 1 the opposite
  const Track* ta = findTrack(store, 0);
  const Track* tb = findTrack(store, 1);
  if (!ta || !tb || ta->kf.x(0) < 2.0 || tb->kf.x(0) > -2.0) res.ids_ok = false;
  return res;
}

static void testCrossing() {
  char buf[200];
  const CrossResult c = runCrossing(0.30, false, 1);
  std::snprintf(buf, sizeof buf, "near=%.4f far=%.5f", c.max_amb_near, c.max_amb_far);
  report("crossing 0.6 m: ambiguity_mass > 0.05 near the crossing", c.max_amb_near > 0.05, buf);
  report("crossing 0.6 m: ambiguity_mass < 0.01 far from it (after the episode closed)", c.max_amb_far < 0.01, buf);
  report("crossing 0.6 m: IDs preserved, two tracks throughout", c.ids_ok && c.always_two);
  int bad = 0;
  double worst_far = 0.0;
  for (unsigned seed = 0; seed < 30; ++seed) {
    const CrossResult r = runCrossing(0.10, true, 100 + seed);
    if (!r.ids_ok || !r.always_two) ++bad;
    worst_far = std::max(worst_far, r.max_amb_far);
  }
  std::snprintf(buf, sizeof buf, "bad=%d/30 worst far ambiguity=%.5f", bad, worst_far);
  report("crossing 0.6 m, noisy sigma=0.1: IDs preserved in all seeds", bad == 0, buf);
}

// 4. Static detections never become a mover; a 0.3 m/s walker does within 1 s (v1 pair_crossing).
static void testMotionSignificance() {
  const double dt = 0.1, sig = 0.04;
  const Matrix2d R = isoR(sig);
  char buf[200];
  int static_movers = 0;
  for (unsigned seed = 0; seed < 40; ++seed) {
    std::mt19937 rng(500 + seed);
    TrackStore store;
    for (int k = 0; k < 150; ++k) {
      TrackStore::DetVec dets;
      dets.push_back(makeDet(0, Vector2d(2.0, 1.0) + sampleZeroMean(R, rng), R));
      store.process(5.0 + k * dt, dets, FovPredicate());
      for (const Track& t : store.tracks())
        if (t.mover) {
          ++static_movers;
          k = 1000;
          break;
        }
    }
  }
  std::snprintf(buf, sizeof buf, "static movers %d/40 (15 s each)", static_movers);
  report("static detection never becomes a mover", static_movers == 0, buf);

  int slow_fail = 0, worst = 0;
  for (unsigned seed = 0; seed < 40; ++seed) {
    std::mt19937 rng(900 + seed);
    TrackStore store;
    int first = -1;
    for (int k = 0; k < 40 && first < 0; ++k) {
      TrackStore::DetVec dets;
      dets.push_back(makeDet(0, Vector2d(2.0 + 0.3 * k * dt, 1.0) + sampleZeroMean(R, rng), R));
      store.process(5.0 + k * dt, dets, FovPredicate());
      if (!store.tracks().empty() && store.tracks()[0].mover) first = k;
    }
    if (first < 0 || first > 15) ++slow_fail;  // frame 15 = 1.5 s after the first detection
    worst = std::max(worst, first);
  }
  std::snprintf(buf, sizeof buf, "sigma=%.2f m: %d/40 seeds later than 1.5 s (worst frame %d)", sig, slow_fail, worst);
  report("0.3 m/s walker becomes a mover within 1.5 s (GLRT, min span 0.5 s + t_on 0.3 s)", slow_fail == 0, buf);

  // Realistic centroid noise (sigma 0.12 m): not detectable in 1 s by any estimator
  // (slope std ~0.13 m/s); require the mover flag within 3 s.
  int late = 0;
  const Matrix2d R2 = isoR(0.12);
  for (unsigned seed = 0; seed < 40; ++seed) {
    std::mt19937 rng(1300 + seed);
    TrackStore store;
    int first = -1;
    for (int k = 0; k < 60 && first < 0; ++k) {
      TrackStore::DetVec dets;
      dets.push_back(makeDet(0, Vector2d(2.0 + 0.3 * k * dt, 1.0) + sampleZeroMean(R2, rng), R2));
      store.process(5.0 + k * dt, dets, FovPredicate());
      if (!store.tracks().empty() && store.tracks()[0].mover) first = k;
    }
    if (first < 0 || first > 30) ++late;
  }
  std::snprintf(buf, sizeof buf, "sigma=0.12 m: %d/40 seeds later than 3.0 s", late);
  report("0.3 m/s walker with realistic noise is a mover within 3 s", late == 0, buf);
}

// 5. A mover stays a mover while coasting (occluded: P_D 0.05); hysteresis does not drop it on misses.
static void testMoverCoasting() {
  const double dt = 0.1;
  const Matrix2d R = isoR(0.05);
  std::mt19937 rng(77);
  TrackStore store;
  for (int k = 0; k < 40; ++k) {
    TrackStore::DetVec dets;
    dets.push_back(makeDet(0, Vector2d(1.0 * k * dt, 0.0) + sampleZeroMean(R, rng), R));
    store.process(k * dt, dets, FovPredicate());
  }
  const bool mover_before = !store.tracks().empty() && store.tracks()[0].mover;
  bool stayed = true;
  for (int k = 40; k < 48; ++k) {
    store.process(k * dt, TrackStore::DetVec(), FovPredicate(), [](const Track&, const Vector2d&) { return 0.05; });
    if (store.tracks().empty() || !store.tracks()[0].mover || store.tracks()[0].status != Track::COASTING) stayed = false;
  }
  report("mover stays a mover while coasting", mover_before && stayed);
}

// 6. NaN / inf detections are rejected and never reach the KF.
static void testNonFinite() {
  const double nan = std::numeric_limits<double>::quiet_NaN(), inf = std::numeric_limits<double>::infinity();
  const Matrix2d R = isoR(0.1);
  TrackStore store;
  TrackStore::DetVec d0;
  d0.push_back(makeDet(0, Vector2d(1.0, 1.0), R));
  store.process(1.0, d0, FovPredicate());

  TrackStore::DetVec bad;
  bad.push_back(makeDet(1, Vector2d(nan, 1.0), R));
  bad.push_back(makeDet(2, Vector2d(1.0, inf), R));
  Detection d3 = makeDet(3, Vector2d(1.0, 1.0), R);
  d3.R(0, 0) = nan;
  bad.push_back(d3);
  Detection d4 = makeDet(4, Vector2d(1.0, 1.0), R);
  d4.width = inf;
  bad.push_back(d4);
  Detection d5 = makeDet(5, Vector2d(1.0, 1.0), R);
  d5.R = Matrix2d::Zero();  // non-physical covariance
  bad.push_back(d5);
  bad.push_back(makeDet(6, Vector2d(1.02, 1.01), R));  // the one good detection
  store.process(1.1, bad, FovPredicate());
  bool finite = true;
  for (const Track& t : store.tracks()) finite = finite && isFinite(t.kf);
  char buf[120];
  std::snprintf(buf, sizeof buf, "rejected=%d tracks=%zu", store.stats().n_rejected, store.tracks().size());
  report("non-finite / non-physical detections rejected, one track, finite state",
         store.stats().n_rejected == 5 && store.tracks().size() == 1 && finite &&
             store.tracks()[0].hits == 2,
         buf);

  const Vector4d x_before = store.tracks()[0].kf.x;
  const bool accepted = store.process(nan, d0, FovPredicate());
  const bool old_accepted = store.process(0.5, d0, FovPredicate());
  report("NaN or out-of-order stamp ignored, state untouched",
         !accepted && !old_accepted && store.tracks()[0].kf.x == x_before);

  TrackStore::DetVec only_bad;
  only_bad.push_back(makeDet(7, Vector2d(nan, nan), R));
  store.process(1.2, only_bad, FovPredicate());
  bool finite2 = true;
  for (const Track& t : store.tracks()) finite2 = finite2 && isFinite(t.kf);
  report("frame with only NaN detections: no birth, state finite", store.stats().n_births == 0 && finite2);
}


// =================================================================================================
// D2 tests
// =================================================================================================
typedef Eigen::VectorXf VX;

// Two persons (ids 0 = starts left, 1 = starts right) approaching along x with lateral offset
// +-off. Variant A: both continue through. Variant B ("turn back", decel limit 2 m/s^2): speed
// 1 -> -1 over 1 s centred at t = 3, turning point x = 0, so they bounce instead of passing.
// Detection id = person id.
static void pairPositions(bool turn_back, double t, double* xl, double* xr) {
  if (!turn_back) {
    *xl = -3.0 + t;
    *xr = 3.0 - t;
    return;
  }
  double s;  // integral of the speed profile
  if (t <= 2.5) s = t;
  else if (t <= 3.5) s = 2.5 + (t - 2.5) - (t - 2.5) * (t - 2.5);
  else s = 2.5 - (t - 3.5);
  *xl = -2.75 + s;
  *xr = -*xl;
}

static VX personEmbedding(int person, std::mt19937& rng, double noise = 0.05, double cos_diff = 0.5) {
  std::normal_distribution<double> n01(0.0, 1.0);
  VX e = VX::Zero(16);
  e(0) = person == 0 ? 1.0f : static_cast<float>(cos_diff);
  if (person == 1) e(1) = static_cast<float>(std::sqrt(1.0 - cos_diff * cos_diff));
  for (int i = 0; i < 16; ++i) e(i) += static_cast<float>(noise * n01(rng));
  return e;
}

static TrackStoreParams appParams() {
  TrackStoreParams p;
  p.app.mu_same = 0.97;
  p.app.sd_same = 0.02;
  p.app.mu_diff = 0.5;
  p.app.sd_diff = 0.1;
  return p;
}

struct PairCfg {
  bool turn_back = false;
  double sigma = 0.3, offset = 0.3, t_end = 6.0;
  unsigned seed = 1;
  bool app = false;
  int delay = 1;          // frames between a frame and its appearance results
  std::string log_path;
};
struct PairOut {
  bool opened = false, closed_end = false, id_ok = false;
  int max_modes = 1, max_members = 0, n_open = 0, n_closed = 0;
  double max_amb_far = 0.0;
};

static PairOut runPair(const PairCfg& c) {
  std::mt19937 rng(c.seed);
  std::normal_distribution<double> n01(0.0, 1.0);
  const Matrix2d R = isoR(c.sigma);
  TrackStoreParams p = appParams();
  p.episode_log_path = c.log_path;
  TrackStore st(p);
  PairOut o;
  const double dt = 0.1, t0 = 10.0;
  const int F = static_cast<int>(c.t_end / dt) + 1;
  std::vector<std::vector<std::pair<int, VX> > > pend(static_cast<std::size_t>(F));
  double xl_end = 0.0;
  for (int k = 0; k < F; ++k) {
    const double t = k * dt;
    double xl, xr;
    pairPositions(c.turn_back, t, &xl, &xr);
    xl_end = xl;
    TrackStore::DetVec d;
    d.push_back(makeDet(0, Vector2d(xl + c.sigma * n01(rng), c.offset + c.sigma * n01(rng)), R));
    d.push_back(makeDet(1, Vector2d(xr + c.sigma * n01(rng), -c.offset + c.sigma * n01(rng)), R));
    st.process(t0 + t, d, FovPredicate());
    o.n_open += st.stats().n_episodes_opened;
    o.n_closed += st.stats().n_episodes_closed;
    if (!st.episodes().empty()) o.opened = true;
    for (const Episode& E : st.episodes()) o.max_members = std::max<int>(o.max_members, static_cast<int>(E.members.size()));
    for (const Track& tr : st.tracks()) o.max_modes = std::max<int>(o.max_modes, static_cast<int>(tr.modes.size()));
    if (c.app) {
      pend[static_cast<std::size_t>(k)].push_back(std::make_pair(0, personEmbedding(0, rng)));
      pend[static_cast<std::size_t>(k)].push_back(std::make_pair(1, personEmbedding(1, rng)));
      const int kk = k - c.delay;
      if (kk >= 0)
        for (std::size_t q = 0; q < pend[static_cast<std::size_t>(kk)].size(); ++q)
          st.addAppearance(t0 + kk * dt, pend[static_cast<std::size_t>(kk)][q].first, pend[static_cast<std::size_t>(kk)][q].second, true);
    }
  }
  o.closed_end = true;  // no open episode that still contains both persons
  for (const Episode& E : st.episodes()) o.closed_end = o.closed_end && E.members.size() < 2;
  const Track* t0p = findTrack(st, 0);
  o.id_ok = t0p != nullptr && std::fabs(t0p->kf.x(0) - xl_end) < 1.0;
  return o;
}

// A6(1) + A5b: a crossing whose geometry is ambiguous (sigma 0.3 m vs 0.6 m lateral offset):
// an episode opens, >= 2 modes are published, it closes after the tracks separate with the right
// identity; the CSV log has the shared format.
static void testEpisodeCrossing() {
  char buf[240];
  int opened = 0, multi = 0, closed = 0, ok = 0, single_epi = 0;
  const int N = 40;
  for (int s = 0; s < N; ++s) {
    PairCfg c;
    c.seed = 300 + s;
    c.t_end = 8.0;
    const PairOut o = runPair(c);
    opened += o.opened;
    multi += o.max_modes >= 2;
    closed += o.closed_end;
    ok += o.id_ok;
    single_epi += (o.max_members == 2);
  }
  std::snprintf(buf, sizeof buf, "opened %d/%d, >=2 modes %d/%d, closed by 8 s %d/%d, id correct %d/%d", opened, N, multi, N,
                closed, N, ok, N);
  report("ambiguous crossing: episode opens, >= 2 modes published", opened == N && multi == N, buf);
  report("ambiguous crossing: episode closes after separation, identity correct", closed >= N * 95 / 100 && ok >= N * 95 / 100, buf);

  // CSV log
  const std::string path = "/tmp/scot_episode_log_test.csv";
  std::remove(path.c_str());
  PairCfg c;
  c.seed = 5;
  c.t_end = 8.0;
  c.log_path = path;
  runPair(c);
  std::ifstream in(path.c_str());
  std::string line;
  bool header = false, has_open = false, has_close = false, cols_ok = true;
  int rows = 0;
  double wsum_dev = 0.0;
  std::map<std::string, double> wsum;  // "t|episode|track" -> sum of branch weights
  while (std::getline(in, line)) {
    if (line.rfind("t,episode_id,branch_idx,weight,track_id,det_id,event,note", 0) == 0) {
      header = true;
      continue;
    }
    std::vector<std::string> f;
    std::stringstream ss(line);
    std::string tok;
    while (std::getline(ss, tok, ',')) f.push_back(tok);
    if (line.empty() || f.size() < 7) {
      cols_ok = false;
      continue;
    }
    if (f[6] == "episode_open") has_open = true;
    else if (f[6] == "episode_close") has_close = true;
    else if (f[6] == "row") {
      ++rows;
      wsum[f[0] + "|" + f[1] + "|" + f[4]] += std::atof(f[3].c_str());
    }
  }
  for (std::map<std::string, double>::const_iterator it = wsum.begin(); it != wsum.end(); ++it)
    wsum_dev = std::max(wsum_dev, std::fabs(it->second - 1.0));
  std::snprintf(buf, sizeof buf, "rows=%d max|sum w - 1|=%.1e", rows, wsum_dev);
  report("episode CSV log: header, open/close events, per-branch rows with weights summing to 1",
         header && has_open && has_close && cols_ok && rows > 10 && wsum_dev < 1e-6, buf);
}

// A6(2): mirrored A (continue) / B (turn back) crossings; the top branch after closing has the
// true identity in both. sigma 0.2 m, lateral offset +-0.3 m.
static void testMirroredAB() {
  char buf[200];
  const int N = 60;
  int okA = 0, okB = 0, closedA = 0, closedB = 0;
  for (int s = 0; s < N; ++s) {
    PairCfg c;
    c.sigma = 0.2;
    c.seed = 700 + s;
    c.t_end = 8.0;
    PairOut a = runPair(c);
    c.turn_back = true;
    PairOut b = runPair(c);
    okA += a.id_ok;
    okB += b.id_ok;
    closedA += a.closed_end;
    closedB += b.closed_end;
  }
  std::snprintf(buf, sizeof buf, "A: id ok %d/%d closed %d/%d | B: id ok %d/%d closed %d/%d", okA, N, closedA, N, okB, N, closedB, N);
  report("mirrored A/B crossing (sigma 0.2, offset 0.3): identity of the committed top branch", okA >= N * 95 / 100 && okB >= N * 85 / 100 &&
         closedA >= N * 95 / 100 && closedB >= N * 95 / 100, buf);
}

// Weight of the branches in which every member's last logged detection equals its person id.
static double truthWeight(const Episode& E) {
  double w = 0.0;
  for (std::size_t b = 0; b < E.branches.size(); ++b) {
    bool ok = true;
    for (std::size_t m = 0; m < E.members.size(); ++m) {
      int last = -2;
      for (std::size_t q = 0; q < E.branches[b].log.size(); ++q)
        if (E.branches[b].log[q].track_id == E.members[m]) last = E.branches[b].log[q].det_id;
      if (last != E.members[m]) ok = false;
    }
    if (ok) w += E.branches[b].w;
  }
  return w;
}

// A6(3): delayed appearance evidence. (a) mechanism: strong LLR flips the branch weights toward the
// truth; invalid / duplicate results change nothing. (b) statistics: B (turn back) with 0.05 m
// lateral offset is not decidable from geometry; appearance with a delay of 0..5 frames.
static void testDelayedAppearance() {
  char buf[240];
  // (a) crossing A with sigma 0.3, offset 0.3; galleries from frames 0..3; episode open around k = 29
  {
    std::mt19937 rng(11);
    std::normal_distribution<double> n01(0.0, 1.0);
    const Matrix2d R = isoR(0.3);
    TrackStore st(appParams());
    const double dt = 0.1, t0 = 10.0;
    int k_open = -1;
    for (int k = 0; k < 40; ++k) {
      const double t = k * dt;
      TrackStore::DetVec d;
      d.push_back(makeDet(0, Vector2d(-3.0 + t + 0.3 * n01(rng), 0.3 + 0.3 * n01(rng)), R));
      d.push_back(makeDet(1, Vector2d(3.0 - t + 0.3 * n01(rng), -0.3 + 0.3 * n01(rng)), R));
      st.process(t0 + t, d, FovPredicate());
      if (k <= 3) {
        st.addAppearance(t0 + t, 0, personEmbedding(0, rng), true);
        st.addAppearance(t0 + t, 1, personEmbedding(1, rng), true);
      }
      if (k_open < 0 && !st.episodes().empty() && st.episodes()[0].top_w() < 0.97) {
        // need a retained branch that crossed the identities: track 0 -> det 1 and track 1 -> det 0
        for (std::size_t b = 1; b < st.episodes()[0].branches.size(); ++b) {
          int l0 = -2, l1 = -2;
          const std::vector<LogEntry>& lg = st.episodes()[0].branches[b].log;
          for (std::size_t q = 0; q < lg.size(); ++q) {
            if (lg[q].track_id == 0) l0 = lg[q].det_id;
            if (lg[q].track_id == 1) l1 = lg[q].det_id;
          }
          if (l0 == 1 && l1 == 0 && st.episodes()[0].branches[b].w > 0.01) k_open = k;
        }
        if (k_open >= 0) break;
      }
    }
    if (k_open < 0) {
      report("delayed appearance: episode open with a minority branch", false, "no episode");
    } else {
      const double t_k = t0 + k_open * dt;
      const Episode E0 = st.episodes()[0];
      const double tw_before = truthWeight(E0);
      // the det/embedding mapping is crossed: det 0 looks like person 1 and vice versa -> truth = swap branch
      std::vector<double> before;
      for (std::size_t b = 0; b < E0.branches.size(); ++b) before.push_back(E0.branches[b].w);
      st.addAppearance(t_k, 0, personEmbedding(1, rng), true);
      st.addAppearance(t_k, 1, personEmbedding(0, rng), true);
      const Episode& E1 = st.episodes()[0];
      // top branch must now give track 0 -> det 1 and track 1 -> det 0
      int last0 = -2, last1 = -2;
      for (std::size_t q = 0; q < E1.branches[0].log.size(); ++q) {
        if (E1.branches[0].log[q].track_id == 0) last0 = E1.branches[0].log[q].det_id;
        if (E1.branches[0].log[q].track_id == 1) last1 = E1.branches[0].log[q].det_id;
      }
      const double w_top = E1.branches[0].w;
      std::snprintf(buf, sizeof buf, "frame %d: truth(identity)-weight before %.3f; after crossed evidence top branch = (%d,%d) w=%.3f", k_open,
                    tw_before, last0, last1, w_top);
      report("delayed appearance: strong LLR flips the branch weights toward the evidence", last0 == 1 && last1 == 0 && w_top > 0.95, buf);
      // duplicates and invalid results change nothing
      st.addAppearance(t_k, 0, personEmbedding(1, rng), true);
      st.addAppearance(t_k, 1, VX::Zero(16), true);
      st.addAppearance(t_k, 1, personEmbedding(0, rng), false);
      report("delayed appearance: duplicate / zero / invalid results are ignored", std::fabs(st.episodes()[0].branches[0].w - w_top) < 1e-12 &&
             st.appearanceInvalidCount() >= 2);
    }
  }
  // (b) statistics over seeds
  const int N = 100;
  int ok_none = 0, ok_d[4] = {0, 0, 0, 0};
  const int delays[4] = {0, 1, 3, 5};
  for (int s = 0; s < N; ++s) {
    PairCfg c;
    c.turn_back = true;
    c.offset = 0.05;
    c.seed = 100 + s;
    ok_none += runPair(c).id_ok;
    c.app = true;
    for (int q = 0; q < 4; ++q) {
      c.delay = delays[q];
      ok_d[q] += runPair(c).id_ok;
    }
  }
  std::snprintf(buf, sizeof buf, "B turn-back, offset 0.05 m: id ok without appearance %d%%; with results delayed by 0/1/3/5 frames (0.1 s each): %d/%d/%d/%d%%",
                100 * ok_none / N, 100 * ok_d[0] / N, 100 * ok_d[1] / N, 100 * ok_d[2] / N, 100 * ok_d[3] / N);
  report("delayed appearance: resolves what geometry cannot (dose: the earlier the better)",
         ok_none <= 15 && ok_d[1] >= 85 && ok_d[0] >= ok_d[1] && ok_d[1] > ok_d[2] && ok_d[2] > ok_none, buf);
}

// A5: in-frame result (stamp not yet processed) enters the association cost as -LLR; a result with
// no use never breaks anything; the appearance margin is filled.
static void testInFrameAppearance() {
  char buf[200];
  std::mt19937 rng(3);
  const Matrix2d R = isoR(0.3);
  TrackStore st(appParams());
  const double dt = 0.1, t0 = 50.0;
  // two static persons close together, galleries from every frame
  for (int k = 0; k < 20; ++k) {
    TrackStore::DetVec d;
    d.push_back(makeDet(0, Vector2d(-0.15, 0.0), R));
    d.push_back(makeDet(1, Vector2d(0.15, 0.0), R));
    st.process(t0 + k * dt, d, FovPredicate());
    st.addAppearance(t0 + k * dt, 0, personEmbedding(0, rng), true);
    st.addAppearance(t0 + k * dt, 1, personEmbedding(1, rng), true);
  }
  const int n_tracks = static_cast<int>(st.tracks().size());
  // next frame: pending (future-stamp) results say det 0 is person 1 and det 1 is person 0
  const double t_next = t0 + 20 * dt;
  st.addAppearance(t_next, 0, personEmbedding(1, rng), true);
  st.addAppearance(t_next, 1, personEmbedding(0, rng), true);
  TrackStore::DetVec d;
  d.push_back(makeDet(0, Vector2d(-0.15, 0.0), R));
  d.push_back(makeDet(1, Vector2d(0.15, 0.0), R));
  st.process(t_next, d, FovPredicate());
  const Track* a = findTrack(st, 0);
  const Track* b = findTrack(st, 1);
  std::snprintf(buf, sizeof buf, "tracks=%d track0 took det %d, track1 took det %d", n_tracks, a ? a->last_det_id : -9, b ? b->last_det_id : -9);
  report("in-frame appearance result enters the association cost (-LLR)", n_tracks == 2 && a && b && a->last_det_id == 1 && b->last_det_id == 0, buf);
  // margin: a third frame, results for both dets of one track's gate arrive after the frame
  const double t3 = t_next + dt;
  TrackStore::DetVec d3;
  d3.push_back(makeDet(0, Vector2d(-0.15, 0.0), R));
  d3.push_back(makeDet(1, Vector2d(0.15, 0.0), R));
  st.process(t3, d3, FovPredicate());
  st.addAppearance(t3, 0, personEmbedding(0, rng), true);
  st.addAppearance(t3, 1, personEmbedding(1, rng), true);
  bool margin_ok = true;
  for (std::size_t i = 0; i < st.tracks().size(); ++i) margin_ok = margin_ok && std::isfinite(st.tracks()[i].appearance_margin);
  report("appearance margin filled when two candidates have results", margin_ok && st.tracks().size() == 2);
  // a frame without any result later: margin goes NaN after margin_hold
  st.process(t3 + 2.0, TrackStore::DetVec(), FovPredicate(), [](const Track&, const Vector2d&) { return 0.05; });
  bool nan_ok = !st.tracks().empty();
  for (std::size_t i = 0; i < st.tracks().size(); ++i) nan_ok = nan_ok && std::isnan(st.tracks()[i].appearance_margin);
  report("appearance margin is NaN again after margin_hold", nan_ok);
}

// Crop requests: births (reason 0), refresh every t_app_refresh (reason 2), cap, no box = no request.
static void testAppearanceRequests() {
  char buf[200];
  const Matrix2d R = isoR(0.1);
  TrackStoreParams p;
  TrackStore st(p);
  const double dt = 0.1, t0 = 5.0;
  int born_q = 0, refresh_q = 0, bad_q = 0;
  for (int k = 0; k < 21; ++k) {
    TrackStore::DetVec d;
    for (int i = 0; i < 2; ++i) {
      Detection x = makeDet(10 + i, Vector2d(-1.0 + 2.0 * i, 0.0), R);
      x.has_box = true;
      x.box_x = 100 * i;
      x.box_y = 50;
      x.box_w = 60;
      x.box_h = 120;
      x.depth = 3.0;
      d.push_back(x);
    }
    st.process(t0 + k * dt, d, FovPredicate());
    for (const AppearanceQuery& q : st.appearanceQueries()) {
      if (q.reason == kReasonNewTrack) ++born_q;
      else if (q.reason == kReasonRefresh) ++refresh_q;
      else ++bad_q;
      if (std::fabs(q.stamp - (t0 + k * dt)) > 1e-9 || q.box_w != 60 || !(q.depth_min < 3.0 && q.depth_max > 3.0)) ++bad_q;
    }
  }
  std::snprintf(buf, sizeof buf, "new-track queries %d (want 2), refresh queries %d (want 2 per refresh x 4 refreshes), other/bad %d", born_q, refresh_q, bad_q);
  report("appearance requests: births at frame 0, refresh every 0.5 s, none otherwise", born_q == 2 && refresh_q == 8 && bad_q == 0, buf);

  TrackStoreParams p2;
  p2.app_max_per_frame = 1;
  TrackStore st2(p2);
  TrackStore::DetVec d;
  for (int i = 0; i < 3; ++i) {
    Detection x = makeDet(i, Vector2d(2.0 * i, 0.0), R);
    x.has_box = (i != 1);
    d.push_back(x);
  }
  st2.process(1.0, d, FovPredicate());
  report("appearance requests: capped at app_max_per_frame, detections without a box skipped",
         st2.appearanceQueries().size() == 1 && st2.appearanceQueries()[0].det_id != 1);

  // ambiguity cluster: requests for all detections, reason 1, ahead of the other reasons
  bool amb_ok = false;
  {
    std::mt19937 rng(9);
    std::normal_distribution<double> n01(0.0, 1.0);
    const Matrix2d R3 = isoR(0.3);
    TrackStore s3;
    for (int k = 0; k < 40; ++k) {
      const double t = k * 0.1;
      TrackStore::DetVec dd;
      Detection a = makeDet(0, Vector2d(-3.0 + t + 0.3 * n01(rng), 0.3 + 0.3 * n01(rng)), R3);
      Detection b = makeDet(1, Vector2d(3.0 - t + 0.3 * n01(rng), -0.3 + 0.3 * n01(rng)), R3);
      a.has_box = b.has_box = true;
      dd.push_back(a);
      dd.push_back(b);
      s3.process(1.0 + t, dd, FovPredicate());
      if (!s3.episodes().empty() && s3.episodes()[0].top_w() < 0.95) {
        const std::vector<AppearanceQuery>& q = s3.appearanceQueries();
        amb_ok = q.size() == 2 && q[0].reason == kReasonAmbiguity && q[1].reason == kReasonAmbiguity;
        if (amb_ok) break;
      }
    }
  }
  report("appearance requests: all detections of an ambiguous cluster, reason 1", amb_ok);
}

// A6(5): GLRT mover test on raw detections, centroid noise from measurementCovariance with
// sigma_body 0.10 at 3 m, 30 Hz.
static void testGlrt() {
  char buf[240];
  // statistic calibration: static data -> T ~ chi^2_2
  {
    std::mt19937 rng(21);
    const Matrix2d R = isoR(0.1);
    double sum = 0.0;
    int exceed = 0;
    const int N = 4000;
    for (int i = 0; i < N; ++i) {
      History h;
      for (int k = 0; k < 15; ++k) {
        HistSample hs;
        hs.t = k * 0.1;
        hs.R = R;
        hs.z = Vector2d(1.0, 2.0) + sampleZeroMean(R, rng);
        h.push_back(hs);
      }
      const GlrtResult g = glrt(h, 1.4, 1.5);
      sum += g.stat;
      exceed += g.stat > 9.21;
    }
    std::snprintf(buf, sizeof buf, "mean T=%.3f (chi2_2: 2), P(T>9.21)=%.4f (0.01)", sum / N, static_cast<double>(exceed) / N);
    report("GLRT statistic of static data is chi^2_2", std::fabs(sum / N - 2.0) < 0.12 && std::fabs(exceed / double(N) - 0.01) < 0.006, buf);
  }
  DepthNoiseParams noise;
  noise.sigma_body = 0.10;
  const Matrix2d R = measurementCovariance(Vector3d(0.0, 0.0, 3.0), Eigen::Matrix3d::Identity(), noise);
  const double dt = 1.0 / 30.0;
  const int N = 200;
  int walker_ok = 0, walker_ok_p = 0;
  double worst = 0.0;
  for (int s = 0; s < N; ++s) {
    std::mt19937 rng(2000 + s);
    TrackStore st;
    double first = -1.0;
    for (int k = 0; k < 90 && first < 0; ++k) {
      TrackStore::DetVec d;
      d.push_back(makeDet(0, Vector2d(2.0 + 0.3 * k * dt, 1.0) + sampleZeroMean(R, rng), R));
      st.process(5.0 + k * dt, d, FovPredicate());
      if (!st.tracks().empty() && st.tracks()[0].mover) first = k * dt;
    }
    if (first >= 0.0 && first <= 1.5) ++walker_ok;
    if (first >= 0.0) worst = std::max(worst, first);
  }
  std::snprintf(buf, sizeof buf, "%d/%d seeds mover within 1.5 s (>= 95%% required), slowest %.2f s", walker_ok, N, worst);
  report("GLRT: 0.3 m/s walker, sigma_body 0.10, becomes a mover within 1.5 s", walker_ok >= N * 95 / 100, buf);
  (void)walker_ok_p;
  int false_runs = 0;
  for (int s = 0; s < N; ++s) {
    std::mt19937 rng(4000 + s);
    TrackStore st;
    for (int k = 0; k < 450; ++k) {  // 15 s
      TrackStore::DetVec d;
      d.push_back(makeDet(0, Vector2d(2.0, 1.0) + sampleZeroMean(R, rng), R));
      st.process(5.0 + k * dt, d, FovPredicate());
      if (!st.tracks().empty() && st.tracks()[0].mover) {
        ++false_runs;
        break;
      }
    }
  }
  std::snprintf(buf, sizeof buf, "false mover in %d/%d runs of 15 s at 30 Hz (chi2 thr %.2f, n_on 3, t_on 0.3 s)", false_runs, N,
                TrackStoreParams().motion_chi2);
  report("GLRT: static detection (sigma_body 0.10) is not a mover (false-run rate <= 1.5%)", false_runs <= 3, buf);
}

// A6(6): a continuously detected track keeps 0.9 < r < 1 without any cap.
static void testExistenceBounded() {
  char buf[200];
  std::mt19937 rng(8);
  const Matrix2d R = isoR(0.1);
  TrackStore st;
  double rmax = 0.0, rmin_after = 1.0;
  const double dt = 1.0 / 30.0;
  for (int k = 0; k < 600; ++k) {
    TrackStore::DetVec d;
    d.push_back(makeDet(0, Vector2d(1.0 + 0.5 * k * dt, 0.0) + sampleZeroMean(R, rng), R));
    st.process(k * dt, d, FovPredicate());
    if (st.tracks().empty()) continue;
    const double r = st.tracks()[0].r;
    rmax = std::max(rmax, r);
    if (k >= 5) rmin_after = std::min(rmin_after, r);
  }
  std::snprintf(buf, sizeof buf, "max r=%.9f (1-r=%.2e) min r after 5 frames=%.6f", rmax, 1.0 - rmax, rmin_after);
  report("existence of a continuously detected track stays in (0.9, 1) without a cap", rmax < 1.0 && rmin_after > 0.9, buf);
}

// Visibility P_D helper (visibility.h) on a synthetic depth image.
static void testVisibility() {
  const int W = 100, H = 80;
  std::vector<float> img(static_cast<std::size_t>(W * H), 5.0f);
  for (int y = 20; y < 60; ++y)
    for (int x = 10; x < 40; ++x) img[static_cast<std::size_t>(y * W + x)] = 2.0f;  // blocker at 2 m
  DepthView dv;
  dv.data = img.data();
  dv.width = W;
  dv.height = H;
  dv.stride = W;
  Pinhole cam;
  cam.fx = cam.fy = 100.0;
  cam.cx = 50.0;
  cam.cy = 40.0;
  VisibilityParams vp;
  PdTable tab;
  tab.range = {0.0, 2.0, 6.0};
  tab.pd = {0.5, 0.9, 0.7};
  bool tab_ok = std::fabs(tab.eval(1.0, 0.0) - 0.7) < 1e-12 && std::fabs(tab.eval(4.0, 0.0) - 0.8) < 1e-12 &&
                std::fabs(tab.eval(9.0, 0.0) - 0.7) < 1e-12 && std::fabs(PdTable().eval(3.0, 0.42) - 0.42) < 1e-12;
  report("PdTable: piecewise-linear, constant extrapolation, empty -> fallback", tab_ok);
  const double clear = visibilityPd(Vector3d(0.5, 0.0, 5.0), cam, dv, tab, 0.9, vp);       // pixel (60,40): background
  const double occl = visibilityPd(Vector3d(-1.0, 0.0, 5.0), cam, dv, tab, 0.9, vp);       // pixel (30,40): inside blocker, 3 m closer
  const double near_edge = visibilityPd(Vector3d(-0.46, 0.0, 2.3), cam, dv, tab, 0.9, vp); // blocker is 0.3 m closer < margin -> visible
  const double outside_img = visibilityPd(Vector3d(3.0, 0.0, 5.0), cam, dv, tab, 0.9, vp); // pixel x = 650
  const double too_far = visibilityPd(Vector3d(0.0, 0.0, 9.0), cam, dv, tab, 0.9, vp);
  const double behind = visibilityPd(Vector3d(0.0, 0.0, -1.0), cam, dv, tab, 0.9, vp);
  const double no_img = visibilityPd(Vector3d(-1.0, 0.0, 5.0), cam, DepthView(), tab, 0.9, vp);
  char buf[200];
  std::snprintf(buf, sizeof buf, "clear %.3f occluded %.3f margin %.3f outside %.3f far %.3f behind %.3f no-image %.3f", clear, occl, near_edge,
                outside_img, too_far, behind, no_img);
  report("visibility P_D: table when visible, p_d_occluded when covered, 0 outside image / range / behind",
         std::fabs(clear - tab.eval(5.0, 0.9)) < 1e-12 && occl == vp.p_d_occluded && near_edge > 0.5 && outside_img == 0.0 &&
             too_far == 0.0 && behind == 0.0 && std::fabs(no_img - tab.eval(5.0, 0.9)) < 1e-12,
         buf);
  // Sensing range is the AXIAL depth z (2026-11-07; before: Euclidean range, so the table was read at sqrt(x^2+z^2)).
  // A point at z = 6.9 m, bearing 40 deg is 9.0 m away (Euclidean) but inside a 7 m camera.
  const double x40 = 6.9 * std::tan(40.0 * M_PI / 180.0);
  const double in_axial = visibilityPd(Vector3d(x40, 0.0, 6.9), cam, DepthView(), tab, 0.9, vp);
  const double out_axial = visibilityPd(Vector3d(0.0, 0.0, 7.1), cam, DepthView(), tab, 0.9, vp);
  const double near_axial = visibilityPd(Vector3d(0.1, 0.0, 0.29), cam, DepthView(), tab, 0.9, vp);
  std::snprintf(buf, sizeof buf, "z 6.9 bearing 40 deg (euclid %.2f) -> %.3f; z 7.1 -> %.3f; z 0.29 -> %.3f", std::sqrt(x40 * x40 + 6.9 * 6.9),
                in_axial, out_axial, near_axial);
  report("visibility range = axial depth: z 6.9 m at 40 deg (Euclidean 9 m) is in range, z 7.1 and z 0.29 are not",
         std::fabs(in_axial - tab.eval(6.9, 0.9)) < 1e-12 && in_axial > 0.0 && out_axial == 0.0 && near_axial == 0.0, buf);
}

// Timing: four persons converging on one point (one episode with up to 4 members and 4 branches).
static void testTiming() {
  char buf[300];
  std::mt19937 rng(17);
  std::normal_distribution<double> n01(0.0, 1.0);
  const double sig = 0.3, dt = 1.0 / 30.0;
  const Matrix2d R = isoR(sig);
  for (int with_log = 0; with_log < 2; ++with_log) {
    TrackStoreParams p;
    if (with_log) {
      p.episode_log_path = "/tmp/scot_episode_timing.csv";
      std::remove(p.episode_log_path.c_str());
    }
    TrackStore st(p);
    std::vector<double> t_ep, t_all;
    int max_members = 0, max_branches = 0;
    for (int k = 0; k < 300; ++k) {
      const double t = k * dt;  // paths meet at the origin at t = 4 s, offsets 0.15 m so they overlap
      TrackStore::DetVec d;
      const double dir[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};
      for (int i = 0; i < 4; ++i) {
        const double s = 4.0 - t;  // distance to the meeting point (v = 1 m/s)
        d.push_back(makeDet(i, Vector2d(-dir[i][0] * s + 0.15 * dir[i][1] + sig * n01(rng), -dir[i][1] * s + 0.15 * dir[i][0] + sig * n01(rng)), R));
      }
      const std::chrono::steady_clock::time_point a = std::chrono::steady_clock::now();
      st.process(1.0 + t, d, FovPredicate());
      const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - a).count();
      t_all.push_back(us);
      for (const Episode& E : st.episodes()) {
        max_members = std::max<int>(max_members, static_cast<int>(E.members.size()));
        max_branches = std::max<int>(max_branches, static_cast<int>(E.branches.size()));
      }
      if (!st.episodes().empty() && st.episodes()[0].members.size() == 4) t_ep.push_back(us);
    }
    std::sort(t_ep.begin(), t_ep.end());
    std::sort(t_all.begin(), t_all.end());
    double mean = 0.0;
    for (double x : t_ep) mean += x;
    if (!t_ep.empty()) mean /= t_ep.size();
    std::snprintf(buf, sizeof buf,
                  "log=%s: %zu frames with a 4-track episode (max branches %d): mean %.0f us, p95 %.0f us, max %.0f us; all frames mean %.0f us, p95 %.0f us",
                  with_log ? "on" : "off", t_ep.size(), max_branches, mean, t_ep.empty() ? 0.0 : t_ep[t_ep.size() * 95 / 100],
                  t_ep.empty() ? 0.0 : t_ep.back(), t_all.empty() ? 0.0 : std::accumulate(t_all.begin(), t_all.end(), 0.0) / t_all.size(),
                  t_all[t_all.size() * 95 / 100]);
    report(with_log ? "timing (episode log on): 4 tracks in an episode, per frame" : "timing: 4 tracks in an episode, per frame",
           max_members == 4 && !t_ep.empty() && (t_ep[t_ep.size() * 95 / 100] < 5000.0), buf);
  }
}


// Robustness: six random walkers in a 4x4 m arena (many overlapping gates: episodes open, join and
// merge), random drop-outs incl. empty frames, appearance results of random delay; invariants
// are checked after every frame.
static void testStress() {
  char buf[240];
  int violations = 0, merges = 0, opened = 0, max_members = 0, frames_total = 0, max_modes = 0;
  for (int run = 0; run < 12; ++run) {
    std::mt19937 rng(9000 + run);
    std::normal_distribution<double> n01(0.0, 1.0);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    TrackStoreParams p = appParams();
    TrackStore st(p);
    const int NP = 6;
    Vector2d pos[NP], vel[NP];
    for (int i = 0; i < NP; ++i) {
      pos[i] = Vector2d(4.0 * u01(rng) - 2.0, 4.0 * u01(rng) - 2.0);
      vel[i] = Vector2d(n01(rng), n01(rng)) * 0.5;
    }
    const double dt = 1.0 / 30.0, sig = 0.25;
    const Matrix2d R = isoR(sig);
    for (int k = 0; k < 600; ++k) {
      TrackStore::DetVec d;
      for (int i = 0; i < NP; ++i) {
        vel[i] += Vector2d(n01(rng), n01(rng)) * 0.4 * std::sqrt(dt);
        pos[i] += vel[i] * dt;
        for (int a = 0; a < 2; ++a)
          if (std::fabs(pos[i](a)) > 2.0) {
            vel[i](a) = -vel[i](a);
            pos[i](a) = std::max(-2.0, std::min(2.0, pos[i](a)));
          }
        if (k % 100 > 90) continue;  // blackout: empty frames
        if (u01(rng) < 0.9) d.push_back(makeDet(i, pos[i] + sampleZeroMean(R, rng), R));
      }
      const double stamp = 1.0 + k * dt;
      st.process(stamp, d, FovPredicate());
      ++frames_total;
      merges += st.stats().n_episodes_merged;
      opened += st.stats().n_episodes_opened;
      if (k % 3 == 0) {  // appearance results, random delay (possibly for old stamps)
        const int back = static_cast<int>(u01(rng) * 4.0);
        for (std::size_t q = 0; q < d.size(); ++q)
          st.addAppearance(stamp - back * dt, d[q].id, personEmbedding(d[q].id % 2, rng), true);
      }
      // invariants
      std::set<int> ids;
      for (const Track& t : st.tracks()) {
        if (!isFinite(t.kf) || !(t.r >= 0.0 && t.r <= 1.0) || !(t.kf.P(0, 0) > 0.0) || !ids.insert(t.id).second) ++violations;
        double ws = 0.0;
        for (std::size_t m = 0; m < t.modes.size(); ++m) {
          ws += t.modes[m].weight;
          if (!isFinite(t.modes[m].kf)) ++violations;
        }
        if (std::fabs(ws - 1.0) > 1e-9) ++violations;
        max_modes = std::max<int>(max_modes, static_cast<int>(t.modes.size()));
        if (t.modes.size() > 1 && t.episode_id < 0) ++violations;
      }
      std::set<int> in_ep;
      for (const Episode& E : st.episodes()) {
        double ws = 0.0;
        for (std::size_t b = 0; b < E.branches.size(); ++b) {
          ws += E.branches[b].w;
          if (E.branches[b].tracks.size() != E.members.size()) ++violations;
        }
        if (std::fabs(ws - 1.0) > 1e-9 || E.branches.empty() || static_cast<int>(E.branches.size()) > p.K_max) ++violations;
        max_members = std::max<int>(max_members, static_cast<int>(E.members.size()));
        for (std::size_t m = 0; m < E.members.size(); ++m) {
          if (!findTrack(st, E.members[m]) || !in_ep.insert(E.members[m]).second) ++violations;  // exists, in one episode only
          const Track* t = findTrack(st, E.members[m]);
          if (t && t->episode_id != E.id) ++violations;
        }
      }
    }
  }
  std::snprintf(buf, sizeof buf, "%d frames, %d violations, episodes opened %d, merged %d, largest episode %d members, max %d modes", frames_total,
                violations, opened, merges, max_members, max_modes);
  report("stress: 6 random walkers, drop-outs, random appearance delays: invariants hold", violations == 0 && merges > 0 && max_members >= 3, buf);
}

int main() {
  testSingleTargetNees();
  testOcclusion();
  testCrossing();
  testMotionSignificance();
  testMoverCoasting();
  testNonFinite();
  testEpisodeCrossing();
  testMirroredAB();
  testDelayedAppearance();
  testInFrameAppearance();
  testAppearanceRequests();
  testGlrt();
  testExistenceBounded();
  testVisibility();
  testStress();
  testTiming();
  std::printf(g_fail ? "\n%d test(s) FAILED\n" : "\nall tests passed\n", g_fail);
  return g_fail ? 1 : 0;
}
