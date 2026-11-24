// Build: g++ -std=c++14 -O2 -Wall -Wextra -isystem <eigen-3.3.7-dir> -Isrc/umap/include src/umap/test/cv_filter_test.cpp -o /tmp/cv_filter_test && /tmp/cv_filter_test
// Standalone tests for umap/scot/cv_filter.h (no gtest). Exit code != 0 if any test fails.
#include <umap/scot/cv_filter.h>

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace scot;
using Eigen::Matrix2d;
using Eigen::Matrix3d;
using Eigen::Matrix4d;
using Eigen::Vector2d;
using Eigen::Vector3d;
using Eigen::Vector4d;

static int g_fail = 0;
static void report(const char* name, bool ok, const char* detail = "") {
  std::printf("%s  %s  %s\n", ok ? "PASS" : "FAIL", name, detail);
  if (!ok) ++g_fail;
}

static std::mt19937 rng(12345);

// Sample N(0, C) for SPD C of any fixed size.
template <typename Mat>
static Eigen::Matrix<double, Mat::RowsAtCompileTime, 1> sampleZeroMean(const Mat& C) {
  static std::normal_distribution<double> n01(0.0, 1.0);
  const Eigen::LLT<Mat> llt(C);
  Eigen::Matrix<double, Mat::RowsAtCompileTime, 1> w;
  for (int i = 0; i < w.size(); ++i) w(i) = n01(rng);
  return llt.matrixL() * w;
}

static Matrix2d testR() {
  Matrix2d R;
  R << 0.09, 0.03, 0.03, 0.04;  // fixed anisotropic, correlated
  return R;
}

static double maxAbs(const Eigen::MatrixXd& M) { return M.cwiseAbs().maxCoeff(); }

// 1. Semigroup / idempotence / no backwards prediction.
static void testSemigroup() {
  const double sa = 0.7;
  CVState s0 = initState(Vector2d(1.0, -2.0), testR(), 10.0, 1.5);
  s0.x(2) = 0.8;
  s0.x(3) = -0.3;
  s0.P(0, 2) = s0.P(2, 0) = 0.05;
  const double a = 0.137, b = 0.291;

  CVState two = s0;
  predictTo(two, s0.t + a, sa);
  predictTo(two, s0.t + a + b, sa);
  CVState one = s0;
  predictTo(one, s0.t + a + b, sa);
  const double ex = maxAbs(two.x - one.x), eP = maxAbs(two.P - one.P);
  char buf[128];
  std::snprintf(buf, sizeof buf, "max|dx|=%.2e max|dP|=%.2e", ex, eP);
  report("1a semigroup predictTo(a)+predictTo(a+b) == predictTo(a+b)", ex < 1e-9 && eP < 1e-9, buf);

  CVState rep = one;
  predictTo(rep, one.t, sa);
  report("1b predictTo same t twice is a no-op", maxAbs(rep.x - one.x) == 0.0 && maxAbs(rep.P - one.P) == 0.0 && rep.t == one.t);

  CVState back = one;
  predictTo(back, one.t - 0.5, sa);
  report("1c predictTo backwards is a no-op", maxAbs(back.x - one.x) == 0.0 && maxAbs(back.P - one.P) == 0.0 && back.t == one.t);

  const CVState pr = propagate(s0, a + b, sa);
  report("1d propagate == predictTo on a copy, source untouched",
         maxAbs(pr.x - one.x) == 0.0 && maxAbs(pr.P - one.P) == 0.0 && pr.t == one.t && s0.t == 10.0);
}

// Deliberately wrong predict: Q = 0.01*I regardless of dt (the old tracker).
static void wrongPredictTo(CVState& s, double t) {
  if (!(t > s.t)) return;
  const Matrix4d F = transition(t - s.t);
  s.x = F * s.x;
  s.P = F * s.P * F.transpose() + 0.01 * Matrix4d::Identity();
  s.t = t;
}

// Returns time-averaged (last 100 steps) mean NEES over runs; wrong=true uses unscaled Q.
static double neesExperiment(bool wrong, double sa, double sigma_v0) {
  const int runs = 300, steps = 150, tail = 100;
  const Matrix2d R = testR();
  std::uniform_real_distribution<double> dtd(0.02, 0.06);
  std::normal_distribution<double> n01(0.0, 1.0);
  std::vector<double> acc(steps, 0.0);
  for (int r = 0; r < runs; ++r) {
    Vector4d truth;
    truth << 0.0, 0.0, sigma_v0 * n01(rng), sigma_v0 * n01(rng);
    double t = 0.0;
    CVState f = initState(truth.head<2>() + sampleZeroMean(R), R, t, sigma_v0);
    for (int k = 0; k < steps; ++k) {
      const double dt = dtd(rng);
      truth = transition(dt) * truth + sampleZeroMean(processNoise(dt, sa));
      t += dt;
      if (wrong) wrongPredictTo(f, t); else predictTo(f, t, sa);
      update(f, truth.head<2>() + sampleZeroMean(R), R);
      acc[k] += nees(f, truth);
    }
  }
  double avg = 0.0;
  for (int k = steps - tail; k < steps; ++k) avg += acc[k] / runs;
  return avg / tail;
}

// 2. NEES consistency.
static void testConsistency() {
  const double sa = 2.0, sv0 = 1.0;  // sa large enough that the unscaled-Q demo is visibly inconsistent
  const double lo = 4.0 - 1.96 * std::sqrt(2.0 * 4.0 / 300.0), hi = 4.0 + 1.96 * std::sqrt(2.0 * 4.0 / 300.0);
  const double good = neesExperiment(false, sa, sv0);
  char buf[160];
  std::snprintf(buf, sizeof buf, "mean NEES=%.3f, 95%% bounds [%.3f, %.3f]", good, lo, hi);
  report("2a NEES consistency (matched Q(dt), R)", good >= lo && good <= hi, buf);
  const double bad = neesExperiment(true, sa, sv0);
  std::snprintf(buf, sizeof buf, "mean NEES=%.3f (%s bounds) -- demonstration only", bad,
                (bad >= lo && bad <= hi) ? "inside" : "outside");
  std::printf("INFO  2b unscaled Q=0.01*I filter: %s\n", buf);
}

// Build a state with non-trivial correlations by running the filter on a moving target.
static CVState warmState(double sa) {
  const Matrix2d R = testR();
  double t = 0.0;
  Vector4d truth(0.0, 0.0, 1.2, -0.6);
  CVState f = initState(truth.head<2>(), R, t, 1.0);
  for (int k = 0; k < 5; ++k) {
    t += 0.05;
    truth = transition(0.05) * truth;
    predictTo(f, t, sa);
    update(f, truth.head<2>(), R);
  }
  return f;
}

// 3. Propagation vs Monte Carlo and cross-term check.
static void testPropagationMC() {
  const double sa = 0.8, horizon = 2.0;
  const CVState f = warmState(sa);
  char buf[160];
  const double rho = f.P(0, 2) / std::sqrt(f.P(0, 0) * f.P(2, 2));
  std::snprintf(buf, sizeof buf, "P(0,2)=%.3e corr(px,vx)=%.3f", f.P(0, 2), rho);
  report("3a px-vx cross covariance nonzero after update sequence", std::fabs(f.P(0, 2)) > 1e-6 && std::fabs(rho) > 0.01, buf);

  const CVState pred = propagate(f, horizon, sa);
  const int N = 200000, nsub = 40;
  const double h = horizon / nsub;
  const Matrix4d F = transition(h), Q = processNoise(h, sa);
  Vector4d sum = Vector4d::Zero();
  Matrix4d sq = Matrix4d::Zero();
  for (int i = 0; i < N; ++i) {
    Vector4d x = f.x + sampleZeroMean(f.P);
    for (int k = 0; k < nsub; ++k) x = F * x + sampleZeroMean(Q);
    sum += x;
    sq += x * x.transpose();
  }
  const Vector4d mean = sum / N;
  const Matrix4d C = (sq - N * mean * mean.transpose()) / (N - 1);
  const Matrix2d Cp = C.topLeftCorner<2, 2>(), Pp = pred.P.topLeftCorner<2, 2>();
  const double relPos = (Cp - Pp).norm() / Pp.norm();
  const double relAll = (C - pred.P).norm() / pred.P.norm();
  std::snprintf(buf, sizeof buf, "position-cov rel err=%.4f (full 4x4: %.4f), mean err=%.3e", relPos, relAll,
                (mean - pred.x).norm());
  report("3b propagate(2 s) vs 200k-sample Monte Carlo (< 3%)", relPos < 0.03, buf);
}

// 4. Joseph update keeps P symmetric positive definite.
static void testJoseph() {
  std::uniform_real_distribution<double> u(0.0, 1.0);
  std::normal_distribution<double> n01(0.0, 1.0);
  CVState s = initState(Vector2d(0, 0), testR(), 0.0, 1.0);
  double minEig = 1e300, maxAsym = 0.0;
  double t = 0.0;
  for (int i = 0; i < 10000; ++i) {
    t += (u(rng) < 0.05) ? 0.5 + 2.0 * u(rng) : 0.01 + 0.09 * u(rng);  // occasional long gaps
    predictTo(s, t, 0.1 + 2.0 * u(rng));
    // random SPD R with a wide dynamic range, including very small values
    const double sx = std::pow(10.0, -3.0 + 3.0 * u(rng)), sy = std::pow(10.0, -3.0 + 3.0 * u(rng));
    const double c = 1.8 * u(rng) - 0.9;
    Matrix2d R;
    R << sx * sx, c * sx * sy, c * sx * sy, sy * sy;
    update(s, s.x.head<2>() + Vector2d(n01(rng), n01(rng)), R);
    const Eigen::SelfAdjointEigenSolver<Matrix4d> es(s.P, Eigen::EigenvaluesOnly);
    minEig = std::min(minEig, es.eigenvalues().minCoeff());
    maxAsym = std::max(maxAsym, maxAbs(s.P - s.P.transpose()));
  }
  char buf[128];
  std::snprintf(buf, sizeof buf, "min eigenvalue=%.3e max asymmetry=%.1e finite=%d", minEig, maxAsym, (int)isFinite(s));
  report("4 Joseph update: P symmetric positive definite over 10k updates", minEig > 0.0 && maxAsym == 0.0 && isFinite(s), buf);
}

// 5. log-likelihood vs direct bivariate normal.
static void testLogLik() {
  CVState s = warmState(0.8);
  const Vector2d z = s.x.head<2>() + Vector2d(0.21, -0.17);
  const Matrix2d R = testR();
  const Innovation in = innovation(s, z, R);
  const Matrix2d S = s.P.topLeftCorner<2, 2>() + R;
  const Vector2d nu = z - s.x.head<2>();
  const double det = S(0, 0) * S(1, 1) - S(0, 1) * S(1, 0);
  const double d2 = (S(1, 1) * nu(0) * nu(0) - 2.0 * S(0, 1) * nu(0) * nu(1) + S(0, 0) * nu(1) * nu(1)) / det;
  const double ll = -std::log(2.0 * M_PI) - 0.5 * std::log(det) - 0.5 * d2;
  char buf[128];
  std::snprintf(buf, sizeof buf, "log_lik=%.12f direct=%.12f d2 err=%.1e", in.log_lik, ll, std::fabs(in.d2 - d2));
  report("5 innovation().log_lik == direct bivariate normal log-density",
         std::fabs(in.log_lik - ll) < 1e-9 && std::fabs(in.d2 - d2) < 1e-9 && maxAbs(in.S - S) < 1e-15 && maxAbs(in.nu - nu) < 1e-15, buf);
}

// 6. Measurement covariance anisotropy and depth scaling.
static void testMeasurementCovariance() {
  Matrix3d Rc;  // columns = optical x, y, z axes expressed in odom
  Rc << 0, 0, 1,
       -1, 0, 0,
        0, -1, 0;  // optical z -> odom x, optical x -> odom -y, optical y -> odom -z
  const DepthNoiseParams p;
  const Matrix2d C4 = measurementCovariance(Vector3d(0, 0, 4.0), Rc, p);
  const Matrix2d C8 = measurementCovariance(Vector3d(0, 0, 8.0), Rc, p);
  const double b2 = p.sigma_body * p.sigma_body;
  char buf[160];
  std::snprintf(buf, sizeof buf, "var_x(depth)=%.5f var_y(lateral)=%.5f offdiag=%.1e", C4(0, 0), C4(1, 1), C4(0, 1));
  report("6a depth variance (odom x) > lateral variance (odom y) at 4 m", C4(0, 0) > C4(1, 1) && std::fabs(C4(0, 1)) < 1e-15, buf);
  const double ratio = (C8(0, 0) - b2) / (C4(0, 0) - b2);
  const double expect_depth = std::pow(p.depth_quad * 16.0, 2);
  std::snprintf(buf, sizeof buf, "ratio=%.9f (expect 16), depth var=%.6f (expect %.6f)", ratio, C4(0, 0) - b2, expect_depth);
  report("6b depth term grows as z^4 (constant body term removed)", std::fabs(ratio - 16.0) < 1e-9 && std::fabs(C4(0, 0) - b2 - expect_depth) < 1e-12, buf);
  const double lat_ratio = (C8(1, 1) - b2) / (C4(1, 1) - b2);
  std::snprintf(buf, sizeof buf, "lateral ratio=%.9f (expect 4)", lat_ratio);
  report("6c lateral term grows as z^2", std::fabs(lat_ratio - 4.0) < 1e-9, buf);
}

int main() {
  testSemigroup();
  testConsistency();
  testPropagationMC();
  testJoseph();
  testLogLik();
  testMeasurementCovariance();
  std::printf(g_fail == 0 ? "ALL PASS\n" : "%d TEST(S) FAILED\n", g_fail);
  return g_fail == 0 ? 0 : 1;
}
