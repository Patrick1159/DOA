// glrt.h -- mover test of the SCOT v2 tracker (D2, replaces the second "motion" Kalman filter).
//
// Generalised likelihood-ratio test on a window of RAW detections of one track:
//   H0 (static):  z_i = p + e_i                       (2 free parameters)
//   H1 (CV):      z_i = p + tau_i * v + e_i           (4 free parameters), tau_i = t_i - t_mid
//   e_i ~ N(0, R_i) with the per-detection covariance R_i (full 2x2), independent across i.
//   R_i is the SAME covariance the Kalman filter used for that detection (measurementCovariance,
//   including the extent term), so the filter and the test agree on how far a centroid may move
//   without the object moving. Samples flagged `censored` are left out of the window.
// Both models are fitted by weighted least squares (closed form; with Gaussian noise this is the
// ML fit). The statistic
//   T = chi2_static - chi2_cv  >=  0
// is chi^2 with 2 degrees of freedom under H0 (Wilks; exact here because the models are linear),
// (needs >= min_samples samples spanning >= min_span seconds, otherwise the window is too short for
// the velocity to be identifiable and the test would fire on start-up noise),
// so a mover is declared when T > motion_chi2 (chi^2_2 0.99 = 9.21). One motion model, one
// significance level, no extra filter.
//
// Header-only, depends on Eigen only.
#pragma once

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <deque>
#include <limits>

namespace scot {

/// One raw detection of a track: sensor time [s], odom position [m], covariance [m^2].
/// `censored`: the detection was cut by the image border, so its lateral centroid carries no
/// motion information; it stays in the history (the track store keeps it for the position
/// update) but the test ignores it.
struct HistSample {
  double t = 0.0;
  Eigen::Vector2d z = Eigen::Vector2d::Zero();
  Eigen::Matrix2d R = Eigen::Matrix2d::Identity();
  bool censored = false;
  /// Free-space evidence of this frame (freespace.h; glrt() ignores it). label: -1 not computed,
  /// 0 none (U), 1 dynamic (D), 2 static (S); llr = +L / -L / 0; counts for logging.
  double fs_llr = 0.0;
  int fs_label = -1;
  int fs_n_vox = 0, fs_n_free = 0, fs_n_prior = 0, fs_n_self = 0, fs_n_unknown = 0;
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
};

typedef std::deque<HistSample, Eigen::aligned_allocator<HistSample> > History;

struct GlrtResult {
  bool valid = false;        ///< false: fewer than min_samples samples or no time spread
  int n = 0;                 ///< samples used
  double chi2_static = 0.0;
  double chi2_cv = 0.0;
  double stat = 0.0;         ///< T = chi2_static - chi2_cv
  Eigen::Vector2d v = Eigen::Vector2d::Zero();  ///< [m/s] CV-fit velocity
};

/// Drop samples older than t_now - window - 1e-9 from the front (samples are time-ordered).
inline void trimHistory(History& h, double t_now, double window) {
  while (!h.empty() && h.front().t < t_now - window - 1e-9) h.pop_front();
}

/// GLRT on the samples of h with t in [t_now - window, t_now]. Needs >= min_samples samples
/// (>= 3 keeps the CV model over-determined) and a non-degenerate time spread.
inline GlrtResult glrt(const History& h, double t_now, double window, int min_samples = 3,
                       double min_span = 0.0) {
  GlrtResult out;
  // collect window samples, weights W_i = R_i^-1
  Eigen::Matrix2d Sw = Eigen::Matrix2d::Zero();        // sum W
  Eigen::Vector2d Swz = Eigen::Vector2d::Zero();       // sum W z
  double tsum = 0.0, tmin = std::numeric_limits<double>::infinity(), tmax = -tmin;
  int n = 0;
  for (History::const_iterator it = h.begin(); it != h.end(); ++it) {
    if (it->censored || it->t < t_now - window - 1e-9 || it->t > t_now + 1e-9) continue;
    tsum += it->t;
    tmin = std::min(tmin, it->t);
    tmax = std::max(tmax, it->t);
    ++n;
  }
  if (n < min_samples || n < 3 || tmax - tmin < min_span - 1e-9) return out;
  const double t_mid = tsum / n;
  Eigen::Matrix<double, 4, 4> A = Eigen::Matrix<double, 4, 4>::Zero();
  Eigen::Matrix<double, 4, 1> b = Eigen::Matrix<double, 4, 1>::Zero();
  for (History::const_iterator it = h.begin(); it != h.end(); ++it) {
    if (it->censored || it->t < t_now - window - 1e-9 || it->t > t_now + 1e-9) continue;
    const Eigen::Matrix2d W = it->R.inverse();
    if (!W.allFinite()) return out;
    const double tau = it->t - t_mid;
    Sw += W;
    Swz += W * it->z;
    A.topLeftCorner<2, 2>() += W;
    A.topRightCorner<2, 2>() += tau * W;
    A.bottomLeftCorner<2, 2>() += tau * W;
    A.bottomRightCorner<2, 2>() += tau * tau * W;
    b.head<2>() += W * it->z;
    b.tail<2>() += tau * (W * it->z);
  }
  const Eigen::Vector2d p0 = Sw.ldlt().solve(Swz);
  const Eigen::LDLT<Eigen::Matrix4d> ldlt(A);
  if (ldlt.info() != Eigen::Success || !ldlt.isPositive()) return out;
  const Eigen::Matrix<double, 4, 1> th = ldlt.solve(b);
  if (!th.allFinite() || !p0.allFinite()) return out;
  double c0 = 0.0, c1 = 0.0;
  for (History::const_iterator it = h.begin(); it != h.end(); ++it) {
    if (it->censored || it->t < t_now - window - 1e-9 || it->t > t_now + 1e-9) continue;
    const Eigen::Matrix2d W = it->R.inverse();
    const double tau = it->t - t_mid;
    const Eigen::Vector2d e0 = it->z - p0;
    const Eigen::Vector2d e1 = it->z - th.head<2>() - tau * th.tail<2>();
    c0 += e0.dot(W * e0);
    c1 += e1.dot(W * e1);
  }
  out.valid = true;
  out.n = n;
  out.chi2_static = c0;
  out.chi2_cv = c1;
  out.stat = std::max(0.0, c0 - c1);
  out.v = th.tail<2>();
  return out;
}

}  // namespace scot
