// cv_filter.h -- constant-velocity Kalman filter core for planar dynamic-obstacle tracking.
//
// Header-only, depends on Eigen and <cmath> only (no ROS, no logging).
// State x = [px, py, vx, vy] in the odom frame (m, m/s), full 4x4 covariance P, and the
// time t (s) the state refers to.  Design rules that make the old tracker's bugs impossible:
//   * Process noise is the continuous white-noise-acceleration discretisation, so it scales
//     with dt (the old Q = 0.01*I did not).
//   * Time only advances through predictTo(), which is a no-op unless t > s.t.  There is no
//     predict-from-lastUpdateTime helper, so no interval can be propagated twice.
//   * Exports of predictions use propagate(), which works on a copy and never moves the track.
#pragma once

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>

namespace scot {

/// Filter state. t is the time [s] that x and P refer to.
/// Note: contains fixed-size Eigen members; use Eigen::aligned_allocator in std::vector
/// when compiling with AVX (-march=native).
struct CVState {
  Eigen::Vector4d x;  ///< [px, py, vx, vy]
  Eigen::Matrix4d P;  ///< 4x4 covariance of x
  double t;           ///< time of validity [s]
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
};

/// State transition F(dt) for x = [px, py, vx, vy]; dt in seconds (dt >= 0).
inline Eigen::Matrix4d transition(double dt) {
  Eigen::Matrix4d F = Eigen::Matrix4d::Identity();
  F(0, 2) = dt;
  F(1, 3) = dt;
  return F;
}

/// Discrete process noise Q(dt) for white-noise acceleration of spectral density sigma_a^2
/// (sigma_a in m/s^2/sqrt(Hz)).  Per axis: sigma_a^2 * [[dt^3/3, dt^2/2],[dt^2/2, dt]];
/// x and y are independent.  Precondition: dt >= 0.
inline Eigen::Matrix4d processNoise(double dt, double sigma_a) {
  const double q = sigma_a * sigma_a;
  const double q11 = q * dt * dt * dt / 3.0;
  const double q12 = q * dt * dt / 2.0;
  const double q22 = q * dt;
  Eigen::Matrix4d Q = Eigen::Matrix4d::Zero();
  Q(0, 0) = Q(1, 1) = q11;
  Q(0, 2) = Q(2, 0) = Q(1, 3) = Q(3, 1) = q12;
  Q(2, 2) = Q(3, 3) = q22;
  return Q;
}

/// Initialise a track from one position measurement z [m] with covariance R [m^2] at time t [s].
/// Velocity starts at 0 with variance sigma_v0^2 (m/s)^2; position-velocity cross terms are 0.
inline CVState initState(const Eigen::Vector2d& z, const Eigen::Matrix2d& R, double t,
                         double sigma_v0) {
  CVState s;
  s.x << z.x(), z.y(), 0.0, 0.0;
  s.P.setZero();
  s.P.topLeftCorner<2, 2>() = R;
  s.P(2, 2) = s.P(3, 3) = sigma_v0 * sigma_v0;
  s.t = t;
  return s;
}

/// Propagate s from s.t to t [s] and set s.t = t.  No-op if t <= s.t (or t is NaN): never
/// predicts backwards and never twice over the same interval.  This is the ONLY function
/// that advances time.  sigma_a >= 0 [m/s^2/sqrt(Hz)].
inline void predictTo(CVState& s, double t, double sigma_a) {
  if (!(t > s.t)) return;
  const double dt = t - s.t;
  const Eigen::Matrix4d F = transition(dt);
  const Eigen::Matrix4d P = F * s.P * F.transpose() + processNoise(dt, sigma_a);
  s.x = F * s.x;
  s.P = 0.5 * (P + P.transpose());
  s.t = t;
}

/// Result of comparing a position measurement with the predicted state.
struct Innovation {
  Eigen::Vector2d nu;  ///< z - H x [m]
  Eigen::Matrix2d S;   ///< H P H^T + R [m^2]
  double d2;           ///< squared Mahalanobis distance nu^T S^-1 nu
  double log_lik;      ///< log N(z; H x, S)
};

/// Innovation of measurement z [m] (covariance R [m^2]) against s, with H = [I2 0].
/// Precondition: s already predicted to the measurement time; S positive definite.
inline Innovation innovation(const CVState& s, const Eigen::Vector2d& z,
                             const Eigen::Matrix2d& R) {
  Innovation in;
  in.nu = z - s.x.head<2>();
  in.S = s.P.topLeftCorner<2, 2>() + R;
  const Eigen::LDLT<Eigen::Matrix2d> ldlt(in.S);
  in.d2 = in.nu.dot(ldlt.solve(in.nu));
  const double log_det = ldlt.vectorD().array().log().sum();
  const double two_log_2pi = 2.0 * std::log(2.0 * M_PI);
  in.log_lik = -0.5 * (in.d2 + log_det + two_log_2pi);
  return in;
}

/// Joseph-form measurement update with position z [m], covariance R [m^2]; P is symmetrised.
/// Precondition: s has already been predicted to the measurement time (call predictTo first);
/// update() never touches s.t.
inline void update(CVState& s, const Eigen::Vector2d& z, const Eigen::Matrix2d& R) {
  const Eigen::Vector2d nu = z - s.x.head<2>();
  const Eigen::Matrix2d S = s.P.topLeftCorner<2, 2>() + R;
  const Eigen::LDLT<Eigen::Matrix2d> ldlt(S);
  // K = P H^T S^-1 = (S^-1 H P)^T since S and P are symmetric.
  const Eigen::Matrix<double, 4, 2> K = ldlt.solve(Eigen::Matrix<double, 2, 4>(s.P.topRows<2>())).transpose();
  Eigen::Matrix4d A = Eigen::Matrix4d::Identity();  // A = I - K H
  A.leftCols<2>() -= K;
  const Eigen::Matrix4d P = A * s.P * A.transpose() + K * R * K.transpose();
  s.x += K * nu;
  s.P = 0.5 * (P + P.transpose());
}

/// Copy of s predicted `horizon` seconds ahead (horizon [s]); identical to predictTo on a copy.
/// Use for exporting predictions; s itself is untouched.
inline CVState propagate(const CVState& s, double horizon, double sigma_a) {
  CVState c = s;
  predictTo(c, s.t + horizon, sigma_a);
  return c;
}

/// Noise model of an RGB-D centroid measurement.
struct DepthNoiseParams {
  double fx = 554.38;       ///< focal length [px]
  double sigma_px = 1.0;    ///< pixel noise of the centroid [px]
  double depth_quad = 0.005;  ///< sigma_depth = depth_quad * z^2 [m, z in m]
  double sigma_body = 0.10;   ///< floor of the centroid-of-partial-view error [m] (sigma_body,min)
  double sigma_trunc = 1.0;   ///< lateral std of a detection cut by the left/right image border [m]
};

/// Extent of the detection the covariance is computed for (all from the detection itself).
struct MeasurementExtent {
  double width = 0.0;      ///< [m] detection width, lateral axis (perpendicular to the view ray)
  double thickness = 0.0;  ///< [m] detection thickness, along the view ray
  bool truncated_lr = false;  ///< the 2D box touches the left/right image border
  bool truncated_range = false;  ///< the far extent of the box reaches the depth cutoff (rangeEdgeTruncated)
};

/// 2x2 position covariance [m^2] in odom x,y for a centroid p_cam [m] in the camera optical
/// frame (z forward, x right, y down); R_odom_cam rotates optical-frame vectors to odom.
/// Camera-frame covariance C = diag(c_lat, c_vert, c_depth) with
///   c_lat   = (z sigma_px/fx)^2 + sigma_body^2 + w^2/12      (width w)
///   c_vert  = (z sigma_px/fx)^2 + sigma_body^2
///   c_depth = (depth_quad z^2)^2 + sigma_body^2 + t^2/12     (thickness t)
/// z = max(p_cam.z(), 0.1).  The w^2/12 and t^2/12 terms are the variance of a point that is
/// uniformly distributed over the object's extent: the centroid of the visible surface can sit
/// anywhere inside the object, and the larger the object the further it can move when the
/// viewpoint changes (a 1.2 m box: sigma_lat ~ 0.35 m, a 0.4 m pedestrian: ~ 0.12 m).  The
/// DETECTION's own width / thickness are used (not a track's low-pass size): the error belongs
/// to this measurement, and the mover test (glrt.h) re-uses the same R sample by sample.
/// A detection cut by the left / right image border (ext.truncated_lr) has no identifiable
/// lateral centroid: c_lat = (z sigma_px/fx)^2 + max(sigma_trunc, sigma_body)^2 instead.
/// A detection cut by the depth cutoff (ext.truncated_range, range-edge censoring) is the same case on
/// the other axis: its depth centroid is not identifiable, c_depth = (depth_quad z^2)^2 +
/// max(sigma_trunc, sigma_body)^2 instead (same sigma_trunc; no new constant).
/// Returns the x,y block of R C R^T.
inline Eigen::Matrix2d measurementCovariance(const Eigen::Vector3d& p_cam,
                                             const Eigen::Matrix3d& R_odom_cam,
                                             const DepthNoiseParams& p, const MeasurementExtent& ext) {
  const double zr = p_cam.z();
  const double z = (zr > 0.1) ? zr : 0.1;  // also maps NaN to 0.1
  const double sl = z * p.sigma_px / p.fx;
  const double sd = p.depth_quad * z * z;
  const double b2 = p.sigma_body * p.sigma_body;
  const double w = std::isfinite(ext.width) ? std::max(0.0, ext.width) : 0.0;
  const double t = std::isfinite(ext.thickness) ? std::max(0.0, ext.thickness) : 0.0;
  const double st = std::max(p.sigma_trunc, p.sigma_body);
  const double c_lat = ext.truncated_lr ? sl * sl + st * st : sl * sl + b2 + w * w / 12.0;
  const double c_depth = ext.truncated_range ? sd * sd + st * st : sd * sd + b2 + t * t / 12.0;
  const Eigen::Matrix3d C = Eigen::Vector3d(c_lat, sl * sl + b2, c_depth).asDiagonal();
  const Eigen::Matrix3d Co = R_odom_cam * C * R_odom_cam.transpose();
  return Co.topLeftCorner<2, 2>();
}

/// Range-edge truncation: the U-map detector only sees depths below max_dist, so an object whose far
/// face reaches max_dist - bin (one depth bin of the U-map) is cut by the depth cutoff exactly as an
/// object at the image border is cut by the image. The detection message carries the centroid p_cam
/// (optical frame) and the thickness along the view ray (box_geometry.h: p_cam = scale * front point,
/// thickness_view = thickness_z * |front| / z_front), so the axial far face is
///   z_far = z_c + 0.5 * thickness_view * z_c / |p_cam|.
/// max_dist and bin are in metres (the caller converts from the U-map's depth units).
inline bool rangeEdgeTruncated(const Eigen::Vector3d& p_cam, double thickness_view, double max_dist, double bin) {
  const double zc = p_cam.z(), n = p_cam.norm();
  if (!(zc > 0.0) || !(n > 0.0) || !std::isfinite(thickness_view) || !(bin > 0.0)) return false;
  const double z_far = zc + 0.5 * std::max(0.0, thickness_view) * zc / n;
  return z_far >= max_dist - bin;
}

/// Extent-free form (width = thickness = 0, not truncated): isotropic body term sigma_body.
inline Eigen::Matrix2d measurementCovariance(const Eigen::Vector3d& p_cam,
                                             const Eigen::Matrix3d& R_odom_cam,
                                             const DepthNoiseParams& p) {
  return measurementCovariance(p_cam, R_odom_cam, p, MeasurementExtent());
}

/// True if x, P and t are all finite.
inline bool isFinite(const CVState& s) {
  return s.x.allFinite() && s.P.allFinite() && std::isfinite(s.t);
}

/// Normalised estimation error squared (truth - x)^T P^-1 (truth - x); truth = [px,py,vx,vy].
/// Precondition: P positive definite.
inline double nees(const CVState& s, const Eigen::Vector4d& truth) {
  const Eigen::Vector4d e = truth - s.x;
  const Eigen::LDLT<Eigen::Matrix4d> ldlt(s.P);
  return e.dot(ldlt.solve(e));
}

}  // namespace scot
