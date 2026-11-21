// visibility.h -- visibility-aware detection probability P_D for the SCOT v2 tracker (D2).
//
// P_D of a track at its predicted position, per frame, from the depth image of the same stamp:
//   * outside the image / behind the camera / outside [depth_min, depth_max]  -> 0
//   * the median depth in a small window around the projected pixel is closer than the predicted
//     depth by more than occl_margin (something stands in front of the track) -> p_d_occluded
//   * otherwise                                                              -> p_d(depth)
// where p_d(depth) is a piecewise-linear table (calibrated from simulation ground truth in D3;
// the defaults are placeholders). Occlusion therefore costs (almost) no existence: the miss
// update r <- r (1 - P_D) / (1 - r P_D) with P_D ~ 0.05 is nearly the identity.
//
// Sensing range = AXIAL depth z (distance along the optical axis), everywhere: this is what the
// depth camera clips (Gazebo far plane, sensor limits) and what the detector's max_dist limits,
// so a point at z = 6.9 m, bearing 40 deg (Euclidean 9.0 m) is in range of a 7 m camera.
// Note the detector limits the depth of the object's front face while a track state is its centroid,
// so callers pass depth_max = sensor limit + a centroid margin (scot_tracker_node: fov_centroid_margin).
//
// Header-only; depends on Eigen and the STL (no OpenCV: the node hands in a float* view).
#pragma once

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <vector>

namespace scot {

/// Piecewise-linear table y(x), x ascending; constant extrapolation. Empty table -> fallback.
struct PdTable {
  std::vector<double> range;  ///< [m] axial depth z in the camera frame, ascending
  std::vector<double> pd;     ///< [-] detection probability at those ranges
  double eval(double r, double fallback) const {
    const std::size_t n = std::min(range.size(), pd.size());
    if (n == 0) return fallback;
    if (!(r > range[0])) return pd[0];
    if (r >= range[n - 1]) return pd[n - 1];
    std::size_t i = 1;
    while (i < n && range[i] < r) ++i;
    const double f = (r - range[i - 1]) / std::max(1e-12, range[i] - range[i - 1]);
    return pd[i - 1] + f * (pd[i] - pd[i - 1]);
  }
};

/// Read-only view of a depth image in metres (row-major float, `stride` floats per row).
struct DepthView {
  const float* data = nullptr;
  int width = 0, height = 0, stride = 0;
  bool valid() const { return data != nullptr && width > 0 && height > 0 && stride >= width; }
};

struct Pinhole {
  double fx = 554.38, fy = 554.38, cx = 319.5, cy = 239.5;
};

struct VisibilityParams {
  double p_d_occluded = 0.05;  ///< P_D when something clearly closer covers the predicted pixel
  double occl_margin = 0.5;    ///< [m] "clearly closer": median depth < predicted depth - margin
  int window_half = 6;         ///< [px] half size of the median window (window = 2h+1 squared)
  double min_valid_frac = 0.2; ///< fraction of valid depth pixels needed to decide (else: visible)
  double depth_min = 0.3;      ///< [m] axial-depth limits of the sensor (optical-axis distance z)
  double depth_max = 7.0;
};

/// Median of the valid (finite, > 0) depths in the (2h+1)^2 window around pixel (u, v); returns
/// false if fewer than min_valid_frac of the window pixels are valid.
inline bool medianDepth(const DepthView& d, int u, int v, int h, double min_valid_frac, double& med) {
  const int u0 = std::max(0, u - h), u1 = std::min(d.width - 1, u + h);
  const int v0 = std::max(0, v - h), v1 = std::min(d.height - 1, v + h);
  if (u1 < u0 || v1 < v0) return false;
  std::vector<float> vals;
  vals.reserve(static_cast<std::size_t>((u1 - u0 + 1) * (v1 - v0 + 1)));
  for (int y = v0; y <= v1; ++y) {
    const float* row = d.data + static_cast<std::size_t>(y) * static_cast<std::size_t>(d.stride);
    for (int x = u0; x <= u1; ++x) {
      const float z = row[x];
      if (std::isfinite(z) && z > 0.0f) vals.push_back(z);
    }
  }
  const double total = static_cast<double>((2 * h + 1) * (2 * h + 1));
  if (vals.empty() || static_cast<double>(vals.size()) < min_valid_frac * total) return false;
  const std::size_t mid = vals.size() / 2;
  std::nth_element(vals.begin(), vals.begin() + static_cast<std::ptrdiff_t>(mid), vals.end());
  med = vals[mid];
  return true;
}

/// P_D of a point p_cam [m] in the camera optical frame (x right, y down, z forward).
/// `depth` may be invalid (no image for this stamp): then only the FOV / range test applies.
inline double visibilityPd(const Eigen::Vector3d& p_cam, const Pinhole& cam, const DepthView& depth,
                           const PdTable& table, double p_d_default, const VisibilityParams& vp) {
  if (!p_cam.allFinite() || !(p_cam.z() > 0.05)) return 0.0;
  const double z_axial = p_cam.z();  // axial depth, not the Euclidean / horizontal distance
  if (!(z_axial >= vp.depth_min && z_axial <= vp.depth_max)) return 0.0;
  const double pd_range = table.eval(z_axial, p_d_default);
  if (!depth.valid()) return pd_range;
  const double uf = cam.fx * p_cam.x() / p_cam.z() + cam.cx;
  const double vf = cam.fy * p_cam.y() / p_cam.z() + cam.cy;
  if (!(uf >= 0.0 && uf <= depth.width - 1 && vf >= 0.0 && vf <= depth.height - 1)) return 0.0;
  double med = 0.0;
  if (medianDepth(depth, static_cast<int>(std::lround(uf)), static_cast<int>(std::lround(vf)), vp.window_half,
                  vp.min_valid_frac, med) &&
      med < p_cam.z() - vp.occl_margin)
    return vp.p_d_occluded;
  return pd_range;
}

}  // namespace scot
