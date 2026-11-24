/// @file udepth_thresh.h
/// @brief Item C (2026-11-25), switch legacy/udepth_thresh = false: the v2 far-range scheme of the U-depth detector, ported into the v1.1
///        extractor (umap_extract). ROS-free, header-only (OpenCV core), so it can be unit-tested without a master.
///
///   true  (default) = v1 / v1.1 as shipped: histogram cell = pixel count / number of valid pixels of the column (floor included),
///                     point of interest = cell >= threshold_point (0.03), no ground removal.
///   false           = v2: ground pixels are excluded (ground removal from the camera -> ground TF), histogram cell = NUMBER of non-ground
///                     pixels, smoothed with the same 5 x 9 Gaussian and multiplied by 9 (= pixels of the 9-bin slab), point of interest =
///                     slab count >= fy * min_height_m / z_bin (metric, per row).
///
/// Every function below is a port of the v2 function of the same name in code/DOA/src/umap/include/umap/umap_core.h (v2 line numbers
/// as of that file). Differences are marked "DIFF":
///   - the depth image of v1.1 is in the units of the camera (millimetres on the real bag: depth_factor 1000, metres in the Arena:
///     depth_factor 1); v2 has metres only. Here the metric quantities (ground height, z_bin) divide by depth_factor.
///   - the v1.1 histogram has its own bin count and range per config (dev bag 250 bins over 4.5 m = 0.018 m, Arena 175 over 7 m =
///     0.04 m); the 9-bin slab is therefore 0.16 m on the bag and 0.36 m in the Arena (v2 Arena: 0.36 m). The v2 formula is used as is.
///   Not ported (stay v1.1): minimum run length (min_length_line, fixed 18 px), line-sum test (threshold_line, a scale-free ratio of the run
///   sum to its maximum, so valid for counts too), horizontal merge, 3D box extent (extract_3Dbox).
#pragma once

#include <opencv2/core.hpp>

#include <algorithm>
#include <cmath>

namespace umap {
namespace udt {

/// Number of rows of the smoothing kernel = size of the depth slab [bins]. v2: umap_core.h:188 (kBlurRows).
constexpr int kBlurRows = 9;

// ---------------------------------------------------------------------------
// Ground plane. v2: umap_core.h:80-107
// ---------------------------------------------------------------------------

/// Height of a camera-frame point p above the ground:  h = r . p + t_z. v2: umap_core.h:80-85 (identical).
struct GroundPlane {
    bool valid = false;
    double r[3] = {0.0, 0.0, 1.0};
    double t_z = 0.0;
};

/// GroundPlane from the quaternion and translation z of the transform ground<-camera. v2: umap_core.h:88-101 (identical).
inline GroundPlane groundPlaneFromTf(double qx, double qy, double qz, double qw, double tz, double ground_z_offset = 0.0) {
    const double n = std::sqrt(qx * qx + qy * qy + qz * qz + qw * qw);
    GroundPlane g;
    if (!(n > 1e-9) || !std::isfinite(n) || !std::isfinite(tz)) return g;  // invalid
    qx /= n; qy /= n; qz /= n; qw /= n;
    g.r[0] = 2.0 * (qx * qz - qw * qy);
    g.r[1] = 2.0 * (qy * qz + qw * qx);
    g.r[2] = 1.0 - 2.0 * (qx * qx + qy * qy);
    g.t_z = tz - ground_z_offset;
    g.valid = true;
    return g;
}

/// CV_8UC1 mask, 255 where the pixel is ground (valid depth and height < z_max). v2: umap_core.h:109-124.
/// DIFF: `depth_scale` converts the image units to metres (1 / depth_factor); v2 has metres (scale 1), so for scale 1 the result is identical.
inline cv::Mat groundMask(const cv::Mat& depth, float depth_scale, float fx, float fy, float px, float py, const GroundPlane& g,
                          float ground_z_max) {
    cv::Mat mask = cv::Mat::zeros(depth.size(), CV_8UC1);
    if (!g.valid) return mask;
    for (int v = 0; v < depth.rows; ++v) {
        const float* d = depth.ptr<float>(v);
        uchar* m = mask.ptr<uchar>(v);
        const double ay = g.r[1] * (v - py) / fy + g.r[2];
        for (int u = 0; u < depth.cols; ++u) {
            const float z_raw = d[u];
            if (!std::isfinite(z_raw) || z_raw <= 0.f) continue;
            const double z = static_cast<double>(z_raw) * depth_scale;
            const double h = (g.r[0] * (u - px) / fx + ay) * z + g.t_z;
            if (h < ground_z_max) m[u] = 255;
        }
    }
    return mask;
}

// ---------------------------------------------------------------------------
// Histogram. v2: umap_core.h:182-217
// ---------------------------------------------------------------------------

/// Column depth histogram, cell (bin, column) = NUMBER of valid, non-ground pixels of that column in that bin. v2: umap_core.h:195-210.
/// Validity and binning are those of the v1.1 histogram (finite, min_dist < d < max_dist in image units, same bin formula), so with an empty
/// ground mask the cell is the v1.1 pixel count before its division by the column's valid count. `ground_mask` empty = nothing excluded.
inline cv::Mat countHistogram(const cv::Mat& depth, const cv::Mat& ground_mask, int hist_size, float min_dist, float max_dist) {
    cv::Mat hist_matrix = cv::Mat::zeros(hist_size, depth.cols, CV_32F);
    const bool use_mask = !ground_mask.empty();
    const float range = max_dist - min_dist;
    for (int row = 0; row < depth.rows; ++row) {
        const float* d = depth.ptr<float>(row);
        for (int col = 0; col < depth.cols; ++col) {
            const float z = d[col];
            if (!std::isfinite(z) || !(z > min_dist) || !(z < max_dist)) continue;
            if (use_mask && ground_mask.at<uchar>(row, col)) continue;
            const int bin = static_cast<int>((z - min_dist) / range * hist_size);
            if (bin >= 0 && bin < hist_size) hist_matrix.at<float>(bin, col) += 1.f;
        }
    }
    return hist_matrix;
}

/// Scale of the smoothed count histogram: v2 blurHistogram (umap_core.h:214-217) is GaussianBlur(5 x kBlurRows, sigma 10) followed by
/// `hist *= kBlurRows`, giving ~ the pixel count of the +-4-bin slab. The blur call itself is the one v1.1 already makes (umapProcess.cpp
/// applyGaussianBlur: cv::Size(5, 9), 10, 10), so only the scale is applied here.
inline void scaleToSlabCount(cv::Mat& hist_matrix) { hist_matrix *= static_cast<float>(kBlurRows); }

// ---------------------------------------------------------------------------
// Point-of-interest threshold. v2: umap_core.h:182-185, 231-234
// ---------------------------------------------------------------------------

/// Centre depth [m] of histogram row `row`. v2: umap_core.h:185 (rowDepthM).
/// DIFF: min_dist / max_dist are in image units, the result is in metres (divide by depth_factor).
inline float rowDepthM(int row, int hist_size, float min_dist, float max_dist, float depth_factor) {
    const float bin = (max_dist - min_dist) / static_cast<float>(hist_size);
    return (min_dist + (row + 0.5f) * bin) / depth_factor;
}

/// Minimum slab pixel count of a point of interest in a row of centre depth z_bin [m]: T_POI = fy * min_height_m / z_bin
/// (Lin, Zhu, Alonso-Mora, ICRA 2020). v2: umap_core.h:231-234 (minPoiCount), z floored at 1e-3 m as there.
inline float poiThresholdCount(float z_bin_m, float fy, float min_height_m) {
    const float z = std::max(z_bin_m, 1e-3f);
    return fy * min_height_m / z;
}

}  // namespace udt
}  // namespace umap
