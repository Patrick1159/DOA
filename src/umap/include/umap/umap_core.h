/// @file umap_core.h
/// @brief ROS-free core of the U-depth-map detector (histogram, ground removal,
///        line extraction, 3D box geometry). Header-only (OpenCV core only) so it
///        can be unit-tested and replayed on bags without a ROS master.
///        umapProcess (umapProcess.cpp / umap_bbox_extraction.cpp) is a thin ROS
///        wrapper around these functions.
///
/// Detector chain (per frame):
///   depth image --[ground removal]--> column depth histogram (U-map, one row per
///   depth bin, cell = NUMBER of non-ground pixels of that column in that depth bin)
///   --> smoothing (cell becomes the pixel count of a 9-bin slab, smoothed over 5 columns)
///   --> points of interest (slab count >= fy*min_height_m/z_bin) --> horizontal lines
///   (runs of points of interest, metric minimum length) --> lines grouped into boxes.
///
/// Physical (metric) thresholds
///   The minimum line length is NOT a pixel constant. An object of width W at depth z
///   spans fx*W/z columns in the U-map, so the length test of a line found in the
///   histogram row of depth z is
///       L(z) = max(L_floor_px, fx * W_min / z)            (minLineLengthPx)
///   with W_min = `min_width_m` (default 0.20 m, below the thinnest pedestrian side
///   profile of ~0.25-0.3 m) and L_floor_px a small pixel floor for the noise limit.
///   A fixed pixel threshold (the legacy `min_length_line` = 30 px, tuned for
///   fx = 554) silently turns into a range cut-off z_max = fx*W/30: for a 0.3 m body
///   and fx = 337 that is 3.4 m, which is why crossing pedestrians were detected only
///   inside ~3.4 m in Arena.
///   This is the same scaling as the minimum point-of-interest width of Lin, Zhu,
///   Alonso-Mora, "Robust vision-based obstacle avoidance for micro aerial vehicles in
///   dynamic environments", ICRA 2020 (arXiv 2002.04920): T_POI = f * T_ho / d_bin
///   (a metric size T_ho divided by the bin depth, times the focal length), and the
///   metric minimum band width of Iloie et al. (see lit/perception_latency_survey.md).
///
/// Physical (metric) point-of-interest test
///   A vertical structure of height H at depth z covers fy*H/z pixels of its image column.
///   A U-map cell is a point of interest if the pixel count of its depth slab is at least
///       T_POI(z) = fy * min_height_m / z_bin                    (minPoiCount)
///   -- the point-of-interest threshold of Lin, Zhu, Alonso-Mora (T_POI = f*T_ho/d_bin).
///   This replaces the legacy `threshold_point` on the per-column NORMALISED histogram
///   (count / number of valid pixels of the column), whose meaning depended on the clutter
///   in the column: with a wall inside the sensing range behind a pedestrian the fraction
///   falls with range (peak 0.103 at 2 m, 0.045 at 5.2 m for threshold 0.03) and the
///   pedestrian is lost near 6 m, although the pedestrian itself looks the same.
///   Quantity tested: the smoothed cell value x kBlurRows (blurHistogram) = number of pixels
///   inside the +-4-bin (0.36 m) depth slab around the cell, smoothed over 5 columns. A slab
///   count (not the single-bin count) keeps the physical meaning for objects whose surface is
///   spread over several bins (the curved side of a body, a tilted face).
///   Line-sum test (`threshold_line`, sum of a run > k * its peak): removed from the decision.
///   It was a pixel-unit "not a single spike" test that was inactive at min_length 30 px and
///   is implied by the metric length test now (a run of >= L cells, each >= T_POI, cannot be
///   a one-column spike; a 1-px pole is smoothed to 5 columns < L(z) for z < 8 m).
///
/// Ground removal
///   Pixels whose 3D point lies less than `ground_z_max` above the ground plane are
///   excluded from the histogram AND from the per-column normalisation (otherwise the
///   floor, which is valid depth in every column, dilutes the obstacle fraction and
///   forms a "floor box" at z ~ 0; with counts instead of fractions only the first
///   reason is left: ground pixels are simply not counted). The ground plane comes from a camera->ground TF
///   (no hard-coded camera height), see GroundPlane.
#pragma once

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <unordered_map>
#include <vector>

#include <umap/box_geometry.h>
#include <umap/params.h>

namespace umap {

// ---------------------------------------------------------------------------
// Ground plane
// ---------------------------------------------------------------------------

/// Height of a camera-frame point p above the ground:  h = r . p + t_z.
/// r is the third row of the rotation ground<-camera and t_z the z translation
/// (minus the ground plane offset) of the transform ground<-camera.
struct GroundPlane {
    bool valid = false;
    double r[3] = {0.0, 0.0, 1.0};
    double t_z = 0.0;
};

/// Build a GroundPlane from the quaternion (qx,qy,qz,qw) and translation z of the
/// transform ground<-camera (i.e. the pose of the camera frame in the ground frame).
inline GroundPlane groundPlaneFromTf(double qx, double qy, double qz, double qw,
                                     double tz, double ground_z_offset = 0.0) {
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

/// Height [m] above the ground of the point seen at pixel (u,v) with depth z.
inline double pixelHeightAboveGround(const GroundPlane& g, double u, double v, double z,
                                     float fx, float fy, float px, float py) {
    return (g.r[0] * (u - px) / fx + g.r[1] * (v - py) / fy + g.r[2]) * z + g.t_z;
}

/// CV_8UC1 mask, 255 where the pixel is ground (valid depth and height < z_max).
inline cv::Mat groundMask(const cv::Mat& depth, float fx, float fy, float px, float py,
                          const GroundPlane& g, float ground_z_max) {
    cv::Mat mask = cv::Mat::zeros(depth.size(), CV_8UC1);
    if (!g.valid) return mask;
    for (int v = 0; v < depth.rows; ++v) {
        const float* d = depth.ptr<float>(v);
        uchar* m = mask.ptr<uchar>(v);
        const double ay = g.r[1] * (v - py) / fy + g.r[2];
        for (int u = 0; u < depth.cols; ++u) {
            const float z = d[u];
            if (!std::isfinite(z) || z <= 0.f) continue;
            const double h = (g.r[0] * (u - px) / fx + ay) * z + g.t_z;
            if (h < ground_z_max) m[u] = 255;
        }
    }
    return mask;
}

// ---------------------------------------------------------------------------
// Static-channel point cloud (voxel-downsampled depth points, camera frame)
// ---------------------------------------------------------------------------
//
// The planner's static channel (costmap -> half-spaces) is built from PERCEPTION only. The ground mask above already
// splits the depth pixels into ground / non-ground, so the same split gives the two inputs of a costmap obstacle layer:
//   non-ground points : marking + clearing (obstacles)
//   ground points     : clearing only (free floor seen by the camera; without them a cell marked by a point that has
//                       since moved away would only be cleared if a non-ground point happens to lie behind it)
// Points are the pinhole back-projection of valid pixels with min_z <= z <= max_z (axial depth), averaged per voxel
// (cubic voxels of side `voxel`, camera frame) so the cloud size is bounded by the surface area, not the pixel count.

/// Back-project the pixels with `ground_mask(v,u) != 0` equal to `want_ground` (an empty mask means "no ground":
/// every valid pixel is non-ground, no ground pixel exists) and average them per voxel.
/// @param stride  use every `stride`-th pixel in both directions
inline std::vector<cv::Point3f> depthVoxelPoints(const cv::Mat& depth, const cv::Mat& ground_mask, bool want_ground,
                                                 float fx, float fy, float px, float py, float min_z, float max_z,
                                                 float voxel, int stride = 1) {
    struct Acc { double x = 0, y = 0, z = 0; int n = 0; };
    std::unordered_map<long long, Acc> cells;
    std::vector<cv::Point3f> out;
    if (depth.empty() || voxel <= 0.f) return out;
    const bool use_mask = !ground_mask.empty();
    if (!use_mask && want_ground) return out;
    stride = std::max(1, stride);
    cells.reserve(4096);
    const float inv = 1.f / voxel;
    for (int v = 0; v < depth.rows; v += stride) {
        const float* d = depth.ptr<float>(v);
        const uchar* m = use_mask ? ground_mask.ptr<uchar>(v) : nullptr;
        for (int u = 0; u < depth.cols; u += stride) {
            const float z = d[u];
            if (!std::isfinite(z) || z < min_z || z > max_z || z <= 0.f) continue;
            if (use_mask && ((m[u] != 0) != want_ground)) continue;
            const float x = (u - px) * z / fx, y = (v - py) * z / fy;
            const long long key = (static_cast<long long>(std::floor(x * inv) + 4096) << 40) ^
                                  (static_cast<long long>(std::floor(y * inv) + 4096) << 20) ^
                                  static_cast<long long>(std::floor(z * inv) + 4096);
            Acc& a = cells[key];
            a.x += x; a.y += y; a.z += z; ++a.n;
        }
    }
    out.reserve(cells.size());
    for (const auto& kv : cells) {
        const Acc& a = kv.second;
        out.emplace_back(static_cast<float>(a.x / a.n), static_cast<float>(a.y / a.n), static_cast<float>(a.z / a.n));
    }
    return out;
}

// ---------------------------------------------------------------------------
// Histogram (U-map)
// ---------------------------------------------------------------------------

/// Bin width [m] of the U-map.
inline float binWidthM(const umapParams& p) { return (p.max_dist - p.min_dist) / static_cast<float>(p.hist_size); }

/// Centre depth [m] of histogram row `row`.
inline float rowDepthM(int row, const umapParams& p) { return p.min_dist + (row + 0.5f) * binWidthM(p); }

/// Number of rows of the smoothing kernel (blurHistogram) = size of the depth slab [bins].
constexpr int kBlurRows = 9;
/// Number of columns of the smoothing kernel (blurHistogram).
constexpr int kBlurCols = 5;

/// Column depth histogram: cell (bin, column) = number of valid pixels (finite, min_dist < z < max_dist,
/// not ground) of that column whose depth falls into that bin.
/// @param ground_mask CV_8UC1 (255 = ground, excluded) or empty (nothing excluded)
inline cv::Mat generateHistogram(const cv::Mat& depth, const cv::Mat& ground_mask, const umapParams& p) {
    cv::Mat hist_matrix = cv::Mat::zeros(p.hist_size, depth.cols, CV_32F);
    const bool use_mask = !ground_mask.empty();
    const float range = p.max_dist - p.min_dist;
    for (int row = 0; row < depth.rows; ++row) {
        const float* d = depth.ptr<float>(row);
        for (int col = 0; col < depth.cols; ++col) {
            const float z = d[col];
            if (!std::isfinite(z) || !(z > p.min_dist) || !(z < p.max_dist)) continue;
            if (use_mask && ground_mask.at<uchar>(row, col)) continue;
            const int bin = static_cast<int>((z - p.min_dist) / range * p.hist_size);
            if (bin >= 0 && bin < p.hist_size) hist_matrix.at<float>(bin, col) += 1.f;
        }
    }
    return hist_matrix;
}

/// Smooth the count histogram (Gaussian 5 columns x kBlurRows rows, sigma 10 = within 8% of a box filter,
/// normalised kernel) and scale by kBlurRows: the result is ~ the number of pixels in the +-4-bin slab.
inline void blurHistogram(cv::Mat& hist_matrix) {
    cv::GaussianBlur(hist_matrix, hist_matrix, cv::Size(kBlurCols, kBlurRows), 10, 10);
    hist_matrix *= static_cast<float>(kBlurRows);
}

// ---------------------------------------------------------------------------
// Line extraction
// ---------------------------------------------------------------------------

/// Minimum line length [px] for histogram row `row` (see file comment).
inline float minLineLengthPx(int row, const umapParams& p) {
    const float z = std::max(rowDepthM(row, p), 1e-3f);
    return std::max(static_cast<float>(p.min_length_floor_px), p.fx * p.min_width_m / z);
}

/// Minimum slab pixel count of a point of interest in histogram row `row`:
/// T_POI = fy * min_height_m / z_bin (see file comment).
inline float minPoiCount(int row, const umapParams& p) {
    const float z = std::max(rowDepthM(row, p), 1e-3f);
    return p.fy * p.min_height_m / z;
}

/// Horizontal line segment of the U-map (one row), with union-find style parent id.
struct UVSeg {
    cv::Rect bb;
    int id;
    int top_id;
    UVSeg(int _id, int row, int start_col, int end_col)
        : bb(cv::Point(start_col, row), cv::Point(end_col, row + 1)), id(_id), top_id(_id) {}
};

inline cv::Rect mergeRects(const cv::Rect& a, const cv::Rect& b) {
    const int left = std::min(a.x, b.x);
    const int top = std::min(a.y, b.y);
    const int right = std::max(a.x + a.width, b.x + b.width);
    const int bottom = std::max(a.y + a.height, b.y + b.height);
    return cv::Rect(left, top, right - left, bottom - top);
}

inline UVSeg mergeTwoSegs(UVSeg father, const UVSeg& son) {
    const int top = std::min(father.bb.tl().y, son.bb.tl().y);
    const int left = std::min(father.bb.tl().x, son.bb.tl().x);
    const int bottom = std::max(father.bb.br().y, son.bb.br().y);
    const int right = std::max(father.bb.br().x, son.bb.br().x);
    father.bb = cv::Rect(cv::Point2f(left, top), cv::Point2f(right, bottom));
    return father;
}

/// Optional horizontal merge of nearby boxes (`enable_horizontal_merge`, off in all
/// shipped configs). The gap is a pixel quantity in the legacy parameterisation
/// (merge_horizontal_gap / adaptive_merge_*), i.e. range dependent; kept unchanged,
/// see the report of 2026-11-07.
inline int computeAdaptiveMergeGap(const cv::Rect& first, const cv::Rect& second, const umapParams& p) {
    if (!p.enable_adaptive_horizontal_merge || p.hist_size <= 0) return p.merge_horizontal_gap;
    const float avg_row = 0.5f * ((first.y + first.height * 0.5f) + (second.y + second.height * 0.5f));
    const float ratio = std::max(0.0f, std::min(1.0f, avg_row / static_cast<float>(p.hist_size)));
    const float near_ratio = std::max(0.0f, std::min(1.0f, p.adaptive_merge_near_ratio));
    const float far_ratio = std::max(near_ratio, std::min(1.0f, p.adaptive_merge_far_ratio));
    const int min_gap = std::min(p.adaptive_merge_min_gap, p.adaptive_merge_max_gap);
    const int max_gap = std::max(p.adaptive_merge_min_gap, p.adaptive_merge_max_gap);
    if (ratio <= near_ratio) return max_gap;
    if (ratio >= far_ratio) return min_gap;
    const float tr = (ratio - near_ratio) / std::max(1e-6f, far_ratio - near_ratio);
    return static_cast<int>(std::round(max_gap - tr * static_cast<float>(max_gap - min_gap)));
}

inline bool shouldMergeUVBoxes(const cv::Rect& first, const cv::Rect& second, const umapParams& p) {
    const int first_right = first.x + first.width;
    const int second_right = second.x + second.width;
    int gap = 0;
    if (first_right < second.x) gap = second.x - first_right;
    else if (second_right < first.x) gap = first.x - second_right;
    if (gap > computeAdaptiveMergeGap(first, second, p)) return false;

    const int overlap_top = std::max(first.y, second.y);
    const int overlap_bottom = std::min(first.y + first.height, second.y + second.height);
    const int overlap_h = std::max(0, overlap_bottom - overlap_top);
    const int min_h = std::max(1, std::min(first.height, second.height));
    const float overlap_ratio = static_cast<float>(overlap_h) / static_cast<float>(min_h);
    const float row_gap = std::abs((first.y + first.height * 0.5f) - (second.y + second.height * 0.5f));
    return overlap_ratio >= p.merge_min_vertical_overlap_ratio || row_gap <= p.merge_max_row_gap;
}

inline void mergeNearbyUVBoxes(std::vector<cv::Rect>& boxes, const umapParams& p) {
    if (boxes.size() < 2) return;
    bool merged_in_pass = true;
    while (merged_in_pass) {
        merged_in_pass = false;
        std::vector<cv::Rect> merged;
        std::vector<bool> consumed(boxes.size(), false);
        for (size_t i = 0; i < boxes.size(); ++i) {
            if (consumed[i]) continue;
            cv::Rect current = boxes[i];
            consumed[i] = true;
            bool expanded = true;
            while (expanded) {
                expanded = false;
                for (size_t j = i + 1; j < boxes.size(); ++j) {
                    if (consumed[j]) continue;
                    if (shouldMergeUVBoxes(current, boxes[j], p)) {
                        current = mergeRects(current, boxes[j]);
                        consumed[j] = true;
                        merged_in_pass = true;
                        expanded = true;
                    }
                }
            }
            merged.push_back(current);
        }
        boxes = merged;
    }
}

/// Extract U-map boxes from the (blurred) count histogram: per row, runs of columns with
/// value >= minPoiCount(row) and length > minLineLengthPx(row); lines touching in
/// consecutive rows are grouped into one box. Same grouping as the legacy extract_bb.
inline std::vector<cv::Rect> extractUVBoxes(const cv::Mat& hist_matrix, const umapParams& p) {
    std::vector<std::vector<int>> mask(hist_matrix.rows, std::vector<int>(hist_matrix.cols, 0));
    int length_line = 0, seg_id = 0;
    std::vector<UVSeg> segs;

    for (int row = 0; row < hist_matrix.rows; row++) {
        const float min_len = minLineLengthPx(row, p);
        const float u_min = minPoiCount(row, p);
        for (int col = 0; col < hist_matrix.cols; col++) {
            const float v = hist_matrix.at<float>(row, col);
            if (v >= u_min) {
                length_line++;
            }
            if (v < u_min || col == hist_matrix.cols - 1) {
                col = (col == hist_matrix.cols - 1) ? col + 1 : col;  // end of row
                if (static_cast<float>(length_line) > min_len /*LINE_SUM_TEST*/) {
                    seg_id++;
                    segs.push_back(UVSeg(seg_id, row, col - length_line, col - 1));
                    for (int c = col - length_line; c < col; c++) mask[row][c] = seg_id;
                    if (row != 0) {
                        for (int c = col - length_line; c < col - 1; c++) {
                            if (mask[row - 1][c] != 0) {
                                if (segs[mask[row - 1][c] - 1].top_id < segs.back().top_id) {
                                    segs.back().top_id = segs[mask[row - 1][c] - 1].top_id;
                                } else {
                                    const int temp = segs[mask[row - 1][c] - 1].top_id;
                                    for (size_t b = 0; b < segs.size(); b++)
                                        segs[b].top_id = (segs[b].top_id == temp) ? segs.back().top_id : segs[b].top_id;
                                }
                            }
                        }
                    }
                }
                length_line = 0;
            }
        }
    }

    std::vector<cv::Rect> boxes;
    for (size_t b = 0; b < segs.size(); b++) {
        if (segs[b].id == segs[b].top_id) {
            for (size_t s = b + 1; s < segs.size(); s++)
                if (segs[s].top_id == segs[b].id) segs[b] = mergeTwoSegs(segs[b], segs[s]);
            if (segs[b].bb.area() >= 0) boxes.push_back(segs[b].bb);
        }
    }
    if (p.enable_horizontal_merge) mergeNearbyUVBoxes(boxes, p);
    return boxes;
}

/// Continuation of a U-map box past its left / right edge (V6, umap_continuation_censor).
///
/// A box edge is either the end of an object or a segmentation border. A long wall is cut into fragments: its U-map line is
/// diagonal, and a box ends where the line's runs in the next depth bins fall below the metric minimum length, although the wall
/// goes on. The leading edge of such a fragment is pinned to the segmentation border, not to the wall, so its centroid slides
/// along the wall with the camera (the same principle as the image-border truncation of SCOT-v2: a line end that is not a real
/// end carries no longitudinal information, Mertz et al. 2013).
///
/// Test, with the detector's own point-of-interest test and no new threshold: a side continues if a cell just beyond that edge of
/// the box is a point of interest (slab count >= minPoiCount of its row). "Just beyond" is the resolution of the smoothed
/// histogram: kBlurCols/2 columns (the smoothing cannot resolve a narrower gap) and the depth bins of the box widened by
/// kBlurRows/2 (the half height of the slab whose pixel count the point-of-interest test integrates), because the continuation of
/// a diagonal line lies in the neighbouring depth bins. Beyond the box edge in its own rows the runs are maximal by
/// construction, so only the neighbouring bins can show the continuation.
/// A free-standing object has no cell above the threshold next to its box. An object whose U-map blob touches a wall
/// (same depth, gap <= kBlurCols/2 columns) is flagged on that side; one that is a column run apart or in other depth bins is not.
struct UVContinuation {
    bool left = false;
    bool right = false;
};

/// @param hist  blurred count histogram (blurHistogram)
/// @param bb    box from extractUVBoxes. Its last column is bb.x + bb.width (extractUVBoxes builds the rect from the first and the
///              last column of the run, so the width excludes the last column).
inline UVContinuation uvBoxContinuation(const cv::Mat& hist, const cv::Rect& bb, const umapParams& p) {
    UVContinuation c;
    if (hist.empty() || hist.type() != CV_32F) return c;
    const int r0 = std::max(0, bb.y - kBlurRows / 2), r1 = std::min(hist.rows, bb.y + bb.height + kBlurRows / 2);
    const int first = bb.x, last = bb.x + bb.width;
    for (int k = 1; k <= kBlurCols / 2; ++k) {
        const int cl = first - k, cr = last + k;
        for (int r = r0; r < r1; ++r) {
            const float need = minPoiCount(r, p);
            if (cl >= 0 && cl < hist.cols && hist.at<float>(r, cl) >= need) c.left = true;
            if (cr >= 0 && cr < hist.cols && hist.at<float>(r, cr) >= need) c.right = true;
        }
    }
    return c;
}

// ---------------------------------------------------------------------------
// U-map box -> 3D box
// ---------------------------------------------------------------------------

/// Member pixels of a U-map box and the box's measured extent (A8).
///
/// The U-map rows of a box are widened by the smoothing (+-4 bins = +-0.16 m) and by the 1.3 factor of the
/// legacy code, so the bin range overstates the depth extent of the object (thickness 0.6-0.9 m for a
/// pedestrian, radius 0.3-0.43 m instead of 0.25 m). Instead the extent is taken from the raw depths of the
/// MEMBER pixels: the non-ground, valid pixels in the box's column span whose depth falls inside the box's
/// bin range [row*bin, (row+height)*bin].
///   d_front   = p10 of the member depths (robust nearest surface; ignores the first 10% outliers)
///   thickness = max( (p90 - p10) / 0.8 , min_thickness_m )
/// p10..p90 spans 80% of the pixels, so dividing by 0.8 is the unbiased range estimate for a uniformly
/// distributed depth surface (a slanted face, the curved side of a body). The back of an object is never
/// seen by a depth camera: the visible spread is only a lower bound on the thickness, and a body seen
/// head-on has almost none. `min_thickness_m` (default 0.40 m, body depth prior) is the floor, and half of
/// the resulting thickness is the offset from the front surface to the centroid (box_geometry.h).
/// y_up / y_down is the vertical pixel extent of all member pixels (ground excluded, hence the box starts at
/// ground_z_max above the floor).
struct BoxMembers {
    int y_up = 0, y_down = 0;
    float d_front = 0.f;    ///< [depth units of the image]
    float thickness = 0.f;  ///< depth extent [depth units], incl. the min_thickness_m floor
    int n = 0;              ///< number of member pixels
};

constexpr float kDepthPctLo = 0.10f, kDepthPctHi = 0.90f;
constexpr int kMinMemberPixels = 3;

/// @return false if the box has fewer than kMinMemberPixels member pixels or no vertical extent
inline bool boxMembers(const cv::Mat& depth, const cv::Mat& ground_mask, const cv::Rect& bb_U, const umapParams& p,
                       BoxMembers& out) {
    const float bw = binWidthM(p);
    const float d_lo = p.min_dist + bb_U.y * bw;
    const float d_hi = p.min_dist + (bb_U.y + bb_U.height) * bw;
    const int x_start = std::max(0, bb_U.x);
    const int x_end = std::min(depth.cols, bb_U.x + bb_U.width);
    const bool use_mask = !ground_mask.empty();
    std::vector<float> ds;
    int y_up = depth.rows, y_down = 0;
    for (int j = 0; j < depth.rows; j++) {
        const float* row = depth.ptr<float>(j);
        for (int i = x_start; i < x_end; i++) {
            const float d = row[i];
            if (!std::isfinite(d) || d < d_lo || d > d_hi) continue;
            if (use_mask && ground_mask.at<uchar>(j, i)) continue;
            ds.push_back(d);
            y_up = std::min(y_up, j);
            y_down = std::max(y_down, j);
        }
    }
    if (static_cast<int>(ds.size()) < kMinMemberPixels || !(y_up < y_down)) return false;
    auto pct = [&ds](float q) {
        const size_t k = std::min(ds.size() - 1, static_cast<size_t>(q * (ds.size() - 1) + 0.5f));
        std::nth_element(ds.begin(), ds.begin() + k, ds.end());
        return ds[k];
    };
    const float lo = pct(kDepthPctLo), hi = pct(kDepthPctHi);
    out.y_up = y_up;
    out.y_down = y_down;
    out.d_front = lo;
    out.thickness = std::max((hi - lo) / (kDepthPctHi - kDepthPctLo), p.min_thickness_m);
    out.n = static_cast<int>(ds.size());
    return true;
}

/// 3D boxes (camera optical frame) of all U-map boxes; non-physical ones are dropped.
/// ground_mask may be empty (no ground removal).
inline std::vector<BoxGeometry> boxes3DFromUVBoxes(const cv::Mat& depth, const cv::Mat& ground_mask,
                                                   const std::vector<cv::Rect>& boxes_U, const umapParams& p) {
    std::vector<BoxGeometry> out;
    for (const cv::Rect& bb : boxes_U) {
        BoxMembers m;
        if (!boxMembers(depth, ground_mask, bb, p, m)) continue;
        BoxGeometry g;
        if (!boxGeometryFromUVBox(bb.x, bb.width, m.y_up, m.y_down, m.d_front / p.depth_factor,
                                  (m.d_front + m.thickness) / p.depth_factor, p.fx, p.fy, p.px, p.py, g))
            continue;
        out.push_back(g);
    }
    return out;
}

/// Convenience: full detector on one depth frame (used by tests and the bag replay).
/// `ground` may be invalid (invalid -> no ground removal). Outputs the blurred histogram
/// and the U-map boxes; returns the 3D boxes.
inline std::vector<BoxGeometry> detect(const cv::Mat& depth, const GroundPlane& ground, const umapParams& p,
                                       cv::Mat* hist_out = nullptr, std::vector<cv::Rect>* boxes_U_out = nullptr) {
    cv::Mat gm;
    if (p.ground_removal && ground.valid) gm = groundMask(depth, p.fx, p.fy, p.px, p.py, ground, p.ground_z_max);
    cv::Mat hist = generateHistogram(depth, gm, p);
    blurHistogram(hist);
    const std::vector<cv::Rect> boxes_U = extractUVBoxes(hist, p);
    if (hist_out) *hist_out = hist;
    if (boxes_U_out) *boxes_U_out = boxes_U;
    return boxes3DFromUVBoxes(depth, gm, boxes_U, p);
}

}  // namespace umap
