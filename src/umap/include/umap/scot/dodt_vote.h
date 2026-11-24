// dodt_vote.h -- DODT's point-level dynamic classification as an alternative mover test of the SCOT v2
// tracker (mover_test: dodt_vote). ROS-free, Eigen + STL only.
//
// Transcription of the classification of DODT (Xu et al., onboard_detector, commit 4b4be99e),
// include/onboard_detector/dynamicDetector.cpp, dynamicDetector::classificationCB (lines 644-760) and
// isInFov (lines 1906-1925). Every rule below carries the upstream line numbers. One history entry per
// associated frame of a track (DODT: boxHist_[i][k] / pcHist_[i][k] / positionHist_ / orientationHist_,
// index 0 = current frame).
//
//   gap  = min(history size - 1, frame_skip)                                  [dynamicDetector.cpp:662-668]
//   force dynamic: > force_range entries and >= force_frames of the entries 1..force_range already
//          dynamic -> dynamic, no voting this frame                          [dynamicDetector.cpp:673-687]
//   Vbox = (box position now - box position gap frames ago) / (dt * gap)     [dynamicDetector.cpp:698-700]
//   Vkf  = KF velocity of the box                                              [dynamicDetector.cpp:701-702]
//   per current point (world frame):
//     skip if outside the FOV of the camera pose `gap` frames ago             [dynamicDetector.cpp:708-712]
//     else nearest point of the cloud `gap` frames ago (distance < 2 m);
//          Vcur = displacement / (dt * gap), z = 0                            [dynamicDetector.cpp:714-723]
//     velSim = Vcur.Vbox / (|Vcur||Vbox|); skip if velSim < 0                 [dynamicDetector.cpp:724-729]
//     else vote if |Vcur| > dynamic_velocity_threshold                        [dynamicDetector.cpp:731-733]
//   candidate: voteRatio >= dynamic_voting_threshold && |Vkf| >= dynamic_velocity_threshold &&
//          numSkip / numPoints < maximum_skip_ratio   (numPoints = points minus skipped ones, so the
//          ratio is skipped / used)                                           [dynamicDetector.cpp:739-746]
//   dynamic: candidate in each of the last dynamic_consistency_threshold entries (needs that many
//          entries)                                                           [dynamicDetector.cpp:746-760]
//
// Deviations from the upstream code (each one stated in the report):
//   1. Time base: Vcur / Vbox divide by the real stamp difference of the two history entries instead of
//      dt * gap. Identical when no frame is missed (DODT drops a box's history when it is unmatched, so
//      its entries are always consecutive frames; a SCOT track may coast and keep its history).
//   2. Camera pose per history entry (position + orientation stored with the entry). Upstream keeps
//      positionHist_/orientationHist_ in updatePoseHist (lines 1953-1962), which never grows past
//      frame_skip entries and is read at index frame_skip (out of range); the intended semantics is the
//      pose of the frame the earlier cloud was taken in.
//   3. A current point with no earlier point within 2 m: upstream leaves nearestVect uninitialised;
//      here Vcur = 0 (the point is counted as used, does not vote).
//   4. CASE I (YOLO says "human", lines 654-659) does not exist in SCOT and is not implemented.
//   5. gap = 0 (first entry of a track): upstream divides by zero and gets NaN velocities, no vote;
//      here the frame is reported as not evaluated (candidate = false).
#pragma once

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
#include <limits>
#include <unordered_map>
#include <utility>
#include <vector>

#include <umap/scot/visibility.h>

namespace scot {

/// Parameters of the DODT classification. Defaults = the values of the Arena DODT baseline
/// (simulation_framework/src/bf_baselines/config/detector_param_arena.yaml), which equal the upstream
/// detector_param.yaml except dynamic_consistency_threshold (1 in both yamls, upstream code default 3)
/// and the depth limit / dt (see config/scot_tracker.yaml for the file:line of every value).
struct DodtVoteParams {
  int frame_skip = 5;              ///< frame_skip                          (arena yaml:66)
  double vel_thresh = 0.15;        ///< dynamic_velocity_threshold [m/s]    (arena yaml:67)
  double vote_thresh = 0.8;        ///< dynamic_voting_threshold            (arena yaml:68)
  double max_skip_ratio = 0.5;     ///< maximum_skip_ratio                  (arena yaml:69)
  int force_frames = 10;           ///< frames_force_dynamic                (arena yaml:70)
  int force_range = 30;            ///< frames_force_dynamic_check_range    (arena yaml:71)
  int consistency = 1;             ///< dynamic_consistency_threshold       (arena yaml:72)
  double dt = 0.0666666667;        ///< [s] time_difference, nominal frame period (arena yaml:35); only used to
                                   ///<     validate a history gap, the velocities use the real stamps
  double fov_htan_deg = 42.0;      ///< [deg] isInFov horizontal half angle (dynamicDetector.cpp:1924, hard-coded)
  double fov_vtan_deg = 28.0;      ///< [deg] isInFov vertical half angle (dynamicDetector.cpp:1924, hard-coded)
  double fov_depth_max = 5.0;      ///< [m] depth_max_value (arena yaml:15; isInFov uses depthMaxValue_)
};

/// One associated frame of a track.
struct DvEntry {
  double t = 0.0;                                          ///< [s] sensor stamp
  Eigen::Vector3d cam_pos = Eigen::Vector3d::Zero();       ///< camera optical-frame origin in odom
  Eigen::Matrix3d cam_rot = Eigen::Matrix3d::Identity();   ///< optical -> odom rotation
  std::vector<Eigen::Vector3d> pts;                        ///< member points, odom (cleared beyond frame_skip)
  Eigen::Vector3d box = Eigen::Vector3d::Zero();           ///< box position: KF x, y after the update, detection z
  bool candidate = false;                                  ///< is_dynamic_candidate
  bool dynamic = false;                                    ///< is_dynamic
};

typedef std::deque<DvEntry> DvHistory;                     ///< front = newest (index 0 = current frame)

struct DvResult {
  bool evaluated = false;   ///< voting ran (history has >= 2 entries and the force rule did not fire)
  bool forced = false;      ///< dynamic by the force rule
  int gap = 0;
  int n_pts = 0;            ///< current member points
  int n_eff = 0;            ///< numPoints: points left after the skips
  int n_skip = 0;           ///< numSkip
  int votes = 0;
  double vote_ratio = 0.0;
  double skip_ratio = 0.0;  ///< numSkip / numPoints (upstream definition)
  double v_kf = 0.0;        ///< |Vkf| [m/s]
  int consist = 0;          ///< candidate count over the last `consistency` entries
  bool candidate = false;
  bool dynamic = false;
};

/// isInFov of DODT (dynamicDetector.cpp:1906-1925, tan test line 1924). Note the abs() of the depth component, as upstream.
inline bool dodtInFov(const DodtVoteParams& p, const Eigen::Vector3d& cam_pos, const Eigen::Matrix3d& cam_rot,
                      const Eigen::Vector3d& point) {
  const Eigen::Vector3d cam_ray = cam_rot.transpose() * (point - cam_pos);
  const double rx = std::fabs(cam_ray.x()), ry = std::fabs(cam_ray.y()), rz = std::fabs(cam_ray.z());
  const double htan = rx / rz, vtan = ry / rz;
  const double pi = 3.1415926;  // as upstream
  return htan < std::tan(p.fov_htan_deg * pi / 180.0) && vtan < std::tan(p.fov_vtan_deg * pi / 180.0) &&
         rz < p.fov_depth_max;
}

/// Exact nearest-neighbour search within `radius` (strict <) on a uniform hash grid.
class DvNearest {
 public:
  DvNearest(const std::vector<Eigen::Vector3d>& pts, double cell = 0.25) : pts_(pts), cell_(cell) {
    for (std::size_t i = 0; i < pts.size(); ++i) grid_[key(cell_idx(pts[i].x()), cell_idx(pts[i].y()), cell_idx(pts[i].z()))].push_back(static_cast<int>(i));
  }
  /// Index of the nearest point at distance < radius, -1 if none.
  int nearest(const Eigen::Vector3d& q, double radius, double* dist_out) const {
    double best = radius;
    int bi = -1;
    if (grid_.empty()) return bi;
    const int cx = cell_idx(q.x()), cy = cell_idx(q.y()), cz = cell_idx(q.z());
    const int rmax = static_cast<int>(std::ceil(radius / cell_)) + 1;
    for (int r = 0; r <= rmax; ++r) {
      for (int a = -r; a <= r; ++a)
        for (int b = -r; b <= r; ++b)
          for (int c = -r; c <= r; ++c) {
            if (std::max(std::abs(a), std::max(std::abs(b), std::abs(c))) != r) continue;
            const std::unordered_map<int64_t, std::vector<int> >::const_iterator it = grid_.find(key(cx + a, cy + b, cz + c));
            if (it == grid_.end()) continue;
            for (std::size_t k = 0; k < it->second.size(); ++k) {
              const double d = (q - pts_[static_cast<std::size_t>(it->second[k])]).norm();
              if (d < best) {
                best = d;
                bi = it->second[k];
              }
            }
          }
      if (bi >= 0 && best <= r * cell_) break;  // every point of a farther ring is at least r*cell_ away
    }
    if (dist_out != nullptr) *dist_out = best;
    return bi;
  }

 private:
  int cell_idx(double v) const { return static_cast<int>(std::floor(v / cell_)); }
  static int64_t key(int a, int b, int c) {
    return (static_cast<int64_t>(a & 0x1fffff) << 42) | (static_cast<int64_t>(b & 0x1fffff) << 21) | static_cast<int64_t>(c & 0x1fffff);
  }
  const std::vector<Eigen::Vector3d>& pts_;
  double cell_;
  std::unordered_map<int64_t, std::vector<int> > grid_;
};

/// Classify the newest entry hist[0] (already pushed, flags false). Sets hist[0].candidate / dynamic and
/// returns the diagnostics. v_kf = KF velocity (x, y) of the track after this frame's update.
inline DvResult dodtClassify(DvHistory& hist, const DodtVoteParams& p, const Eigen::Vector2d& v_kf) {
  DvResult out;
  if (hist.empty()) return out;
  out.n_pts = static_cast<int>(hist[0].pts.size());
  out.v_kf = v_kf.norm();
  // CASE II: short history (dynamicDetector.cpp:662-668)
  const int gap = (static_cast<int>(hist.size()) < p.frame_skip + 1) ? static_cast<int>(hist.size()) - 1 : p.frame_skip;
  out.gap = gap;
  // CASE III: force dynamic (dynamicDetector.cpp:673-687)
  if (static_cast<int>(hist.size()) > p.force_range) {
    int n = 0;
    for (int j = 1; j < p.force_range + 1; ++j)
      if (hist[static_cast<std::size_t>(j)].dynamic) ++n;
    if (n >= p.force_frames) {
      hist[0].dynamic = true;
      out.forced = true;
      out.dynamic = true;
      return out;
    }
  }
  if (gap < 1) return out;  // deviation 5
  const DvEntry& cur = hist[0];
  const DvEntry& prev = hist[static_cast<std::size_t>(gap)];
  const double dtg = cur.t - prev.t;  // deviation 1 (upstream: dt * gap)
  if (!(dtg > 1e-6)) return out;
  out.evaluated = true;
  const Eigen::Vector3d v_box = (cur.box - prev.box) / dtg;  // [698-700], includes z as upstream
  int num_points = out.n_pts, num_skip = 0, votes = 0;
  const DvNearest nn(prev.pts);
  for (std::size_t j = 0; j < cur.pts.size(); ++j) {
    if (!dodtInFov(p, prev.cam_pos, prev.cam_rot, cur.pts[j])) {  // [708-712]
      ++num_skip;
      --num_points;
      continue;
    }
    double dist = 2.0;
    const int k = nn.nearest(cur.pts[j], 2.0, &dist);  // [714-722]
    Eigen::Vector3d v_cur = (k >= 0) ? Eigen::Vector3d((cur.pts[j] - prev.pts[static_cast<std::size_t>(k)]) / dtg) : Eigen::Vector3d::Zero();
    v_cur.z() = 0.0;  // [723]
    const double vel_sim = v_cur.dot(v_box) / (v_cur.norm() * v_box.norm());  // [724]; NaN if either is 0
    if (vel_sim < 0) {  // [726-729]
      ++num_skip;
      --num_points;
    } else if (v_cur.norm() > p.vel_thresh) {  // [731-733]
      ++votes;
    }
  }
  out.n_eff = num_points;
  out.n_skip = num_skip;
  out.votes = votes;
  out.vote_ratio = (num_points > 0) ? double(votes) / double(num_points) : 0.0;  // [739]
  out.skip_ratio = double(num_skip) / double(num_points);  // inf / NaN for num_points = 0, as upstream
  if (out.vote_ratio >= p.vote_thresh && out.v_kf >= p.vel_thresh && out.skip_ratio < p.max_skip_ratio) {  // [746]
    hist[0].candidate = true;
    out.candidate = true;
    int count = 0;
    if (static_cast<int>(hist.size()) >= p.consistency)  // [750-756]
      for (int j = 0; j < p.consistency; ++j)
        if (hist[static_cast<std::size_t>(j)].candidate) ++count;
    out.consist = count;
    if (count == p.consistency) {  // [757-761]
      hist[0].dynamic = true;
      out.dynamic = true;
    }
  }
  return out;
}

/// Push a new entry (newest at the front) and bound the history: clouds are kept for the entries a
/// comparison can reach (index <= frame_skip), flags for the force-dynamic window (force_range + 1).
inline void dvPush(DvHistory& hist, const DodtVoteParams& p, DvEntry e) {
  hist.push_front(std::move(e));
  const std::size_t keep = static_cast<std::size_t>(std::max(p.force_range + 1, std::max(p.frame_skip + 1, p.consistency)));
  while (hist.size() > keep) hist.pop_back();
  for (std::size_t k = static_cast<std::size_t>(p.frame_skip) + 1; k < hist.size(); ++k)
    if (!hist[k].pts.empty()) std::vector<Eigen::Vector3d>().swap(hist[k].pts);
}

/// Member points of a detection in odom: depth pixels of the 2D box (step `stride`, DODT depth_skip_pixel)
/// whose axial depth lies in [depth_lo, depth_hi] and whose odom z >= z_min (ground cut), voxel-averaged
/// on a grid of side `voxel` (umap static_cloud_voxel_m) so the nearest-neighbour clouds stay small.
inline std::vector<Eigen::Vector3d> dodtBoxPoints(const DepthView& d, const Pinhole& cam, const Eigen::Matrix3d& R,
                                                  const Eigen::Vector3d& t, int bx, int by, int bw, int bh,
                                                  double depth_lo, double depth_hi, double z_min, int stride,
                                                  double voxel) {
  std::vector<Eigen::Vector3d> out;
  if (!d.valid() || bw <= 0 || bh <= 0) return out;
  const int u0 = std::max(0, bx), u1 = std::min(d.width - 1, bx + bw - 1);
  const int v0 = std::max(0, by), v1 = std::min(d.height - 1, by + bh - 1);
  const int s = std::max(1, stride);
  std::vector<std::pair<int64_t, Eigen::Vector3d> > raw;
  for (int v = v0; v <= v1; v += s) {
    const float* row = d.data + static_cast<std::size_t>(v) * static_cast<std::size_t>(d.stride);
    for (int u = u0; u <= u1; u += s) {
      const double z = row[u];
      if (!std::isfinite(z) || !(z > 0.0) || z < depth_lo || z > depth_hi) continue;
      const Eigen::Vector3d po = R * Eigen::Vector3d((u - cam.cx) / cam.fx * z, (v - cam.cy) / cam.fy * z, z) + t;
      if (!(po.z() >= z_min)) continue;
      const int64_t k = (static_cast<int64_t>(static_cast<int32_t>(std::floor(po.x() / voxel)) & 0x1fffff) << 42) |
                        (static_cast<int64_t>(static_cast<int32_t>(std::floor(po.y() / voxel)) & 0x1fffff) << 21) |
                        static_cast<int64_t>(static_cast<int32_t>(std::floor(po.z() / voxel)) & 0x1fffff);
      raw.push_back(std::make_pair(k, po));
    }
  }
  std::sort(raw.begin(), raw.end(), [](const std::pair<int64_t, Eigen::Vector3d>& a, const std::pair<int64_t, Eigen::Vector3d>& b) { return a.first < b.first; });
  for (std::size_t i = 0; i < raw.size();) {
    std::size_t j = i;
    Eigen::Vector3d sum = Eigen::Vector3d::Zero();
    while (j < raw.size() && raw[j].first == raw[i].first) sum += raw[j++].second;
    out.push_back(sum / static_cast<double>(j - i));
    i = j;
  }
  return out;
}

}  // namespace scot
