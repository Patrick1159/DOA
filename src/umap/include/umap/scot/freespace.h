// freespace.h -- online free-space evidence for the SCOT v2 mover test (ROS-free, Eigen + STL only).
//
// A rolling 3-D voxel map in the odom frame, built by ray casting the depth image the tracker
// already buffers. It keeps, per voxel,
//   * Dynablox-style "ever-free" state (Schmid et al., RA-L 2023, arXiv 2304.10049 sec. IV):
//     free for tau_w consecutive frames AND all 26 neighbours free for tau_w frames; revoked when
//     the voxel is hit tau_w frames in a row;
//   * an "occupied run" with its start time (hysteresis: on at the first hit, off after tau_w
//     consecutive free frames).
// Per detection, classify() reports which of its voxels are ever-free (dynamic evidence), which
// belong to an occupied run of >= tau_w hits (candidate static evidence, resolved per track by the
// TrackStore with the footprint history) and which are unknown (no evidence).
// classify() must be called BEFORE integrate() of the same frame, so a detection is judged against
// what was known before it was seen.
//
// No clearing on no-return pixels (NaN / inf / 0 / beyond depth_max): conservative.
#pragma once

#include <umap/scot/visibility.h>

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace scot {

struct FreeSpaceParams {
  double voxel = 0.20;        ///< [m] Dynablox / Voxblox voxel size
  int tau_w = 5;              ///< [frames] Dynablox temporal window
  double floor_z = 0.0;       ///< [m] odom z of the floor
  double band_lo = 0.10;      ///< [m] above floor: lowest voxel layer starts here
  double band_hi = 2.10;      ///< [m] above floor: top of the voxel band
  double grid_xy = 24.0;      ///< [m] side of the rolling ring-buffer grid
  int ray_stride = 0;         ///< [px] 0 = derived: max(1, floor(voxel * fx / depth_max))
  int det_stride = 2;         ///< [px] pixel step inside a detection box
  double depth_min = 0.3, depth_max = 7.0;  ///< [m] axial depth accepted as a return
};

/// Track-independent evidence of one detection.
struct FsDetEvidence {
  bool valid = false;  ///< false: no 2D box, no depth image, or no voxel in the counting band
  int n_vox = 0, n_free = 0, n_unknown = 0;
  /// (column key, start time of the voxel's occupied run) of occupied-run voxels with >= tau_w hits
  std::vector<std::pair<int64_t, double> > occ;
};

/// Column key of GLOBAL voxel indices (ix, iy).
inline int64_t columnKey(int ix, int iy) {
  return (static_cast<int64_t>(ix) << 32) | static_cast<int64_t>(static_cast<uint32_t>(iy));
}

struct FsStats {
  long rays = 0;            ///< rays cast in the latest integrate()
  long vox_touched = 0;     ///< voxels updated in the latest integrate()
  long ever_free_total = 0; ///< ever-free voxels in the map now
};

class FreeSpaceMap {
 public:
  struct Voxel {
    int32_t ix = std::numeric_limits<int32_t>::min(), iy = 0, iz = 0;  ///< global tag (iz = band layer)
    double t_occ_start = 0.0;
    uint32_t last_frame = 0;
    uint16_t hits_in_run = 0;
    uint8_t free_run = 0, hit_run = 0;
    uint8_t last_kind = 0;  ///< 1 pass, 2 hit (this frame)
    bool ever_free = false, occ = false;
  };

  FreeSpaceMap() { configure(FreeSpaceParams()); }
  explicit FreeSpaceMap(const FreeSpaceParams& p) { configure(p); }

  void configure(const FreeSpaceParams& p) {
    p_ = p;
    nxy_ = std::max(8, static_cast<int>(std::lround(p_.grid_xy / p_.voxel)));
    nz_ = std::max(3, static_cast<int>(std::lround((p_.band_hi - p_.band_lo) / p_.voxel)));
    z0_ = p_.floor_z + p_.band_lo;
    vox_.assign(static_cast<std::size_t>(nxy_) * static_cast<std::size_t>(nxy_) * static_cast<std::size_t>(nz_), Voxel());
    touched_.clear();
    frame_ = 0;
    stats_ = FsStats();
  }

  void reset() { configure(p_); }

  const FreeSpaceParams& params() const { return p_; }
  int layers() const { return nz_; }
  const FsStats& stats() const { return stats_; }

  /// Ray stride actually used for a camera with focal length fx.
  int rayStride(const Pinhole& cam) const {
    if (p_.ray_stride > 0) return p_.ray_stride;
    return std::max(1, static_cast<int>(std::floor(p_.voxel * cam.fx / p_.depth_max)));
  }

  /// Voxel state at global indices (ix, iy, layer iz); nullptr if unknown (tag mismatch / out of band).
  const Voxel* at(int ix, int iy, int iz) const {
    if (iz < 0 || iz >= nz_) return nullptr;
    const Voxel& v = vox_[slot(ix, iy, iz)];
    return (v.ix == ix && v.iy == iy && v.iz == iz) ? &v : nullptr;
  }
  int ixOf(double x) const { return static_cast<int>(std::floor(x / p_.voxel)); }
  int izOf(double z) const { return static_cast<int>(std::floor((z - z0_) / p_.voxel)); }

  /// Integrate one depth frame (camera optical frame -> odom by R, t).
  void integrate(const DepthView& d, const Pinhole& cam, const Eigen::Matrix3d& R, const Eigen::Vector3d& t,
                 double stamp) {
    stats_.rays = 0;
    stats_.vox_touched = 0;
    ++frame_;
    touched_.clear();
    if (!d.valid()) return;
    const int s = rayStride(cam);
    for (int v = s / 2; v < d.height; v += s) {
      const float* row = d.data + static_cast<std::size_t>(v) * static_cast<std::size_t>(d.stride);
      for (int u = s / 2; u < d.width; u += s) {
        const double z = row[u];
        if (!std::isfinite(z) || !(z >= p_.depth_min) || !(z < p_.depth_max)) continue;
        const Eigen::Vector3d pc((u - cam.cx) / cam.fx * z, (v - cam.cy) / cam.fy * z, z);
        trace(t, R * pc + t);
        ++stats_.rays;
      }
    }
    // update every touched voxel once
    for (std::size_t k = 0; k < touched_.size(); ++k) {
      Voxel& vx = vox_[touched_[k]];
      if (vx.last_kind == 2) {  // hit
        if (vx.hit_run < 255) ++vx.hit_run;
        vx.free_run = 0;
        if (vx.hits_in_run < 65535) ++vx.hits_in_run;
        if (!vx.occ) {
          vx.occ = true;
          vx.t_occ_start = stamp;
          vx.hits_in_run = 1;
        }
        if (vx.hit_run >= p_.tau_w && vx.ever_free) {
          vx.ever_free = false;
          --stats_.ever_free_total;
        }
      } else {  // pass
        if (vx.free_run < 255) ++vx.free_run;
        vx.hit_run = 0;
        if (vx.occ && vx.free_run >= p_.tau_w) {
          vx.occ = false;
          vx.hits_in_run = 0;
        }
      }
    }
    for (std::size_t k = 0; k < touched_.size(); ++k) {
      Voxel& vx = vox_[touched_[k]];
      if (vx.free_run >= p_.tau_w && !vx.ever_free && neighboursFree(vx)) {
        vx.ever_free = true;
        ++stats_.ever_free_total;
      }
    }
    stats_.vox_touched = static_cast<long>(touched_.size());
  }

  /// Classify the voxels of one detection: pixels of the box (step det_stride) whose depth lies in
  /// [depth_lo, depth_hi]. Call before integrate() of the same frame.
  FsDetEvidence classify(const DepthView& d, const Pinhole& cam, const Eigen::Matrix3d& R,
                         const Eigen::Vector3d& t, int bx, int by, int bw, int bh, double depth_lo,
                         double depth_hi) const {
    FsDetEvidence ev;
    if (!d.valid() || bw <= 0 || bh <= 0) return ev;
    const int u0 = std::max(0, bx), u1 = std::min(d.width - 1, bx + bw - 1);
    const int v0 = std::max(0, by), v1 = std::min(d.height - 1, by + bh - 1);
    const int s = std::max(1, p_.det_stride);
    const double zlo = p_.floor_z + p_.band_lo + p_.voxel, zhi = p_.floor_z + p_.band_hi - p_.voxel;
    std::vector<std::pair<int64_t, int> > vv;  // (column key, iz)
    vv.reserve(static_cast<std::size_t>(((u1 - u0) / s + 1) * ((v1 - v0) / s + 1)));
    for (int v = v0; v <= v1; v += s) {
      const float* row = d.data + static_cast<std::size_t>(v) * static_cast<std::size_t>(d.stride);
      for (int u = u0; u <= u1; u += s) {
        const double z = row[u];
        if (!std::isfinite(z) || !(z > 0.0) || z < depth_lo || z > depth_hi) continue;
        const Eigen::Vector3d po = R * Eigen::Vector3d((u - cam.cx) / cam.fx * z, (v - cam.cy) / cam.fy * z, z) + t;
        if (!(po.z() >= zlo && po.z() < zhi)) continue;
        vv.push_back(std::make_pair(columnKey(ixOf(po.x()), ixOf(po.y())), izOf(po.z())));
      }
    }
    std::sort(vv.begin(), vv.end());
    vv.erase(std::unique(vv.begin(), vv.end()), vv.end());
    for (std::size_t k = 0; k < vv.size(); ++k) {
      const int ix = static_cast<int32_t>(vv[k].first >> 32);
      const int iy = static_cast<int32_t>(static_cast<uint32_t>(vv[k].first & 0xffffffffLL));
      ++ev.n_vox;
      const Voxel* vx = at(ix, iy, vv[k].second);
      if (vx != nullptr && vx->ever_free) ++ev.n_free;
      else if (vx != nullptr && vx->occ && vx->hits_in_run >= p_.tau_w)
        ev.occ.push_back(std::make_pair(vv[k].first, vx->t_occ_start));
      else ++ev.n_unknown;
    }
    ev.valid = ev.n_vox > 0;
    return ev;
  }

 private:
  std::size_t slot(int ix, int iy, int iz) const {
    const int mx = ((ix % nxy_) + nxy_) % nxy_, my = ((iy % nxy_) + nxy_) % nxy_;
    return (static_cast<std::size_t>(mx) * static_cast<std::size_t>(nxy_) + static_cast<std::size_t>(my)) *
               static_cast<std::size_t>(nz_) + static_cast<std::size_t>(iz);
  }

  // touch voxel (ix, iy, iz): kind 1 pass, 2 hit; out-of-band layers are ignored
  void touch(int ix, int iy, int iz, int kind) {
    if (iz < 0 || iz >= nz_) return;
    const std::size_t sl = slot(ix, iy, iz);
    Voxel& vx = vox_[sl];
    if (vx.ix != ix || vx.iy != iy || vx.iz != iz) {  // stale or never used: unknown, reset on write
      if (vx.ever_free) --stats_.ever_free_total;
      vx = Voxel();
      vx.ix = ix;
      vx.iy = iy;
      vx.iz = iz;
    }
    if (vx.last_frame != frame_) {
      vx.last_frame = frame_;
      vx.last_kind = static_cast<uint8_t>(kind);
      touched_.push_back(sl);
    } else if (kind == 2) {
      vx.last_kind = 2;  // a hit wins over a pass within one frame
    }
  }

  // Amanatides-Woo traversal from o to e (odom): voxels before the end voxel are passes, the end
  // voxel is a hit.
  void trace(const Eigen::Vector3d& o, const Eigen::Vector3d& e) {
    const double inv = 1.0 / p_.voxel;
    const double ax = o.x() * inv, ay = o.y() * inv, az = (o.z() - z0_) * inv;
    const double bx = e.x() * inv, by = e.y() * inv, bz = (e.z() - z0_) * inv;
    int ix = static_cast<int>(std::floor(ax)), iy = static_cast<int>(std::floor(ay)), iz = static_cast<int>(std::floor(az));
    const int ex = static_cast<int>(std::floor(bx)), ey = static_cast<int>(std::floor(by)), ez = static_cast<int>(std::floor(bz));
    const double dx = bx - ax, dy = by - ay, dz = bz - az;
    const int sx = dx > 0 ? 1 : -1, sy = dy > 0 ? 1 : -1, sz = dz > 0 ? 1 : -1;
    const double inf = std::numeric_limits<double>::infinity();
    double tx = dx != 0.0 ? ((dx > 0 ? (ix + 1) - ax : ax - ix) / std::fabs(dx)) : inf;
    double ty = dy != 0.0 ? ((dy > 0 ? (iy + 1) - ay : ay - iy) / std::fabs(dy)) : inf;
    double tz = dz != 0.0 ? ((dz > 0 ? (iz + 1) - az : az - iz) / std::fabs(dz)) : inf;
    const double ddx = dx != 0.0 ? 1.0 / std::fabs(dx) : inf;
    const double ddy = dy != 0.0 ? 1.0 / std::fabs(dy) : inf;
    const double ddz = dz != 0.0 ? 1.0 / std::fabs(dz) : inf;
    const int max_steps = std::abs(ex - ix) + std::abs(ey - iy) + std::abs(ez - iz) + 2;
    for (int n = 0; n < max_steps && !(ix == ex && iy == ey && iz == ez); ++n) {
      touch(ix, iy, iz, 1);
      if (tx <= ty && tx <= tz) { ix += sx; tx += ddx; }
      else if (ty <= tz) { iy += sy; ty += ddy; }
      else { iz += sz; tz += ddz; }
    }
    touch(ex, ey, ez, 2);
  }

  bool neighboursFree(const Voxel& c) const {
    for (int a = -1; a <= 1; ++a)
      for (int b = -1; b <= 1; ++b)
        for (int h = -1; h <= 1; ++h) {
          if (a == 0 && b == 0 && h == 0) continue;
          const Voxel* n = at(c.ix + a, c.iy + b, c.iz + h);  // out-of-band layers: nullptr -> fail
          if (n == nullptr || n->free_run < p_.tau_w || n->occ) return false;
        }
    return true;
  }

  FreeSpaceParams p_;
  int nxy_ = 120, nz_ = 10;
  double z0_ = 0.1;
  std::vector<Voxel> vox_;
  std::vector<std::size_t> touched_;
  uint32_t frame_ = 0;
  FsStats stats_;
};

}  // namespace scot
