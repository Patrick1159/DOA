// Build: g++ -std=c++14 -O2 -Wall -Wextra -isystem <eigen-3.3.7> -Isrc/umap/include src/umap/test/freespace_test.cpp -o /tmp/freespace_test && /tmp/freespace_test
// Standalone tests for umap/scot/freespace.h and the free-space evidence in track_store.h
// (no gtest, no ROS). Exit code != 0 if any test fails. Plan: .planning/2026-11-21-freespace-evidence/plan.md sec. 5.
#include <umap/scot/freespace.h>
#include <umap/scot/track_store.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <string>
#include <vector>

using namespace scot;
using Eigen::Matrix3d;
using Eigen::Vector2d;
using Eigen::Vector3d;

static int g_fail = 0;
static void report(const char* name, bool ok, const char* detail = "") {
  std::printf("%s  %s  %s\n", ok ? "PASS" : "FAIL", name, detail);
  if (!ok) ++g_fail;
}
static std::string fmt(const char* f, double a = 0, double b = 0, double c = 0, double d = 0) {
  char buf[256];
  std::snprintf(buf, sizeof buf, f, a, b, c, d);
  return buf;
}

// ------------------------------------------------------------------ synthetic world / camera
static const int W = 640, H = 480;
static const double FX = 337.2, CX = 320.5, CY = 240.5;
static const double CAM_H = 0.55, WALL_Y = 2.3, DT = 1.0 / 15.0;

static Pinhole camModel() {
  Pinhole c;
  c.fx = FX; c.fy = FX; c.cx = CX; c.cy = CY;
  return c;
}
// optical (x right, y down, z forward) -> odom for a camera looking along +x
static Matrix3d optToOdom() {
  Matrix3d R;
  R << 0, 0, 1, -1, 0, 0, 0, -1, 0;
  return R;
}
struct Box {
  Vector3d lo, hi;
};
static Box mkBox(double cx, double cy, double dx, double dy, double h) {
  Box b;
  b.lo = Vector3d(cx - 0.5 * dx, cy - 0.5 * dy, 0.0);
  b.hi = Vector3d(cx + 0.5 * dx, cy + 0.5 * dy, h);
  return b;
}

// Extra structure of the synthetic world. Without a back wall / ceiling most rays leave the sensor range
// and are "no return" (no clearing), exactly as in an open corridor.
struct World {
  double back_x = std::numeric_limits<double>::infinity();  // wall across the corridor at x = back_x
  double ceil_z = std::numeric_limits<double>::infinity();  // ceiling
};
static World closedRoom() {
  World w;
  w.back_x = 6.5;
  w.ceil_z = 2.6;
  return w;
}
static World g_world;  // set by runScenario

// Depth image (axial depth) of a corridor with walls y = +-WALL_Y, floor z = 0 and boxes. No hit: +inf.
static void render(const std::vector<Box>& boxes, const Vector3d& cam, std::vector<float>& img, bool walls = true) {
  img.assign(static_cast<std::size_t>(W) * H, std::numeric_limits<float>::infinity());
  const Matrix3d R = optToOdom();
  const double inf = std::numeric_limits<double>::infinity();
  for (int v = 0; v < H; ++v)
    for (int u = 0; u < W; ++u) {
      const Vector3d dir = R * Vector3d((u - CX) / FX, (v - CY) / FX, 1.0);  // |t| = axial depth
      double t = inf;
      if (walls) {
        if (dir.y() > 1e-12) t = std::min(t, (WALL_Y - cam.y()) / dir.y());
        if (dir.y() < -1e-12) t = std::min(t, (-WALL_Y - cam.y()) / dir.y());
      }
      if (dir.z() < -1e-12) t = std::min(t, (0.0 - cam.z()) / dir.z());
      if (dir.z() > 1e-12 && std::isfinite(g_world.ceil_z)) t = std::min(t, (g_world.ceil_z - cam.z()) / dir.z());
      if (dir.x() > 1e-12 && std::isfinite(g_world.back_x)) t = std::min(t, (g_world.back_x - cam.x()) / dir.x());
      for (std::size_t b = 0; b < boxes.size(); ++b) {
        double t0 = 0.0, t1 = inf;
        bool ok = true;
        for (int a = 0; a < 3 && ok; ++a) {
          if (std::fabs(dir(a)) < 1e-12) {
            if (cam(a) < boxes[b].lo(a) || cam(a) > boxes[b].hi(a)) ok = false;
          } else {
            double ta = (boxes[b].lo(a) - cam(a)) / dir(a), tb = (boxes[b].hi(a) - cam(a)) / dir(a);
            if (ta > tb) std::swap(ta, tb);
            t0 = std::max(t0, ta);
            t1 = std::min(t1, tb);
            if (t0 > t1) ok = false;
          }
        }
        if (ok && t0 > 0.0) t = std::min(t, t0);
      }
      if (t < inf) img[static_cast<std::size_t>(v) * W + u] = static_cast<float>(t);
    }
}
static DepthView view(const std::vector<float>& img) {
  DepthView d;
  d.data = img.data(); d.width = W; d.height = H; d.stride = W;
  return d;
}
static DepthView constView(std::vector<float>& img, float z) {
  img.assign(static_cast<std::size_t>(W) * H, z);
  return view(img);
}
static FreeSpaceParams fsParams() {
  FreeSpaceParams p;
  p.floor_z = 0.0;
  return p;
}
static Vector3d camPos(double x) { return Vector3d(x, 0.0, CAM_H); }
static void integ(FreeSpaceMap& m, const DepthView& d, double x, double stamp) {
  m.integrate(d, camModel(), optToOdom(), camPos(x), stamp);
}

// ------------------------------------------------------------------ scenario runner (3 store modes, same inputs)
struct DetSpec {  // a detection that is not rendered (wall fragment), or derived from a box
  Vector2d pos;
  double depth, width, thickness, height, zc;
  int bx, by, bw, bh;
  int id;
};
struct FrameSpec {
  double cam_x = 0.0;
  std::vector<Box> peds;        // rendered and detected
  std::vector<DetSpec> frags;   // detected only (depth-bin pinned wall fragments)
};
struct Snap {
  int id;
  double x, y, r;
  bool mover, updated;
  int on, off, label;
  double T, lam, Tc;
  bool sig_used, sig_alt;
};
typedef std::vector<std::vector<Snap> > ModeLog;  // frame -> tracks

static DetSpec fragment(double cam_x, double side /*+1 left wall, -1 right*/, double depth) {
  DetSpec d;
  d.pos = Vector2d(cam_x + depth, side * (WALL_Y - 0.05));
  d.depth = depth; d.width = 0.3; d.thickness = 0.3; d.height = 1.5; d.zc = 1.0;
  const double u_c = CX - side * FX * WALL_Y / depth;  // wall y=+side*WALL_Y at axial depth `depth`
  const double du = FX * WALL_Y * 0.15 / (depth * depth) * 1.0;
  d.bx = static_cast<int>(u_c - du - 2); d.bw = static_cast<int>(2 * du + 4);
  d.by = 0; d.bh = static_cast<int>(CY + FX * CAM_H / depth);
  d.id = 200;
  return d;
}

// Detection covariance exactly as the tracker node computes it (scot::measurementCovariance with the arena noise block).
static Eigen::Matrix2d detCov(const Vector3d& p_odom, const Vector3d& cam, double width, double thickness) {
  DepthNoiseParams np;
  np.fx = FX;
  MeasurementExtent ext;
  ext.width = width;
  ext.thickness = thickness;
  const Matrix3d R = optToOdom();
  return measurementCovariance(R.transpose() * (p_odom - cam), R, np, ext);
}

static bool detectPed(const Box& b, const Vector3d& cam, const std::vector<float>& img, int id, std::mt19937& rng,
                      Detection& out) {
  const Matrix3d R = optToOdom();
  double umin = 1e9, umax = -1e9, vmin = 1e9, vmax = -1e9;
  for (int k = 0; k < 8; ++k) {
    const Vector3d p((k & 1) ? b.hi.x() : b.lo.x(), (k & 2) ? b.hi.y() : b.lo.y(), (k & 4) ? b.hi.z() : b.lo.z());
    const Vector3d pc = R.transpose() * (p - cam);
    if (pc.z() < 0.3) return false;
    umin = std::min(umin, CX + FX * pc.x() / pc.z()); umax = std::max(umax, CX + FX * pc.x() / pc.z());
    vmin = std::min(vmin, CY + FX * pc.y() / pc.z()); vmax = std::max(vmax, CY + FX * pc.y() / pc.z());
  }
  const Vector3d c = 0.5 * (b.lo + b.hi);
  const Vector3d cc = R.transpose() * (c - cam);
  if (cc.z() < 0.3 || cc.z() > 7.0) return false;
  const int uc = static_cast<int>(std::lround(CX + FX * cc.x() / cc.z())), vc = static_cast<int>(std::lround(CY + FX * cc.y() / cc.z()));
  if (uc < 0 || uc >= W || vc < 0 || vc >= H) return false;
  const double zi = img[static_cast<std::size_t>(vc) * W + uc];
  const double face = cc.z() - 0.5 * (b.hi.x() - b.lo.x());
  if (!std::isfinite(zi) || std::fabs(zi - face) > 0.3) return false;  // occluded or no return
  std::normal_distribution<double> nz(0.0, 0.03);
  out = Detection();
  out.id = id;
  out.z = Vector2d(c.x() + nz(rng), c.y() + nz(rng));
  out.R = detCov(c, cam, b.hi.y() - b.lo.y(), b.hi.x() - b.lo.x());
  out.width = b.hi.y() - b.lo.y(); out.thickness = b.hi.x() - b.lo.x(); out.height = b.hi.z() - b.lo.z();
  out.z_height = c.z(); out.depth = cc.z();
  out.has_box = true;
  out.box_x = std::max(0, static_cast<int>(umin)); out.box_y = std::max(0, static_cast<int>(vmin));
  out.box_w = std::min(W - 1, static_cast<int>(umax)) - out.box_x; out.box_h = std::min(H - 1, static_cast<int>(vmax)) - out.box_y;
  return true;
}

struct Result {
  ModeLog log[3];
  std::vector<std::vector<int> > labels_dummy;
};

static TrackStoreParams storeParams(int mode) {
  TrackStoreParams p;
  p.fs_mode = mode;
  return p;
}

template <typename Fn>
static Result runScenario(int nframes, Fn fn, const World& world, const std::vector<Box>& static_boxes = std::vector<Box>(), unsigned seed = 7) {
  Result res;
  g_world = world;
  FreeSpaceMap map(fsParams());
  TrackStore st[3] = {TrackStore(storeParams(0)), TrackStore(storeParams(1)), TrackStore(storeParams(2))};
  std::mt19937 rng(seed);
  std::vector<float> img;
  const Pinhole cam = camModel();
  for (int i = 0; i < nframes; ++i) {
    const double t = 1.0 + i * DT;
    const FrameSpec fs = fn(i, t);
    const Vector3d cpos = camPos(fs.cam_x);
    std::vector<Box> boxes = static_boxes;
    boxes.insert(boxes.end(), fs.peds.begin(), fs.peds.end());
    render(boxes, cpos, img);
    const DepthView dv = view(img);
    TrackStore::DetVec dets;
    int id = 100;
    for (std::size_t k = 0; k < fs.peds.size(); ++k) {
      Detection d;
      if (detectPed(fs.peds[k], cpos, img, id + static_cast<int>(k), rng, d)) dets.push_back(d);
    }
    for (std::size_t k = 0; k < fs.frags.size(); ++k) {
      const DetSpec& f = fs.frags[k];
      Detection d;
      std::normal_distribution<double> nz(0.0, 0.03);
      d.id = f.id + static_cast<int>(k);
      d.z = f.pos + Vector2d(nz(rng), nz(rng));
      d.R = detCov(Vector3d(f.pos.x(), f.pos.y(), f.zc), cpos, f.width, f.thickness);
      d.width = f.width; d.thickness = f.thickness; d.height = f.height; d.z_height = f.zc; d.depth = f.depth;
      d.has_box = true; d.box_x = f.bx; d.box_y = f.by; d.box_w = f.bw; d.box_h = f.bh;
      dets.push_back(d);
    }
    for (std::size_t k = 0; k < dets.size(); ++k)  // classify BEFORE integrate
      if (dets[k].has_box)
        dets[k].fs = map.classify(dv, cam, optToOdom(), cpos, dets[k].box_x, dets[k].box_y, dets[k].box_w, dets[k].box_h,
                                  std::max(0.0, dets[k].depth - 0.5 * dets[k].thickness - 0.3),
                                  dets[k].depth + 0.5 * dets[k].thickness + 0.3);
    for (int m = 0; m < 3; ++m) {
      st[m].process(t, dets, FovPredicate(), PdFunction());
      std::vector<Snap> sn;
      for (const Track& tr : st[m].tracks()) {
        Snap s;
        s.id = tr.id; s.x = tr.kf.x(0); s.y = tr.kf.x(1); s.r = tr.r; s.mover = tr.mover; s.updated = tr.updated;
        s.on = tr.on_count; s.off = tr.off_count; s.label = tr.updated ? tr.fs_label_last : -9;
        s.T = tr.motion_m; s.lam = tr.fs_lambda; s.Tc = tr.motion_comb; s.sig_used = tr.sig_used; s.sig_alt = tr.sig_alt;
        sn.push_back(s);
      }
      res.log[m].push_back(sn);
    }
    map.integrate(dv, cam, optToOdom(), cpos, t);
  }
  return res;
}

static int firstOn(const ModeLog& l, int from = 0) {
  for (std::size_t i = static_cast<std::size_t>(from); i < l.size(); ++i)
    for (std::size_t k = 0; k < l[i].size(); ++k)
      if (l[i][k].mover) return static_cast<int>(i);
  return -1;
}
static bool anyOnAfter(const ModeLog& l, int from) { return firstOn(l, from) >= 0; }

// ------------------------------------------------------------------ F1 .. F4
static void testF1() {
  FreeSpaceMap m(fsParams());
  std::vector<float> img;
  DepthView d = constView(img, 3.0f);  // plane perpendicular to the optical axis at 3 m
  integ(m, d, 0.0, 1.0);
  bool ok = m.stats().rays > 1000;
  // central ray column: voxel (15, 0): x in [3.0, 3.2) holds the plane x = 3.0 at iy = 0 -> hit in every band layer
  int hitlayers = 0, passes = 0, beyond = 0;
  for (int iz = 0; iz < m.layers(); ++iz) {
    const FreeSpaceMap::Voxel* e = m.at(15, 0, iz);
    if (e && e->occ && e->hit_run == 1) ++hitlayers;
    const FreeSpaceMap::Voxel* p = m.at(10, 0, iz);
    if (p && !p->occ && p->free_run == 1) ++passes;
    if (m.at(17, 0, iz)) ++beyond;
  }
  ok = ok && hitlayers == m.layers() && passes == m.layers() && beyond == 0;
  report("F1a DDA: endpoint voxel hit, voxels before it passed, none beyond", ok,
         fmt("hit layers %.0f / %.0f, pass layers %.0f, beyond %.0f", hitlayers, m.layers(), passes, beyond).c_str());
  // no return: NaN, inf, 0, >= depth_max, < depth_min touch nothing
  bool none = true;
  const float bad[5] = {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(), 0.0f, 7.0f, 0.2f};
  for (int k = 0; k < 5; ++k) {
    FreeSpaceMap m2(fsParams());
    std::vector<float> im2;
    integ(m2, constView(im2, bad[k]), 0.0, 1.0);
    none = none && m2.stats().rays == 0 && m2.stats().vox_touched == 0;
  }
  report("F1b no-return pixels (NaN, inf, 0, >= 7 m, < 0.3 m) touch nothing", none);
  // band clipping: a corridor frame must not store voxels outside the band (floor / above): every stored voxel layer in [0, nz)
  FreeSpaceMap m3(fsParams());
  std::vector<float> im3;
  render(std::vector<Box>(), camPos(0.0), im3);
  integ(m3, view(im3), 0.0, 1.0);
  bool band = m3.stats().vox_touched > 0;
  for (int iz = -3; iz < 0; ++iz) band = band && m3.at(10, 0, iz) == nullptr;
  for (int iz = m3.layers(); iz < m3.layers() + 3; ++iz) band = band && m3.at(10, 0, iz) == nullptr;
  report("F1c band clipping: floor hits and returns above the band create no voxel", band);
}

static void feedFree(FreeSpaceMap& m, int n, double stamp0, std::vector<float>& img, float z = 5.0f, double cam_x = 0.0) {
  const DepthView d = constView(img, z);
  for (int k = 0; k < n; ++k) integ(m, d, cam_x, stamp0 + k * DT);
}

static void testF2() {
  FreeSpaceMap m(fsParams());
  std::vector<float> img;
  feedFree(m, 4, 1.0, img);
  const FreeSpaceMap::Voxel* v4 = m.at(10, 0, 5);
  const bool not_yet = v4 && v4->free_run == 4 && !v4->ever_free;
  feedFree(m, 1, 1.0 + 4 * DT, img);
  const FreeSpaceMap::Voxel* v5 = m.at(10, 0, 5);
  const bool now = v5 && v5->free_run == 5 && v5->ever_free;
  report("F2a free 4 frames -> not ever-free; 5 frames with neighbours -> ever-free", not_yet && now);
  // voxel next to the plane (x in [2.8,3.0) is empty but plane at 5 m -> use a plane at 3.1: voxel (14,0,5) neighbours the hit voxel (15,0,5))
  FreeSpaceMap m2(fsParams());
  std::vector<float> im2;
  feedFree(m2, 8, 1.0, im2, 3.1f);
  const FreeSpaceMap::Voxel* adj = m2.at(14, 0, 5);
  const FreeSpaceMap::Voxel* far = m2.at(10, 0, 5);
  report("F2b free voxel adjacent to an occupied voxel never becomes ever-free", adj && adj->free_run >= 5 && !adj->ever_free && far && far->ever_free);
  bool tb = true;
  const FreeSpaceMap::Voxel* top = m.at(10, 0, m.layers() - 1);
  const FreeSpaceMap::Voxel* bot = m.at(10, 0, 0);
  tb = top && bot && !top->ever_free && !bot->ever_free && top->free_run >= 5 && bot->free_run >= 5;
  report("F2c top and bottom band layers are never ever-free", tb);
}

static void testF3() {
  std::vector<float> a, b;
  const DepthView far = constView(a, 5.0f);
  const DepthView near = constView(b, 2.1f);  // plane inside voxel ix 10 (x in [2.0, 2.2))
  {
    FreeSpaceMap m(fsParams());
    for (int k = 0; k < 6; ++k) integ(m, far, 0.0, 1.0 + k * DT);
    bool ok = m.at(10, 0, 5)->ever_free;
    for (int k = 0; k < 4; ++k) integ(m, near, 0.0, 2.0 + k * DT);
    ok = ok && m.at(10, 0, 5)->ever_free && m.at(10, 0, 5)->hit_run == 4;
    integ(m, near, 0.0, 2.0 + 4 * DT);
    ok = ok && !m.at(10, 0, 5)->ever_free;
    report("F3a 4 consecutive hits keep ever-free, the 5th revokes it", ok);
  }
  {
    FreeSpaceMap m(fsParams());
    integ(m, near, 0.0, 10.0);  // first hit
    const double t0 = m.at(10, 0, 5)->t_occ_start;
    for (int k = 0; k < 4; ++k) integ(m, far, 0.0, 11.0 + k * DT);
    bool ok = m.at(10, 0, 5)->occ && std::fabs(m.at(10, 0, 5)->t_occ_start - t0) < 1e-9;
    integ(m, near, 0.0, 12.0);
    ok = ok && std::fabs(m.at(10, 0, 5)->t_occ_start - t0) < 1e-9;  // 4 free frames: run survives
    FreeSpaceMap m2(fsParams());
    integ(m2, near, 0.0, 10.0);
    for (int k = 0; k < 5; ++k) integ(m2, far, 0.0, 11.0 + k * DT);
    ok = ok && !m2.at(10, 0, 5)->occ;
    integ(m2, near, 0.0, 12.0);
    ok = ok && std::fabs(m2.at(10, 0, 5)->t_occ_start - 12.0) < 1e-9;  // 5 free frames: run reset
    report("F3b occupied run start survives 4 free frames and resets after 5", ok);
  }
}

static void testF4() {
  FreeSpaceMap m(fsParams());
  std::vector<float> img;
  feedFree(m, 6, 1.0, img);
  bool ok = m.at(10, 0, 5) && m.at(10, 0, 5)->ever_free;
  feedFree(m, 6, 5.0, img, 5.0f, 30.0);  // camera 30 m further: other slots
  ok = ok && m.at(10, 0, 5) && m.at(10, 0, 5)->ever_free;
  const bool kept = ok;
  feedFree(m, 3, 9.0, img, 5.0f, 24.0);  // voxel ix 130 aliases ix 10 (grid 120): stale tag
  const bool stale = m.at(10, 0, 5) == nullptr;
  report("F4 ring buffer: state kept after a 30 m move; an aliased slot with a stale tag reads unknown", kept && stale);
}

// ------------------------------------------------------------------ F5 .. F9
[[maybe_unused]] static int countLabel(const ModeLog& l, int track_idx, int lab, int from = 0) {
  int n = 0;
  for (std::size_t i = static_cast<std::size_t>(from); i < l.size(); ++i)
    if (track_idx < static_cast<int>(l[i].size()) && l[i][static_cast<std::size_t>(track_idx)].updated && l[i][static_cast<std::size_t>(track_idx)].label == lab) ++n;
  return n;
}

static World ceilingOnly() {
  World w;
  w.ceil_z = 2.6;
  return w;
}

static FrameSpec fragFrame(int i, double t, bool with_ped, double ped_t0) {
  FrameSpec f;
  f.cam_x = -10.0 + 0.6 * (t - 1.0);
  if (t - 1.0 >= 8.0) f.frags.push_back(fragment(f.cam_x, +1.0, 3.0));
  if (with_ped && t - 1.0 >= ped_t0 && t - 1.0 <= ped_t0 + 2.7)
    f.peds.push_back(mkBox(0.0, -1.6 + 1.2 * (t - 1.0 - ped_t0), 0.3, 0.5, 1.75));
  (void)i;
  return f;
}

static void testF5() {
  const Result r = runScenario(210, [](int i, double t) { return fragFrame(i, t, false, 0.0); }, ceilingOnly());
  const int on1 = firstOn(r.log[1]);
  // mode 1: the fragment becomes a mover (reproduces the bug)
  bool bug = on1 >= 0;
  // mode 2: labels S after warm-up, mover never on after the first second
  const int first = 8 * 15 + 1;  // frame of the fragment birth (t - 1 = 8 s)
  int n = 0, s = 0;
  for (std::size_t i = static_cast<std::size_t>(first + 15); i < r.log[2].size(); ++i)
    if (!r.log[2][i].empty() && r.log[2][i][0].updated) {
      ++n;
      if (r.log[2][i][0].label == 2) ++s;
    }
  const bool on2 = anyOnAfter(r.log[2], first + 15);
  report("F5a wall fragment, shadow: the GLRT calls it a mover (the bug)", bug, fmt("first mover frame %.0f (birth %.0f)", on1, first).c_str());
  report("F5b wall fragment, on: >= 80 % S labels after warm-up and the mover flag never on after 1 s", n > 0 && s >= 0.8 * n && !on2,
         fmt("S %.0f of %.0f labelled frames; mover on after 1 s: %.0f", s, n, on2 ? 1.0 : 0.0).c_str());
  double Tm = 0, Lm = 0;
  for (std::size_t i = r.log[1].size() - 30; i < r.log[1].size(); ++i)
    if (!r.log[1][i].empty()) { Tm = std::max(Tm, r.log[1][i][0].T); Lm = std::min(Lm, r.log[1][i][0].lam); }
  std::printf("INFO  F5 shadow, last 2 s: max T %.1f, min Lambda_fs %.1f (T' = T + 2 Lambda = %.1f)\n", Tm, Lm, Tm + 2 * Lm);
}

static void dumpLabels(const char* tag, const Result& r) {
  std::printf("DUMP %s: ", tag);
  for (std::size_t i = 0; i < r.log[2].size(); ++i)
    if (!r.log[2][i].empty()) std::printf("%zu:%d%s ", i, r.log[2][i][0].label, r.log[2][i][0].mover ? "M" : "");
  std::printf("\n");
}
static void pedStats(const char* tag, const Result& r, int from, int to) {
  int d = 0, s = 0, u = 0;
  for (int m = 2; m <= 2; ++m)
    for (int i = from; i < to && i < static_cast<int>(r.log[m].size()); ++i)
      if (!r.log[m][static_cast<std::size_t>(i)].empty() && r.log[m][static_cast<std::size_t>(i)][0].updated) {
        const int l = r.log[m][static_cast<std::size_t>(i)][0].label;
        if (l == 1) ++d; else if (l == 2) ++s; else ++u;
      }
  std::printf("INFO  %s labels D %d S %d U %d\n", tag, d, s, u);
}

static void testF6() {
  const Result r = runScenario(100, [](int, double t) {
    FrameSpec f;
    const double tt = t - 1.0;
    if (tt >= 2.0 && tt <= 4.67) f.peds.push_back(mkBox(4.0, -1.6 + 1.2 * (tt - 2.0), 0.3, 0.5, 1.75));
    return f;
  }, closedRoom());
  pedStats("F6", r, 31, 100);
  int d = 0, n = 0;
  for (int i = 31 + 5; i < 100; ++i)
    if (!r.log[2][static_cast<std::size_t>(i)].empty() && r.log[2][static_cast<std::size_t>(i)][0].updated) {
      ++n;
      if (r.log[2][static_cast<std::size_t>(i)][0].label == 1) ++d;
    }
  const int o1 = firstOn(r.log[1]), o2 = firstOn(r.log[2]);
  report("F6 walking pedestrian in observed free space: labels mostly D, mover onset (mode 2) <= (mode 1)",
         n > 0 && d > 0.5 * n && o1 >= 0 && o2 >= 0 && o2 <= o1, fmt("D %.0f of %.0f; onset mode1 %.0f mode2 %.0f", d, n, o1, o2).c_str());
}

// Emergence checks: until the first D label a track carries only U labels, and then its mover flag
// sequence equals mode 1 (T' = T).
static bool emergenceOk(const Result& r, int* first_track, int* first_d) {
  int firstD = -1;
  bool noS = true;
  for (std::size_t i = 0; i < r.log[2].size() && firstD < 0; ++i)
    if (!r.log[2][i].empty() && r.log[2][i][0].updated) {
      if (r.log[2][i][0].label == 1) firstD = static_cast<int>(i);
      if (r.log[2][i][0].label == 2) noS = false;
    }
  bool same = true;
  const int upto = firstD < 0 ? static_cast<int>(r.log[2].size()) : firstD;
  for (int i = 0; i < upto; ++i) {
    const bool a = !r.log[1][static_cast<std::size_t>(i)].empty() && r.log[1][static_cast<std::size_t>(i)][0].mover;
    const bool b = !r.log[2][static_cast<std::size_t>(i)].empty() && r.log[2][static_cast<std::size_t>(i)][0].mover;
    if (a != b) same = false;
  }
  int ft = -1;
  for (std::size_t i = 0; i < r.log[2].size(); ++i)
    if (!r.log[2][i].empty()) { ft = static_cast<int>(i); break; }
  *first_track = ft;
  *first_d = firstD;
  return ft >= 0 && noS && same;
}

static void testF7() {
  std::vector<Box> occ;
  occ.push_back(mkBox(2.2, 1.15, 0.4, 1.7, 2.2));  // y in [0.3, 2.0]: its shadow hides x ~ 4.5, y > 0.56
  const Result r = runScenario(
      100,
      [](int, double t) {
        FrameSpec f;
        const double tt = t - 1.0;
        if (tt >= 2.0) f.peds.push_back(mkBox(4.5, 1.6 - 1.2 * (tt - 2.0), 0.3, 0.5, 1.75));
        return f;
      },
      closedRoom(), occ);
  int ft, fd;
  const bool ok = emergenceOk(r, &ft, &fd);
  report("F7a emergence from behind an occluder: only U until the first D, mover sequence equals mode 1 up to it", ok,
         fmt("track born frame %.0f, first D frame %.0f", ft, fd).c_str());
  pedStats("F7a", r, 0, 100);
  if (std::getenv("FS_DUMP")) dumpLabels("F7a", r);
  // cold start: the pedestrian is in view from the first frame, so its surroundings were never observed
  const Result c = runScenario(
      60,
      [](int, double t) {
        FrameSpec f;
        f.peds.push_back(mkBox(4.0, -1.6 + 1.2 * (t - 1.0), 0.3, 0.5, 1.75));
        return f;
      },
      closedRoom());
  const bool okc = emergenceOk(c, &ft, &fd);
  report("F7b cold start in never-observed space: only U until the first D, mover sequence equals mode 1 up to it",
         okc && fd > ft, fmt("track born frame %.0f, first D frame %.0f", ft, fd).c_str());
  if (std::getenv("FS_DUMP")) dumpLabels("F7b", c);
}

static void testF8() {
  const Result r = runScenario(160, [](int, double t) {
    FrameSpec f;
    const double tt = t - 1.0;  // pre-roll 2 s, walk 1 s, stand 3 s, walk 1.5 s
    double y;
    if (tt < 2.0) return f;
    if (tt < 3.0) y = -1.6 + 1.2 * (tt - 2.0);
    else if (tt < 6.0) y = -0.4;
    else if (tt <= 7.5) y = -0.4 + 1.2 * (tt - 6.0);
    else return f;
    f.peds.push_back(mkBox(4.0, y, 0.3, 0.5, 1.75));
    return f;
  }, closedRoom());
  // stand phase: frames of t-1 in [3.3, 6.0)
  int S = 0, labelled = 0;
  for (int i = static_cast<int>(3.3 * 15); i < 6 * 15; ++i)
    if (!r.log[2][static_cast<std::size_t>(i)].empty() && r.log[2][static_cast<std::size_t>(i)][0].updated) {
      ++labelled;
      if (r.log[2][static_cast<std::size_t>(i)][0].label == 2) ++S;
    }
  // re-onset: first frame >= 6 s with mover on
  const int from = 6 * 15;
  const int a1 = firstOn(r.log[1], from), a2 = firstOn(r.log[2], from);
  // mover must have been off before the restart in both modes
  const bool off_before = !r.log[1][static_cast<std::size_t>(from - 1)].empty() && !r.log[1][static_cast<std::size_t>(from - 1)][0].mover;
  report("F8 stand and restart: no S label on the standing person, re-onset (mode 2) <= (mode 1)",
         labelled > 0 && S == 0 && off_before && a1 >= 0 && a2 >= 0 && a2 <= a1,
         fmt("S %.0f of %.0f stand frames; re-onset mode1 %.0f mode2 %.0f", S, labelled, a1, a2).c_str());
  pedStats("F8", r, 0, 160);
}

static void testF9() {
  const Result r = runScenario(210, [](int i, double t) { return fragFrame(i, t, true, 8.0); }, ceilingOnly());
  bool same = r.log[0].size() == r.log[1].size();
  std::size_t nmov = 0;
  for (std::size_t i = 0; same && i < r.log[0].size(); ++i) {
    if (r.log[0][i].size() != r.log[1][i].size()) { same = false; break; }
    for (std::size_t k = 0; k < r.log[0][i].size(); ++k) {
      const Snap& a = r.log[0][i][k];
      const Snap& b = r.log[1][i][k];
      if (a.id != b.id || a.x != b.x || a.y != b.y || a.r != b.r || a.mover != b.mover || a.on != b.on || a.off != b.off || a.T != b.T) same = false;
      if (a.mover) ++nmov;
    }
  }
  report("F9 shadow == off: same ids, states, existence, mover flag, counters at every frame (fragment + pedestrian sequence)",
         same && nmov > 0, fmt("%.0f mover track-frames compared", static_cast<double>(nmov)).c_str());
  pedStats("F9(on)", r, 0, 210);
}

static void testF10() {
  std::vector<float> img;
  render(std::vector<Box>(), camPos(0.0), img);
  const DepthView dv = view(img);
  FreeSpaceMap m(fsParams());
  std::vector<double> ms;
  const Pinhole cam = camModel();
  for (int k = 0; k < 200; ++k) {
    const std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    FsDetEvidence e = m.classify(dv, cam, optToOdom(), camPos(0.0), 40, 0, 40, 300, 2.5, 3.5);
    m.integrate(dv, cam, optToOdom(), camPos(0.0), 1.0 + k * DT);
    ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    (void)e;
  }
  std::sort(ms.begin(), ms.end());
  std::printf("INFO  F10 timing (laptop, informative): integrate + classify of one frame: median %.2f ms, p95 %.2f ms, rays %ld, voxels touched %ld\n",
              ms[100], ms[190], m.stats().rays, m.stats().vox_touched);
  report("F10 timing measured (no assertion on the laptop)", true);
}

int main() {
  testF1();
  testF2();
  testF3();
  testF4();
  testF5();
  testF6();
  testF7();
  testF8();
  testF9();
  testF10();
  std::printf("%s\n", g_fail == 0 ? "all tests passed" : "SOME TESTS FAILED");
  return g_fail == 0 ? 0 : 1;
}
