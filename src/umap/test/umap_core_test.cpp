// Build (needs only OpenCV core+imgproc, no ROS master, no gtest):
//   g++ -std=c++14 -O2 -Wall -Wextra -Isrc/umap/include src/umap/test/umap_core_test.cpp $(pkg-config --cflags --libs opencv4) -o /tmp/umap_core_test && /tmp/umap_core_test
// Standalone tests of umap/umap_core.h (metric line-length threshold, ground removal, range 7 m).
// Exit code != 0 if any test fails. Synthetic scene = pinhole camera 640x480 at height 0.463 m looking
// horizontally (optical frame: x right, y down, z forward), flat floor, optional pedestrians
// (0.3 m wide, 1.7 m tall; flat front face or elliptic cylinder side profile).
#include <umap/umap_core.h>

#include <cstdio>
#include <random>
#include <vector>

using namespace umap;

static int g_fail = 0;
static void report(const char* name, bool ok, const char* detail = "") {
  std::printf("%s  %s  %s\n", ok ? "PASS" : "FAIL", name, detail);
  if (!ok) ++g_fail;
}

static const float kCamH = 0.463f;  // Arena Jackal camera height above floor

struct Ped {
  float x;       // lateral centre [m] (camera x, right)
  float z;       // depth of the FRONT surface [m]
  float width;   // 0.3
  float height;  // 1.7
  bool cylinder; // elliptic cylinder (width x width) instead of a flat front face
  float slant = 0.f;  // flat face tilted so that its depth varies by `slant` m across the width
};

// Render a depth image: floor + pedestrians; nothing else (rays above the floor/peds return 0 = invalid,
// like Gazebo's no-return, or 'wall_z' if > 0).
static cv::Mat render(float fx, const std::vector<Ped>& peds, float noise_sigma = 0.f, float wall_z = 0.f,
                      float cam_pitch_down = 0.f, unsigned seed = 1) {
  const int W = 640, H = 480;
  const float cx = 320.5f, cy = 240.5f;
  const float cp = std::cos(cam_pitch_down), sp = std::sin(cam_pitch_down);
  std::mt19937 rng(seed);
  std::normal_distribution<float> n01(0.f, 1.f);
  cv::Mat d(H, W, CV_32F, cv::Scalar(0));
  for (int v = 0; v < H; ++v)
    for (int u = 0; u < W; ++u) {
      // ray in the camera frame, then rotate into the level frame (x right, y down, z fwd): pitch down about x
      const float rx = (u - cx) / fx, ry = (v - cy) / fx, rz = 1.f;
      const float ly = ry * cp + rz * sp, lz = -ry * sp + rz * cp;  // level-frame ray (lx = rx)
      float best = 1e9f;
      float tfloor = (ly > 1e-6f) ? kCamH / ly : 1e9f;  // param t along the ray (level frame)
      if (tfloor < best) best = tfloor;
      for (const Ped& p : peds) {
        // intersect with the vertical slab; analytic for flat face, sampled for cylinder
        const float r = p.width * 0.5f;
        if (!p.cylinder) {
          // plane z(x) = p.z + slant * (x - (p.x - r)) / width  ->  t * (lz - slant*rx/w) = p.z + slant*(r - p.x)/w
          const float w = 2.f * r;
          const float den = lz - p.slant * rx / w;
          const float t = (p.z + p.slant * (r - p.x) / w) / den;
          if (den > 1e-6f && t > 0.f && t < best) {
            const float x = rx * t, y = ly * t;
            if (std::fabs(x - p.x) <= r && y >= kCamH - p.height && y <= kCamH) best = t;
          }
        } else {
          // cylinder axis vertical at (p.x, p.z + r); front surface z = zc - sqrt(r^2 - (x-p.x)^2)
          const float zc = p.z + r;
          // solve along the ray: (rx t - p.x)^2 + (lz t - zc)^2 = r^2 (horizontal circle), smallest root
          const float a = rx * rx + lz * lz, b = -2.f * (rx * p.x + lz * zc), c = p.x * p.x + zc * zc - r * r;
          const float disc = b * b - 4.f * a * c;
          if (disc >= 0.f && a > 0.f) {
            const float t = (-b - std::sqrt(disc)) / (2.f * a);
            const float y = ly * t;
            if (t > 0.f && t < best && y >= kCamH - p.height && y <= kCamH) best = t;
          }
        }
      }
      if (best >= 1e8f) {
        if (wall_z > 0.f) d.at<float>(v, u) = wall_z;
        continue;
      }
      // depth along the optical axis of the (pitched) camera = best * (ray z in camera frame = 1)
      float z = best * (rz * 1.f) ;  // t was defined in level frame with unit-length-in-lz param; convert:
      // point = t * (rx, ly, lz) in level frame; camera z coordinate = point . optical axis = t*(ly*sp + lz*cp)
      z = best * (ly * sp + lz * cp);
      if (noise_sigma > 0.f) z += noise_sigma * n01(rng);
      d.at<float>(v, u) = z;
    }
  return d;
}

static umapParams arenaParams(float fx) {
  umapParams p;  // defaults: max 7 m, 175 bins, min_width 0.20, floor 4
  p.fx = p.fy = fx;
  p.px = 320.5f;
  p.py = 240.5f;
  p.min_dist = 0.f;
  return p;
}

static GroundPlane levelGround(float pitch_down = 0.f) {
  // camera optical (x right, y down, z fwd) pitched down by `pitch_down` about x. Level frame -> camera:
  // p_level = Rx(+pitch) p_cam. Ground frame z up = -y_level. Height = H - y_level.
  // y_level = cp*y_cam + (-sp)*... derive: y_l = ry*cp + rz*sp scaled => y_l = y_c*cp + z_c*sp.
  // height = H - (y_c*cp + z_c*sp)  ->  r = (0, -cp, -sp), t_z = H.
  GroundPlane g;
  g.valid = true;
  g.r[0] = 0;
  g.r[1] = -std::cos(pitch_down);
  g.r[2] = -std::sin(pitch_down);
  g.t_z = kCamH;
  return g;
}

// A detection matches the ped if its 3D box centre is within tol of the ped centre (camera x, z + r).
static int matches(const std::vector<BoxGeometry>& boxes, const Ped& p, float tol = 0.5f) {
  int n = 0;
  for (const auto& b : boxes) {
    const float dx = b.x - p.x, dz = b.z - (p.z + p.width * 0.5f);
    if (std::hypot(dx, dz) < tol) ++n;
  }
  return n;
}

int main() {
  char buf[256];

  // ---- 1. minLineLengthPx ----
  {
    umapParams p = arenaParams(337.2f);
    // row of depth 3 m: 337.2 * 0.2 / 3 = 22.5 px; depth 7: 9.6; depth 20 (n/a): floor
    const int r3 = static_cast<int>(3.0f / binWidthM(p));
    const int r7 = p.hist_size - 1;
    std::snprintf(buf, sizeof buf, "L(3m)=%.1f L(7m)=%.1f", minLineLengthPx(r3, p), minLineLengthPx(r7, p));
    report("minLineLengthPx metric", std::fabs(minLineLengthPx(r3, p) - 337.2f * 0.2f / rowDepthM(r3, p)) < 1e-3 &&
                                         minLineLengthPx(r7, p) < 10.f && minLineLengthPx(r7, p) > 9.f, buf);
    p.min_width_m = 0.f; p.min_length_floor_px = 30;  // legacy emulation
    report("legacy emulation = constant 30 px", minLineLengthPx(0, p) == 30.f && minLineLengthPx(100, p) == 30.f);
    std::snprintf(buf, sizeof buf, "bin %.4f m", binWidthM(arenaParams(337.2f)));
    report("bin width 0.04 m at 7 m / 175", std::fabs(binWidthM(arenaParams(337.2f)) - 0.04f) < 1e-6, buf);
  }

  // ---- 2. ground mask geometry ----
  {
    umapParams p = arenaParams(337.2f);
    cv::Mat d = render(337.2f, {});
    cv::Mat gm = groundMask(d, p.fx, p.fy, p.px, p.py, levelGround(), 0.10f);
    int floor_px = 0, floor_marked = 0;
    for (int v = 0; v < d.rows; ++v)
      for (int u = 0; u < d.cols; ++u)
        if (d.at<float>(v, u) > 0) { ++floor_px; floor_marked += gm.at<uchar>(v, u) ? 1 : 0; }
    std::snprintf(buf, sizeof buf, "%d/%d floor pixels marked", floor_marked, floor_px);
    report("ground mask covers the flat floor", floor_px > 1000 && floor_marked == floor_px, buf);
    // pixel 1.0 m above the ground: not ground
    const double h = pixelHeightAboveGround(levelGround(), p.px, p.py - kCamH * 0 - 337.2 * 0.537 / 3.0, 3.0, p.fx, p.fy, p.px, p.py);
    std::snprintf(buf, sizeof buf, "h = %.3f", h);
    report("pixelHeightAboveGround (1.0 m above floor)", std::fabs(h - 1.0) < 0.01, buf);
    // groundPlaneFromTf identity-rotation about camera optical axes: camera x_opt right,y down,z fwd in a
    // z-up frame: quaternion of R = [[0,0,1],[-1,0,0],[0,-1,0]] (ground<-optical) = (-0.5,0.5,-0.5,0.5)
    GroundPlane g = groundPlaneFromTf(-0.5, 0.5, -0.5, 0.5, kCamH);
    report("groundPlaneFromTf optical->z-up", g.valid && std::fabs(g.r[0]) < 1e-9 && std::fabs(g.r[1] + 1) < 1e-9 &&
                                                  std::fabs(g.r[2]) < 1e-9 && std::fabs(g.t_z - kCamH) < 1e-9);
  }

  // ---- 3. floor alone -> nothing; legacy (no ground removal) reported ----
  for (float fx : {337.2f, 554.38f}) {
    umapParams p = arenaParams(fx);
    cv::Mat d = render(fx, {});
    int n_on = static_cast<int>(detect(d, levelGround(), p).size());
    umapParams q = p; q.ground_removal = false;
    int n_off = static_cast<int>(detect(d, GroundPlane(), q).size());
    std::snprintf(buf, sizeof buf, "fx=%.0f: with ground removal %d, without %d (legacy floor box)", fx, n_on, n_off);
    report("floor alone -> no detection", n_on == 0, buf);
  }

  // ---- 4. one pedestrian at every range, both fx, flat + cylinder ----
  for (float fx : {337.2f, 554.38f})
    for (bool cyl : {false, true}) {
      umapParams p = arenaParams(fx);
      std::string misses;
      int total = 0, hit = 0, extra = 0;
      for (float z = 1.5f; z <= 6.81f; z += 0.5f) {
        for (float x : {0.f, 0.8f}) {
          Ped ped{x * z / 3.f, z, 0.3f, 1.7f, cyl};  // keep it inside the FOV for fx 337 (hfov 87)
          cv::Mat d = render(fx, {ped});
          auto boxes = detect(d, levelGround(), p);
          const int m = matches(boxes, ped);
          ++total;
          if (m >= 1) ++hit; else { char t[32]; std::snprintf(t, sizeof t, " %.1f@x%.2f", z, ped.x); misses += t; }
          if (static_cast<int>(boxes.size()) > m) ++extra;
        }
      }
      std::snprintf(buf, sizeof buf, "fx=%.0f %s: hit %d/%d, frames with extra boxes %d, misses:%s", fx,
                    cyl ? "cylinder" : "flat    ", hit, total, extra, misses.empty() ? " none" : misses.c_str());
      report("pedestrian detected at 1.5..6.8 m (ground removal on)", hit == total && extra == 0, buf);
    }

  // ---- 5. noise + wall + pitched camera robustness ----
  {
    umapParams p = arenaParams(337.2f);
    int hit = 0, total = 0;
    for (float z = 2.f; z <= 6.8f; z += 1.0f) {
      Ped ped{0.f, z, 0.3f, 1.7f, true};
      cv::Mat d = render(337.2f, {ped}, 0.01f, 7.5f /*wall just beyond range*/, 0.05f /*2.9 deg pitch*/, 7);
      auto boxes = detect(d, levelGround(0.05f), p);
      ++total; hit += matches(boxes, ped) >= 1;
    }
    std::snprintf(buf, sizeof buf, "%d/%d", hit, total);
    report("cylinder ped, 1 cm depth noise, pitched camera (TF-corrected ground)", hit == total, buf);
    // ground removal with a WRONG plane (identity pitch while camera is pitched 5 deg) is not tested as pass/fail:
    // it is exactly why the plane must come from TF.
  }

  // ---- 6. legacy pixel threshold reproduces the Arena cut-off (diagnosis check) ----
  {
    umapParams p = arenaParams(337.2f);
    p.min_width_m = 0.f; p.min_length_floor_px = 30; p.ground_removal = false; p.max_dist = 6.f; p.hist_size = 150;
    std::string s;
    int near_hit = 0, far_hit = 0;
    for (float z : {2.0f, 3.0f, 4.0f, 4.5f, 5.5f}) {  // borderline 3.4 m (fx*0.3/30) is not asserted
      Ped ped{0.f, z, 0.3f, 1.7f, true};
      auto boxes = detect(render(337.2f, {ped}), GroundPlane(), p);
      const bool h = matches(boxes, ped) >= 1;
      char t[32]; std::snprintf(t, sizeof t, " %.1f:%d", z, h ? 1 : 0); s += t;
      if (z <= 3.0f) near_hit += h; else far_hit += h;
    }
    report("legacy 30 px: near detected, >=4 m not (reproduces t8/t10 hit rates)", near_hit == 2 && far_hit == 0, s.c_str());
  }

  // ---- 7. two pedestrians 0.6 m apart at 4 m: report ----
  for (float fx : {337.2f, 554.38f}) {
    umapParams p = arenaParams(fx);
    Ped a{-0.3f, 4.f, 0.3f, 1.7f, true}, b{0.3f, 4.f, 0.3f, 1.7f, true};  // centres 0.6 m apart (gap 0.3 m)
    auto boxes = detect(render(fx, {a, b}), levelGround(), p);
    std::snprintf(buf, sizeof buf, "fx=%.0f: %zu box(es); matches a=%d b=%d (reported only)", fx, boxes.size(),
                  matches(boxes, a), matches(boxes, b));
    report("two pedestrians 0.6 m apart at 4 m (behaviour)", true, buf);
  }

  // ---- 8. clutter independence: pedestrian with a wall 1 m behind it, 2..7 m ----
  for (float fx : {337.2f, 554.38f})
    for (bool cyl : {false, true}) {
      umapParams p = arenaParams(fx);
      std::string misses, margins;
      int total = 0, hit = 0;
      for (float z = 2.f; z <= 6.81f; z += 0.5f) {
        Ped ped{0.f, z, 0.3f, 1.7f, cyl};
        cv::Mat d = render(fx, {ped}, 0.f, z + 1.0f);  // wall at z+1 (in range for z < 6, out of range beyond)
        cv::Mat h;
        auto boxes = detect(d, levelGround(), p, &h);
        const int m = matches(boxes, ped);
        ++total; hit += m >= 1;
        if (m < 1) { char t[32]; std::snprintf(t, sizeof t, " %.1f", z); misses += t; }
        if (std::fmod(z - 2.f, 1.5f) < 0.01f) {  // margin = slab count in the ped's bins / T_POI
          const int r0 = std::max(0, static_cast<int>((z - 0.2f) / binWidthM(p))), r1 = std::min(h.rows, static_cast<int>((z + 0.6f) / binWidthM(p)));
          double mx = 0; int mrow = r0;
          for (int r = r0; r < r1; ++r) { double v; cv::minMaxLoc(h.row(r), nullptr, &v); if (v > mx) { mx = v; mrow = r; } }
          char t[48]; std::snprintf(t, sizeof t, " z%.1f:x%.1f", z, mx / minPoiCount(mrow, p)); margins += t;
        }
      }
      std::snprintf(buf, sizeof buf, "fx=%.0f %s: hit %d/%d, misses:%s; slab count / T_POI at the ped:%s", fx,
                    cyl ? "cylinder" : "flat    ", hit, total, misses.empty() ? " none" : misses.c_str(), margins.c_str());
      report("pedestrian with a wall 1 m behind detected at 2..6.8 m", hit == total, buf);
    }

  // ---- 9. wall only (full-width flat wall, no floor-only artefacts), several depths ----
  for (float fx : {337.2f, 554.38f}) {
    umapParams p = arenaParams(fx);
    std::string s9;
    bool ok = true;
    for (float wz : {2.f, 4.f, 6.5f}) {
      cv::Mat d = render(fx, {}, 0.f, wz);
      auto boxes = detect(d, levelGround(), p);
      bool all_at_wall = !boxes.empty();
      for (const auto& b : boxes) all_at_wall = all_at_wall && std::fabs(b.z - wz) < 0.4f && b.y < 0.3f;  // box centre above floor
      char t[48]; std::snprintf(t, sizeof t, " wall %.1f m: %zu box(es)", wz, boxes.size()); s9 += t;
      ok = ok && all_at_wall;
    }
    report("wall only -> detected at the wall depth, nothing on the floor", ok, s9.c_str());
  }

  // ---- 10. min_height_m: low objects are not obstacles, 0.7 m tall ones are ----
  {
    umapParams p = arenaParams(337.2f);
    std::string s10; bool ok = true;
    for (float z : {3.f, 6.f}) {
      Ped low{0.f, z, 0.3f, 0.25f, false}, mid{0.f, z, 0.3f, 0.70f, false};
      const int n_low = static_cast<int>(detect(render(337.2f, {low}), levelGround(), p).size());
      const int m_mid = matches(detect(render(337.2f, {mid}), levelGround(), p), mid);
      char t[64]; std::snprintf(t, sizeof t, " z%.0f: 0.25 m tall -> %d box, 0.70 m tall -> %d", z, n_low, m_mid); s10 += t;
      ok = ok && n_low == 0 && m_mid >= 1;
    }
    report("min_height_m 0.3 (counted above 0.10 m): 0.25 m object ignored, 0.70 m object detected", ok, s10.c_str());
  }

  // ---- 11. A8: depth extent from member pixels (thickness, centre) ----
  for (float fx : {337.2f, 554.38f}) {
    umapParams p = arenaParams(fx);
    std::string s11, s12, s13;
    {  // default prior (0.40 m): reported, within the +-0.1 band of the 0.3 m body only at its edge
      Ped cyl{0.f, 4.f, 0.3f, 1.7f, true};
      auto bc = detect(render(fx, {cyl}), levelGround(), p);
      char t[64]; std::snprintf(t, sizeof t, "default min_thickness_m %.2f -> box thickness %.2f", p.min_thickness_m, bc.empty() ? -1.f : bc[0].z_width); s13 = t;
      report("A8 default thickness prior (reported)", bc.size() == 1 && std::fabs(bc[0].z_width - p.min_thickness_m) < 0.02f, s13.c_str());
    }
    p.min_thickness_m = 0.30f;  // prior equal to the true thickness: the estimator must reproduce it (back never seen)
    bool ok = true, ok12 = true;
    for (float z : {2.f, 4.f, 6.5f}) {
      // 0.3 m diameter / 0.3 m thick body: the back is never seen; thickness comes from the body-depth prior
      Ped cyl{0.f, z, 0.3f, 1.7f, true};
      auto bc = detect(render(fx, {cyl}), levelGround(), p);
      for (const auto& b : bc)
        if (matches(bc, cyl) >= 1 && std::hypot(b.x - cyl.x, b.z - (cyl.z + 0.15f)) < 0.5f) {
          char t[64]; std::snprintf(t, sizeof t, " %.1fm: t=%.2f dz=%+.3f", z, b.z_width, b.z - (cyl.z + 0.15f)); s11 += t;
          ok = ok && std::fabs(b.z_width - 0.3f) <= 0.1f && std::fabs(b.z - (cyl.z + 0.15f)) < 0.1f;
        }
      if (matches(bc, cyl) < 1) ok = false;
    }
    std::snprintf(buf, sizeof buf, "fx=%.0f 0.3 m thick body:%s", fx, s11.c_str());
    report("A8 thickness of a 0.3 m thick body within +-0.1 m, centre within 0.1 m (2/4/6.5 m)", ok, buf);
    // a slanted 0.5 m wide face whose depth varies by 0.4 m: visible spread is measured (2 and 4 m)
    for (float z : {2.f, 4.f}) {
      Ped panel{0.f, z, 0.5f, 1.7f, false, 0.4f};
      auto bp = detect(render(fx, {panel}), levelGround(), p);
      float tmax = 0; for (const auto& b : bp) tmax = std::max(tmax, b.z_width);
      char t[64]; std::snprintf(t, sizeof t, " %.0fm: %zu box, t=%.2f", z, bp.size(), tmax); s12 += t;
      ok12 = ok12 && bp.size() == 1 && std::fabs(tmax - 0.4f) <= 0.1f;
    }
    report("A8 visible depth spread measured: slanted face spanning 0.4 m -> thickness 0.4 +-0.1 m", ok12, s12.c_str());
  }


  // ---- static-channel clouds (depthVoxelPoints) ----
  {
    umapParams p = arenaParams(337.2f);
    cv::Mat d = render(p.fx, {Ped{0.f, 4.f, 0.3f, 1.7f, false}});
    cv::Mat gm = groundMask(d, p.fx, p.fy, p.px, p.py, levelGround(), 0.10f);
    auto ng = depthVoxelPoints(d, gm, false, p.fx, p.fy, p.px, p.py, 0.f, 7.f, 0.05f, 1);
    auto gr = depthVoxelPoints(d, gm, true, p.fx, p.fy, p.px, p.py, 0.f, 7.f, 0.10f, 2);
    // non-ground = the pedestrian only (flat floor): lateral |x| <= 0.15 + voxel, depth 4 m, height above floor >= 0.1
    bool ok_ng = !ng.empty(), ok_gr = !gr.empty();
    for (const auto& q : ng) ok_ng = ok_ng && std::fabs(q.x) <= 0.2f && std::fabs(q.z - 4.f) < 0.06f && (kCamH - q.y) >= 0.05f;
    // ground points: camera-frame height below the camera by ~kCamH (y = +kCamH), within range
    for (const auto& q : gr) ok_gr = ok_gr && std::fabs(q.y - kCamH) < 0.12f && q.z <= 7.f;
    // voxel bound: ped face 0.3 x 1.7 m -> <= (0.3/0.05+2)*(1.7/0.05+2) voxels
    std::snprintf(buf, sizeof buf, "nonground %zu, ground %zu", ng.size(), gr.size());
    report("S1 non-ground cloud = pedestrian only, ground cloud = floor", ok_ng && ok_gr && ng.size() < 300 && gr.size() > 100, buf);
    // voxel merge: a coarser voxel gives fewer points; an empty mask means everything is non-ground
    auto ng2 = depthVoxelPoints(d, gm, false, p.fx, p.fy, p.px, p.py, 0.f, 7.f, 0.2f, 1);
    auto all = depthVoxelPoints(d, cv::Mat(), false, p.fx, p.fy, p.px, p.py, 0.f, 7.f, 0.05f, 2);
    auto none = depthVoxelPoints(d, cv::Mat(), true, p.fx, p.fy, p.px, p.py, 0.f, 7.f, 0.05f, 2);
    report("S2 coarser voxel -> fewer points; no mask: all non-ground, no ground", ng2.size() < ng.size() && all.size() > ng.size() && none.empty());
    auto far = depthVoxelPoints(d, gm, false, p.fx, p.fy, p.px, p.py, 0.f, 3.f, 0.05f, 1);
    report("S3 range cut (max_z 3 m): the 4 m pedestrian is gone", far.empty());
  }

  std::printf("%s\n", g_fail ? "SOME TESTS FAILED" : "ALL PASSED");
  return g_fail ? 1 : 0;
}
