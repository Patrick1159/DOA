// track_replay.cpp -- ROS-free offline replay of scot::TrackStore on the detections of a recorded run.
//
// Build (Eigen only):
//   g++ -std=c++14 -O2 -isystem <eigen> -Isrc/umap/include src/umap/test/track_replay.cpp -o /tmp/track_replay
// Run:
//   track_replay RUN/csv OUT.csv [--model legacy|extent|full] [--fov axial|euclid] [--set key=value ...]
//
// Input  RUN/csv/detections.csv (t,det_id,cx,cy,cz,x,y,z,width,height,thickness[,u_min,u_max,v_min,v_max,img_w,img_h,box_from_2d])
//        RUN/csv/camera_optical.csv (t,x,y,yaw,z,pitch: pose of the depth camera's optical frame, zero roll)
//        -- both written by scot_bench bag_to_csv.py.
// Output one row per track and frame:
//   t,track_id,status,mover,existence,x,y,vx,vy,sxx,syy,hits,motion_stat
// plus a summary on stderr (frames, detections, truncated detections, tracks, movers).
//
// What is replayed: the real TrackStore (association, IPDA, GLRT, episodes) with the deployed parameters
// (config/scot_tracker.yaml: sigma_a 0.15, n_sep 0; Arena camera: fx 337.2, hfov 87 deg), the node's TF /
// ground filter / covariance / truncation logic. What is not: the depth-image occlusion P_D (P_D = table
// value inside the FOV, so occluded tracks lose a little more existence than in the closed loop) and the
// appearance evidence (no crops).  Mover flags depend only on the associated detections, so the numbers
// are comparable between models; absolute track lifetimes are not those of the closed loop.
//
// --model legacy : extent-free covariance (isotropic sigma_body), no truncation handling (the tracker as of
//                  2026-11-06); with --fov euclid also the old Euclidean range limit
// --model extent : covariance with the detection's width / thickness, no truncation handling
// --model full   : extent covariance + image-border truncation (default, the deployed model)
#include <umap/scot/track_store.h>
#include <umap/scot/visibility.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

using namespace scot;

namespace {

struct CsvRow {
  std::map<std::string, double> v;
  double get(const std::string& k, double dflt = std::nan("")) const {
    std::map<std::string, double>::const_iterator it = v.find(k);
    return it == v.end() ? dflt : it->second;
  }
};

std::vector<CsvRow> readCsv(const std::string& path) {
  std::ifstream f(path.c_str());
  if (!f) {
    std::fprintf(stderr, "cannot open %s\n", path.c_str());
    std::exit(2);
  }
  std::string line;
  std::getline(f, line);
  if (!line.empty() && line.back() == '\r') line.pop_back();  // python csv writes CRLF
  std::vector<std::string> head;
  {
    std::stringstream ss(line);
    std::string c;
    while (std::getline(ss, c, ',')) head.push_back(c);
  }
  std::vector<CsvRow> rows;
  while (std::getline(f, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line.empty()) continue;
    std::stringstream ss(line);
    std::string c;
    CsvRow r;
    for (size_t i = 0; i < head.size() && std::getline(ss, c, ','); ++i) r.v[head[i]] = std::strtod(c.c_str(), nullptr);
    rows.push_back(r);
  }
  return rows;
}

// Optical frame (x right, y down, z forward) of a level-roll camera: heading yaw, elevation pitch.
Eigen::Matrix3d opticalRotation(double yaw, double pitch) {
  Eigen::Vector3d fwd(std::cos(yaw) * std::cos(pitch), std::sin(yaw) * std::cos(pitch), std::sin(pitch));
  Eigen::Vector3d right(std::sin(yaw), -std::cos(yaw), 0.0);
  Eigen::Vector3d down = fwd.cross(right);
  Eigen::Matrix3d R;
  R.col(0) = right;
  R.col(1) = down;
  R.col(2) = fwd;
  return R;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: track_replay RUN/csv OUT.csv [--model legacy|extent|full] [--fov axial|euclid] [--set key=value ...]\n");
    return 2;
  }
  const std::string dir = argv[1], out_path = argv[2];
  std::string model = "full", fov_mode = "axial";
  TrackStoreParams sp;
  sp.sigma_a = 0.15;  // deployed (config/scot_tracker.yaml)
  sp.n_sep = 0;
  DepthNoiseParams noise;
  noise.fx = 337.2;  // Arena camera (arena_scot_tracker.yaml)
  double fov_half_deg = 43.5, depth_min = 0.3, depth_max = 7.0, min_z = 0.1, centroid_margin = 0.3;
  int margin = 3;
  for (int i = 3; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--model" && i + 1 < argc) model = argv[++i];
    else if (a == "--fov" && i + 1 < argc) fov_mode = argv[++i];
    else if (a == "--set" && i + 1 < argc) {
      const std::string kv = argv[++i];
      const size_t eq = kv.find('=');
      const std::string k = kv.substr(0, eq);
      const double v = std::atof(kv.substr(eq + 1).c_str());
      if (k == "sigma_a") sp.sigma_a = v;
      else if (k == "motion_chi2") sp.motion_chi2 = v;
      else if (k == "glrt_min_span") sp.glrt_min_span = v;
      else if (k == "t_on") sp.t_on = v;
      else if (k == "n_on") sp.n_on = static_cast<int>(v);
      else if (k == "n_off") sp.n_off = static_cast<int>(v);
      else if (k == "v_floor") sp.v_floor = v;
      else if (k == "sigma_body") noise.sigma_body = v;
      else if (k == "sigma_trunc") noise.sigma_trunc = v;
      else if (k == "fx") noise.fx = v;
      else if (k == "trunc_margin_px") margin = static_cast<int>(v);
      else if (k == "fov_half_deg") fov_half_deg = v;
      else if (k == "depth_max") depth_max = v;
      else if (k == "centroid_margin") centroid_margin = v;
      else if (k == "lambda_fa") sp.lambda_fa = v;
      else if (k == "gate_gamma") sp.gate_gamma = v;
      else { std::fprintf(stderr, "unknown --set key %s\n", k.c_str()); return 2; }
    } else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
  }
  const bool use_extent = (model == "extent" || model == "full"), use_trunc = (model == "full");
  if (!(model == "legacy" || use_extent) || !(fov_mode == "axial" || fov_mode == "euclid")) {
    std::fprintf(stderr, "bad --model / --fov\n");
    return 2;
  }

  const std::vector<CsvRow> det_rows = readCsv(dir + "/detections.csv");
  const std::vector<CsvRow> cam_rows = readCsv(dir + "/camera_optical.csv");
  std::map<long long, size_t> cam_by_t;  // stamp in us -> row
  for (size_t i = 0; i < cam_rows.size(); ++i) cam_by_t[std::llround(cam_rows[i].get("t") * 1e6)] = i;

  // frames in stamp order (rows of one frame are contiguous; an empty frame is one sentinel row, det_id -1)
  std::vector<std::pair<double, std::vector<const CsvRow*> > > frames;
  for (size_t i = 0; i < det_rows.size(); ++i) {
    const double t = det_rows[i].get("t");
    if (frames.empty() || frames.back().first != t) frames.push_back(std::make_pair(t, std::vector<const CsvRow*>()));
    if (det_rows[i].get("det_id") >= 0) frames.back().second.push_back(&det_rows[i]);
  }
  const bool have_boxes = !det_rows.empty() && det_rows[0].v.count("u_min") && det_rows[0].v.count("img_w");

  TrackStore store(sp);
  std::ofstream out(out_path.c_str());
  out << "t,track_id,status,mover,existence,x,y,vx,vy,sxx,syy,hits,motion_stat\n";
  out.precision(9);
  std::ofstream mout((out_path + ".modes.csv").c_str());
  mout << "t,track_id,status,mover,existence,radius,z,episode_id,ambiguity_mass,n_candidates,mode_idx,weight,x0,x1,x2,x3";
  for (int i = 0; i < 16; ++i) mout << ",P" << i;
  mout << "\n";
  mout.precision(9);
  std::ofstream fout((out_path + ".frames.csv").c_str());
  fout << "t,n_det,n_episodes_open,n_branches,n_opened,n_closed\n";
  fout.precision(9);
  long n_dets = 0, n_trunc_lr = 0, n_trunc_tb = 0, n_nocam = 0, n_bad_tf = 0, n_no_box = 0;
  double max_tf_err = 0.0;
  for (size_t fi = 0; fi < frames.size(); ++fi) {
    const double t = frames[fi].first;
    std::map<long long, size_t>::const_iterator cit = cam_by_t.find(std::llround(t * 1e6));
    if (cit == cam_by_t.end()) { ++n_nocam; continue; }
    const CsvRow& cr = cam_rows[cit->second];
    const Eigen::Matrix3d R = opticalRotation(cr.get("yaw"), cr.get("pitch"));
    const Eigen::Vector3d trans(cr.get("x"), cr.get("y"), cr.get("z"));
    TrackStore::DetVec dets;
    for (size_t k = 0; k < frames[fi].second.size(); ++k) {
      const CsvRow& r = *frames[fi].second[k];
      const Eigen::Vector3d p_cam(r.get("cx"), r.get("cy"), r.get("cz"));
      const Eigen::Vector3d p_odom_csv(r.get("x"), r.get("y"), r.get("z"));
      const Eigen::Vector3d p_out = R * p_cam + trans;
      const double err = (p_out - p_odom_csv).norm();  // the camera pose rows must reproduce the csv odom positions
      max_tf_err = std::max(max_tf_err, err);
      if (err > 1e-2) ++n_bad_tf;
      if (p_odom_csv.z() < min_z) continue;  // node ground filter
      Detection d;
      d.id = static_cast<int>(r.get("det_id"));
      d.z = p_odom_csv.head<2>();
      d.width = r.get("width");
      d.height = r.get("height");
      d.thickness = r.get("thickness");
      d.z_height = p_odom_csv.z();
      d.depth = p_cam.z();
      MeasurementExtent ext;
      if (have_boxes && std::isfinite(r.get("u_min")) && std::isfinite(r.get("img_w"))) {
        const double u0 = r.get("u_min"), u1 = r.get("u_max"), v0 = r.get("v_min"), v1 = r.get("v_max");
        const double iw = r.get("img_w"), ih = r.get("img_h");
        d.has_box = true;
        d.truncated_lr = (u0 <= margin) || (u1 >= iw - margin);
        d.truncated_tb = (v0 <= margin) || (v1 >= ih - margin);
      } else {
        ++n_no_box;
      }
      if (d.truncated_lr) ++n_trunc_lr;  // counted for every model; only model full acts on the flag
      if (d.truncated_tb) ++n_trunc_tb;
      if (!use_trunc) d.truncated_lr = false;
      if (use_extent) {
        ext.width = d.width;
        ext.thickness = d.thickness;
        ext.truncated_lr = d.truncated_lr;
        d.R = measurementCovariance(p_cam, R, noise, ext);
      } else {
        d.R = measurementCovariance(p_cam, R, noise);
      }
      ++n_dets;
      dets.push_back(d);
    }
    const double cx = trans.x(), cy = trans.y(), ax = R(0, 2), ay = R(1, 2), half = fov_half_deg * M_PI / 180.0;
    const double dmin = depth_min, dmax = depth_max + (fov_mode == "axial" ? centroid_margin : 0.0);
    const bool axial = (fov_mode == "axial");
    const FovPredicate fov = [=](const Eigen::Vector2d& pos) -> bool {
      const double dx = pos.x() - cx, dy = pos.y() - cy;
      if (axial) {
        const double depth = dx * ax + dy * ay, lateral = -dx * ay + dy * ax;
        return depth >= dmin && depth <= dmax && std::fabs(std::atan2(lateral, depth)) <= half;
      }
      const double rr = std::sqrt(dx * dx + dy * dy);  // legacy: Euclidean range
      if (!(rr >= dmin && rr <= dmax)) return false;
      const double a = std::atan2(dy, dx) - std::atan2(ay, ax);
      return std::fabs(std::atan2(std::sin(a), std::cos(a))) <= half;
    };
    const Eigen::Matrix3d rotT = R.transpose();
    const Pinhole cam;
    const PdTable table;
    VisibilityParams vp;
    vp.depth_min = depth_min;
    vp.depth_max = depth_max + (fov_mode == "axial" ? centroid_margin : 0.0);
    const double p_d = sp.p_d;
    const bool axial2 = axial;
    const PdFunction pd_fn = [=](const Track& tr, const Eigen::Vector2d& pos) -> double {
      const Eigen::Vector3d p_cam = rotT * (Eigen::Vector3d(pos.x(), pos.y(), tr.z) - trans);
      if (!axial2) {  // legacy: horizontal range limit inside visibilityPd
        const double rr = std::sqrt(p_cam.x() * p_cam.x() + p_cam.z() * p_cam.z());
        return (p_cam.z() > 0.05 && rr >= vp.depth_min && rr <= vp.depth_max) ? p_d : 0.0;
      }
      return visibilityPd(p_cam, cam, DepthView(), table, p_d, vp);
    };
    if (!store.process(t, dets, fov, pd_fn)) continue;
    {
      const FrameStats& fs = store.stats();
      fout << t << "," << dets.size() << "," << fs.n_episodes_open << "," << fs.n_branches << "," << fs.n_episodes_opened << "," << fs.n_episodes_closed << "\n";
    }
    for (size_t i = 0; i < store.tracks().size(); ++i) {
      const Track& tr = store.tracks()[i];
      out << t << "," << tr.id << "," << static_cast<int>(tr.status) << "," << (tr.mover ? 1 : 0) << "," << tr.r << "," << tr.kf.x(0)
          << "," << tr.kf.x(1) << "," << tr.kf.x(2) << "," << tr.kf.x(3) << "," << tr.kf.P(0, 0) << "," << tr.kf.P(1, 1) << "," << tr.hits
          << "," << tr.motion_m << "\n";
      for (size_t b = 0; b < tr.modes.size(); ++b) {
        const TrackMode& md = tr.modes[b];
        mout << t << "," << tr.id << "," << static_cast<int>(tr.status) << "," << (tr.mover ? 1 : 0) << "," << tr.r << ","
             << tr.radius(sp) << "," << tr.z << "," << tr.episode_id << "," << tr.ambiguity_mass << "," << tr.n_candidates << ","
             << b << "," << md.weight << "," << md.kf.x(0) << "," << md.kf.x(1) << "," << md.kf.x(2) << "," << md.kf.x(3);
        for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) mout << "," << md.kf.P(i, j);
        mout << "\n";
      }
    }
  }
  std::fprintf(stderr,
               "replay %s: model %s fov %s | frames %zu (no camera pose %ld) detections %ld, truncated l/r %ld t/b %ld, without box info %ld%s | "
               "max |R p_cam + t - csv odom| %.2e m (%ld above 1 cm)\n",
               dir.c_str(), model.c_str(), fov_mode.c_str(), frames.size(), n_nocam, n_dets, n_trunc_lr, n_trunc_tb, n_no_box,
               have_boxes ? "" : " [csv has no box columns]", max_tf_err, n_bad_tf);
  return 0;
}
