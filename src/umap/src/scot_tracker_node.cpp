// scot_tracker_node.cpp -- ROS wrapper around scot::TrackStore (SCOT v2 tracker, D1 + D2).
//
// Subscribes the U-depth detections (3D boxes in the camera optical frame, 2D boxes cached by
// stamp), looks up TF once per frame AT THE MESSAGE STAMP, hands odom-frame detections to the
// ROS-free TrackStore and publishes
//   /scot/tracks             umap/ScotTrackArray     every frame, also empty; header.stamp = sensor stamp;
//                            movers only (publish_static: all), TENTATIVE / CONFIRMED / COASTING with existence r
//   /scot/tracker_details    umap/TrackerDetailArray legacy view of the same tracks (best mode)
//   /scot/tracker_ms         std_msgs/Float32        processing time of the frame [ms]
//   /scot/appearance_request umap/AppearanceRequest  crop requests (new tracks, ambiguity, refresh)
//   /scot/tracks_debug       std_msgs/Float64MultiArray  (freespace/mode != off or debug_tracks) every track per frame: mover flag, GLRT T,
//                            free-space evidence, counters; columns in layout.dim[1].label
//   /scot/freespace_stats    std_msgs/Float64MultiArray  (freespace/mode != off) per frame: rays, voxels, timing
// mover_test: glrt (default) | dodt_vote. dodt_vote decides the mover flag with DODT's point-level voting (dodt_vote.h): the
// node extracts each detection's member points from the depth image (2D box, axial-depth slab of the 3D box, ground cut)
// and hands the camera pose of the frame to the store.
// and subscribes
//   depth image (+ camera_info)   -> visibility-aware P_D per track (depth_buffer_ keyed by stamp)
//   /scot/appearance_result       umap/AppearanceResult -> delayed appearance evidence
// Time only advances through TrackStore (scot::predictTo); ros::Time::now() is never used for
// filtering. No ROS_INFO in the per-frame path.
//
// Assumption (checked once, warned): the depth image is expressed in the same optical frame as
// the 3D boxes (aligned depth / simulation camera), so its pixels are projected with the TF of
// the boxes' frame_id.
#include <ros/ros.h>
#include <cv_bridge/cv_bridge.h>
#include <geometry_msgs/TransformStamped.h>
#include <sensor_msgs/CameraInfo.h>
#include <sensor_msgs/Image.h>
#include <sensor_msgs/image_encodings.h>
#include <std_msgs/Float32.h>
#include <std_msgs/Float64MultiArray.h>
#include <tf2/exceptions.h>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>

#include <umap/AppearanceRequest.h>
#include <umap/AppearanceResult.h>
#include <umap/BoundingBoxes2D.h>
#include <umap/BoundingBoxes3D.h>
#include <umap/ScotTrack.h>
#include <umap/ScotTrackArray.h>
#include <umap/ScotTrackMode.h>
#include <umap/TrackerDetail.h>
#include <umap/TrackerDetailArray.h>
#include <umap/scot/freespace.h>
#include <umap/scot/track_store.h>
#include <umap/scot/visibility.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <map>
#include <string>
#include <vector>

namespace {

template <typename T>
void getParam(ros::NodeHandle& n, const std::string& name, T& v) {
  n.param<T>(name, v, T(v));  // the current value is the default
}

class ScotTrackerNode {
 public:
  ~ScotTrackerNode() {
    ROS_INFO("[scot_tracker] frames %u (no 2D boxes %u, 2D/3D mismatch %u); detections %lu (truncated left/right %lu, top/bottom %lu, range edge %lu, U-map continuation %lu (flagged %lu, censor %s))",
             frames_total_, frames_no_2d_, frames_misaligned_, dets_total_, dets_trunc_lr_, dets_trunc_tb_, dets_trunc_range_,
             dets_trunc_um_, dets_cont_flagged_, um_cont_censor_ ? "on" : "off");
  }

  ScotTrackerNode(ros::NodeHandle& nh, ros::NodeHandle& pnh) : tf_listener_(tf_buffer_) {
    loadParams(pnh);
    store_ = scot::TrackStore(store_params_);

    tracks_pub_ = nh.advertise<umap::ScotTrackArray>(topic_tracks_, 10);
    details_pub_ = nh.advertise<umap::TrackerDetailArray>(topic_details_, 10);
    ms_pub_ = nh.advertise<std_msgs::Float32>(topic_ms_, 10);
    if (store_params_.fs_mode > 0 || debug_tracks_) dbg_pub_ = nh.advertise<std_msgs::Float64MultiArray>("/scot/tracks_debug", 10);
    if (store_params_.fs_mode > 0) fs_stats_pub_ = nh.advertise<std_msgs::Float64MultiArray>("/scot/freespace_stats", 10);
    app_req_pub_ = nh.advertise<umap::AppearanceRequest>(topic_app_request_, 10);
    boxes2d_sub_ = nh.subscribe(topic_boxes2d_, queue_size_, &ScotTrackerNode::boxes2DCallback, this);
    boxes3d_sub_ = nh.subscribe(topic_boxes3d_, queue_size_, &ScotTrackerNode::boxes3DCallback, this);
    app_res_sub_ = nh.subscribe(topic_app_result_, 20, &ScotTrackerNode::appearanceCallback, this);
    if (use_depth_) {
      depth_sub_ = nh.subscribe(topic_depth_, 2, &ScotTrackerNode::depthCallback, this);
      info_sub_ = nh.subscribe(topic_camera_info_, 1, &ScotTrackerNode::cameraInfoCallback, this);
    }
    ROS_INFO("[scot_tracker] mover_test %s%s", store_params_.mover_test == 1 ? "dodt_vote" : "glrt",
             store_params_.mover_test == 1 ? "" : " (GLRT + hysteresis, unchanged)");
    if (store_params_.mover_test == 1)
      ROS_INFO("[scot_tracker] dodt_vote: frame_skip %d vel_thresh %.3f vote_thresh %.2f max_skip_ratio %.2f force %d/%d consistency %d "
               "dt %.4f fov tan %.0f/%.0f deg depth_max %.1f | points: stride %d voxel %.3f ground_z = floor_z %.3f + %.2f",
               store_params_.dv.frame_skip, store_params_.dv.vel_thresh, store_params_.dv.vote_thresh,
               store_params_.dv.max_skip_ratio, store_params_.dv.force_frames, store_params_.dv.force_range,
               store_params_.dv.consistency, store_params_.dv.dt, store_params_.dv.fov_htan_deg,
               store_params_.dv.fov_vtan_deg, store_params_.dv.fov_depth_max, dv_pixel_stride_, dv_voxel_,
               fs_params_.floor_z, dv_ground_height_);
    ROS_INFO("[scot_tracker] variant params: birth_suppress_gamma %.2f range_edge_censor %d (max %.3f m, margin %.4f m) debug_tracks %d",
             store_params_.birth_suppress_gamma, range_edge_censor_ ? 1 : 0, range_edge_max_, range_edge_bin_, debug_tracks_ ? 1 : 0);
    ROS_INFO("[scot_tracker] V5/V6 params: coast_mover %s umap_continuation_censor %d", store_params_.coast_mover == 1 ? "drop" : "keep",
             um_cont_censor_ ? 1 : 0);
    ROS_INFO("[scot_tracker] up: boxes %s -> %s, depth %s (%s), appearance %s <-> %s", topic_boxes3d_.c_str(),
             topic_tracks_.c_str(), use_depth_ ? topic_depth_.c_str() : "off", topic_camera_info_.c_str(),
             topic_app_request_.c_str(), topic_app_result_.c_str());
  }

 private:
  void loadParams(ros::NodeHandle& pnh) {
    scot::TrackStoreParams& p = store_params_;
    getParam(pnh, "sigma_a", p.sigma_a);
    getParam(pnh, "sigma_v0", p.sigma_v0);
    getParam(pnh, "p_d", p.p_d);
    getParam(pnh, "p_d_floor", p.p_d_floor);
    getParam(pnh, "lambda_fa", p.lambda_fa);
    getParam(pnh, "gate_gamma", p.gate_gamma);
    getParam(pnh, "k_best", p.k_best);
    getParam(pnh, "p_survive", p.p_survive);
    getParam(pnh, "r_birth", p.r_birth);
    getParam(pnh, "birth_suppress_gamma", p.birth_suppress_gamma);
    getParam(pnh, "r_confirm", p.r_confirm);
    getParam(pnh, "min_hits", p.min_hits);
    getParam(pnh, "r_min", p.r_min);
    getParam(pnh, "sigma_pos_max", p.sigma_pos_max);
    getParam(pnh, "t_glrt", p.t_glrt);
    getParam(pnh, "glrt_min_samples", p.glrt_min_samples);
    getParam(pnh, "glrt_min_span", p.glrt_min_span);
    getParam(pnh, "motion_chi2", p.motion_chi2);
    getParam(pnh, "v_floor", p.v_floor);
    getParam(pnh, "n_on", p.n_on);
    getParam(pnh, "t_on", p.t_on);
    getParam(pnh, "n_off", p.n_off);
    getParam(pnh, "size_alpha", p.size_alpha);
    getParam(pnh, "radius_min", p.radius_min);
    getParam(pnh, "radius_max", p.radius_max);
    // ambiguity episodes
    getParam(pnh, "risk_epsilon", p.risk_epsilon);
    getParam(pnh, "beta", p.beta);
    getParam(pnh, "K_max", p.K_max);
    getParam(pnh, "eps_w", p.eps_w);
    getParam(pnh, "n_sep", p.n_sep);
    getParam(pnh, "t_episode_max", p.t_episode_max);
    getParam(pnh, "episode_log_path", p.episode_log_path);
    // appearance
    getParam(pnh, "app/mu_same", p.app.mu_same);
    getParam(pnh, "app/sd_same", p.app.sd_same);
    getParam(pnh, "app/mu_diff", p.app.mu_diff);
    getParam(pnh, "app/sd_diff", p.app.sd_diff);
    getParam(pnh, "app/llr_max", p.app.llr_max);
    getParam(pnh, "app/alpha", p.app.alpha);
    getParam(pnh, "t_app_refresh", p.t_app_refresh);
    getParam(pnh, "app_max_per_frame", p.app_max_per_frame);
    getParam(pnh, "app_depth_margin", p.app_depth_margin);
    getParam(pnh, "app_horizon", p.app_horizon);
    getParam(pnh, "margin_hold", p.margin_hold);
    // free-space evidence (freespace.h); mode comes from the launch (default off)
    {
      std::string mode = "off";
      getParam(pnh, "freespace/mode", mode);
      if (mode == "off") p.fs_mode = 0;
      else if (mode == "shadow") p.fs_mode = 1;
      else if (mode == "on") p.fs_mode = 2;
      else {
        ROS_FATAL("[scot_tracker] freespace/mode must be off|shadow|on, got '%s'", mode.c_str());
        ros::shutdown();
        std::exit(2);
      }
      getParam(pnh, "freespace/voxel", fs_params_.voxel);
      getParam(pnh, "freespace/tau_w", fs_params_.tau_w);
      getParam(pnh, "freespace/floor_z", fs_params_.floor_z);
      getParam(pnh, "freespace/band_lo", fs_params_.band_lo);
      getParam(pnh, "freespace/band_hi", fs_params_.band_hi);
      getParam(pnh, "freespace/grid_xy", fs_params_.grid_xy);
      getParam(pnh, "freespace/ray_stride", fs_params_.ray_stride);
      getParam(pnh, "freespace/det_stride", fs_params_.det_stride);
      getParam(pnh, "freespace/eps", p.fs_eps);
      getParam(pnh, "freespace/fp_k", p.fs_fp_k);
      p.fs_voxel = fs_params_.voxel;
      p.fs_grid_xy = fs_params_.grid_xy;
    }

    // mover test selection (default glrt = unchanged behaviour) and the parameters of dodt_vote
    {
      std::string mt = "glrt";
      getParam(pnh, "mover_test", mt);
      if (mt == "glrt") p.mover_test = 0;
      else if (mt == "dodt_vote") p.mover_test = 1;
      else {
        ROS_FATAL("[scot_tracker] mover_test must be glrt|dodt_vote, got '%s'", mt.c_str());
        ros::shutdown();
        std::exit(2);
      }
      getParam(pnh, "dodt_vote/frame_skip", p.dv.frame_skip);
      getParam(pnh, "dodt_vote/dynamic_velocity_threshold", p.dv.vel_thresh);
      getParam(pnh, "dodt_vote/dynamic_voting_threshold", p.dv.vote_thresh);
      getParam(pnh, "dodt_vote/maximum_skip_ratio", p.dv.max_skip_ratio);
      getParam(pnh, "dodt_vote/frames_force_dynamic", p.dv.force_frames);
      getParam(pnh, "dodt_vote/frames_force_dynamic_check_range", p.dv.force_range);
      getParam(pnh, "dodt_vote/dynamic_consistency_threshold", p.dv.consistency);
      getParam(pnh, "dodt_vote/time_difference", p.dv.dt);
      getParam(pnh, "dodt_vote/fov_htan_deg", p.dv.fov_htan_deg);
      getParam(pnh, "dodt_vote/fov_vtan_deg", p.dv.fov_vtan_deg);
      getParam(pnh, "dodt_vote/depth_max_value", p.dv.fov_depth_max);
      getParam(pnh, "dodt_vote/pixel_stride", dv_pixel_stride_);
      getParam(pnh, "dodt_vote/voxel", dv_voxel_);
      getParam(pnh, "dodt_vote/ground_height", dv_ground_height_);
    }

    getParam(pnh, "noise/fx", noise_.fx);
    getParam(pnh, "noise/sigma_px", noise_.sigma_px);
    getParam(pnh, "noise/depth_quad", noise_.depth_quad);
    getParam(pnh, "noise/sigma_body", noise_.sigma_body);
    getParam(pnh, "noise/sigma_trunc", noise_.sigma_trunc);
    getParam(pnh, "trunc_margin_px", trunc_margin_px_);
    // Range-edge censoring: the far face of a detection at the detector's depth cutoff is treated like an
    // image-border truncation. The cutoff and the margin (one depth bin) come from the U-map's own parameters.
    getParam(pnh, "range_edge_censor", range_edge_censor_);
    // V6: U-map continuation censoring (default off). The detector flags every box whose U-map surface continues past its left / right
    // edge (BoundingBoxes2D.cont_left / cont_right); the tracker uses the flags only when this is on.
    getParam(pnh, "umap_continuation_censor", um_cont_censor_);
    // V5: mover flag of a coasting track (keep = today, drop = published as non-mover while it has no associated detection)
    {
      std::string cm = "keep";
      getParam(pnh, "coast_mover", cm);
      if (cm == "keep") store_params_.coast_mover = 0;
      else if (cm == "drop") store_params_.coast_mover = 1;
      else {
        ROS_FATAL("[scot_tracker] coast_mover must be keep|drop, got '%s'", cm.c_str());
        ros::shutdown();
        std::exit(2);
      }
    }
    getParam(pnh, "debug_tracks", debug_tracks_);
    if (range_edge_censor_) {
      double max_dist = 0.0, min_dist = 0.0, depth_factor = 1.0;
      int hist_size = 0;
      const bool ok = ros::param::get("/umap_node/max_dist", max_dist) && ros::param::get("/umap_node/hist_size", hist_size);
      ros::param::get("/umap_node/min_dist", min_dist);
      ros::param::get("/umap_node/depth_factor", depth_factor);
      if (!ok || hist_size <= 0 || !(depth_factor > 0.0) || !(max_dist > min_dist)) {
        ROS_FATAL("[scot_tracker] range_edge_censor needs /umap_node/{max_dist,hist_size} (min_dist, depth_factor optional)");
        ros::shutdown();
        std::exit(2);
      }
      range_edge_max_ = max_dist / depth_factor;                                  // [m]
      range_edge_bin_ = (max_dist - min_dist) / hist_size / depth_factor;         // [m] one U-map depth bin (umap_core.h binWidthM)
    }

    // visibility-aware P_D
    getParam(pnh, "use_depth", use_depth_);
    getParam(pnh, "depth_scale", depth_scale_);
    getParam(pnh, "depth_stamp_tol", depth_stamp_tol_);
    getParam(pnh, "depth_buffer_size", depth_buffer_size_);
    getParam(pnh, "vis/p_d_occluded", vis_.p_d_occluded);
    getParam(pnh, "vis/occl_margin", vis_.occl_margin);
    getParam(pnh, "vis/window_half", vis_.window_half);
    getParam(pnh, "vis/min_valid_frac", vis_.min_valid_frac);
    getParam(pnh, "pd_table/range", pd_table_.range);
    getParam(pnh, "pd_table/pd", pd_table_.pd);
    getParam(pnh, "camera/fx", cam_.fx);
    getParam(pnh, "camera/fy", cam_.fy);
    getParam(pnh, "camera/cx", cam_.cx);
    getParam(pnh, "camera/cy", cam_.cy);

    getParam(pnh, "output_frame", output_frame_);
    getParam(pnh, "tf_timeout", tf_timeout_);
    getParam(pnh, "min_obstacle_z", min_obstacle_z_);
    getParam(pnh, "publish_static", publish_static_);
    getParam(pnh, "reset_on_time_jump", reset_jump_);
    getParam(pnh, "fov_half_angle_deg", fov_half_deg_);
    // Sensing range = axial depth z (optical axis), see visibility.h. The old names fov_*_range
    // are still read (they meant the same limits in the yaml, but were applied as Euclidean range).
    getParam(pnh, "fov_min_depth", fov_min_depth_);
    getParam(pnh, "fov_max_depth", fov_max_depth_);
    if (pnh.hasParam("fov_min_range") || pnh.hasParam("fov_max_range")) {
      getParam(pnh, "fov_min_range", fov_min_depth_);
      getParam(pnh, "fov_max_range", fov_max_depth_);
      ROS_WARN("[scot_tracker] fov_min_range / fov_max_range are deprecated aliases of fov_min_depth / fov_max_depth (axial depth)");
    }
    getParam(pnh, "fov_centroid_margin", fov_centroid_margin_);
    // The detector limits the depth of the object's FRONT face (max_dist); a track state is the centroid,
    // up to half the object's thickness further away. The state-space range test therefore accepts
    // fov_max_depth + fov_centroid_margin (without it a detection at the sensor limit has P_D = 0).
    vis_.depth_min = fov_min_depth_;
    vis_.depth_max = fov_max_depth_ + fov_centroid_margin_;
    fs_params_.depth_min = fov_min_depth_;
    fs_params_.depth_max = fov_max_depth_;
    fs_map_.configure(fs_params_);

    getParam(pnh, "queue_size", queue_size_);
    getParam(pnh, "topic_boxes3d", topic_boxes3d_);
    getParam(pnh, "topic_boxes2d", topic_boxes2d_);
    getParam(pnh, "topic_tracks", topic_tracks_);
    getParam(pnh, "topic_details", topic_details_);
    getParam(pnh, "topic_ms", topic_ms_);
    getParam(pnh, "topic_depth", topic_depth_);
    getParam(pnh, "topic_camera_info", topic_camera_info_);
    getParam(pnh, "topic_appearance_request", topic_app_request_);
    getParam(pnh, "topic_appearance_result", topic_app_result_);
  }

  // 2D boxes are cached by stamp (appearance requests and image-border truncation).
  void boxes2DCallback(const umap::BoundingBoxes2D::ConstPtr& msg) {
    cache2d_[msg->header.stamp] = *msg;
    while (cache2d_.size() > 16) cache2d_.erase(cache2d_.begin());
  }

  // Depth image in metres, kept by stamp for the visibility test.
  void depthCallback(const sensor_msgs::Image::ConstPtr& msg) {
    try {
      cv_bridge::CvImagePtr cv = cv_bridge::toCvCopy(msg, sensor_msgs::image_encodings::TYPE_32FC1);
      if (depth_scale_ != 1.0) cv->image.convertTo(cv->image, CV_32F, depth_scale_);
      if (!cv->image.isContinuous()) cv->image = cv->image.clone();
      depth_buffer_[msg->header.stamp] = cv->image;
      depth_frame_id_ = msg->header.frame_id;
      while (static_cast<int>(depth_buffer_.size()) > depth_buffer_size_) depth_buffer_.erase(depth_buffer_.begin());
    } catch (const cv_bridge::Exception& ex) {
      ROS_WARN_THROTTLE(5.0, "[scot_tracker] depth image conversion failed: %s", ex.what());
    }
  }

  void cameraInfoCallback(const sensor_msgs::CameraInfo::ConstPtr& msg) {
    if (have_info_ || msg->K[0] <= 0.0) return;
    cam_.fx = msg->K[0];
    cam_.fy = msg->K[4];
    cam_.cx = msg->K[2];
    cam_.cy = msg->K[5];
    have_info_ = true;
    ROS_INFO("[scot_tracker] camera_info: fx %.1f fy %.1f cx %.1f cy %.1f", cam_.fx, cam_.fy, cam_.cx, cam_.cy);
    ROS_INFO("[scot_tracker] freespace: mode %s voxel %.2f tau_w %d floor_z %.3f band_lo %.2f band_hi %.2f grid_xy %.1f ray_stride %d (effective %d) det_stride %d depth [%.2f, %.2f] eps %.3f fp_k %.4f",
             store_params_.fs_mode == 0 ? "off" : (store_params_.fs_mode == 1 ? "shadow" : "on"), fs_params_.voxel,
             fs_params_.tau_w, fs_params_.floor_z, fs_params_.band_lo, fs_params_.band_hi, fs_params_.grid_xy,
             fs_params_.ray_stride, fs_map_.rayStride(cam_), fs_params_.det_stride, fs_params_.depth_min,
             fs_params_.depth_max, store_params_.fs_eps, store_params_.fs_fp_k);
  }

  // Closest buffered depth image within depth_stamp_tol_ of `stamp` (nullptr if none).
  const cv::Mat* findDepth(const ros::Time& stamp) const {
    if (depth_buffer_.empty()) return nullptr;
    std::map<ros::Time, cv::Mat>::const_iterator hi = depth_buffer_.lower_bound(stamp);
    const cv::Mat* best = nullptr;
    double best_dt = depth_stamp_tol_ + 1e-9;
    if (hi != depth_buffer_.end()) {
      const double d = (hi->first - stamp).toSec();
      if (d <= best_dt) {
        best_dt = d;
        best = &hi->second;
      }
    }
    if (hi != depth_buffer_.begin()) {
      std::map<ros::Time, cv::Mat>::const_iterator lo = hi;
      --lo;
      const double d = (stamp - lo->first).toSec();
      if (d <= best_dt) best = &lo->second;
    }
    return best;
  }

  void appearanceCallback(const umap::AppearanceResult::ConstPtr& msg) {
    const double stamp = msg->header.stamp.toSec();
    const size_t n = msg->det_ids.size();
    for (size_t i = 0; i < n; ++i) {
      const bool valid = i < msg->valid.size() && msg->valid[i] && i < msg->embeddings.size() && !msg->embeddings[i].data.empty();
      if (!valid) {
        store_.addAppearance(stamp, static_cast<int>(msg->det_ids[i]), Eigen::VectorXf(), false);
        continue;
      }
      const std::vector<float>& dat = msg->embeddings[i].data;
      const Eigen::VectorXf e = Eigen::Map<const Eigen::VectorXf>(dat.data(), static_cast<Eigen::Index>(dat.size()));
      store_.addAppearance(stamp, static_cast<int>(msg->det_ids[i]), e, true);
    }
  }

  void boxes3DCallback(const umap::BoundingBoxes3D::ConstPtr& msg) {
    const std::chrono::steady_clock::time_point t_start = std::chrono::steady_clock::now();
    const ros::Time stamp = msg->header.stamp;
    const double t = stamp.toSec();
    const size_t n = msg->box_ids.size();
    if (msg->x.size() < n || msg->y.size() < n || msg->z.size() < n || msg->width.size() < n ||
        msg->height.size() < n || msg->thickness.size() < n) {
      ROS_WARN_THROTTLE(5.0, "[scot_tracker] inconsistent array sizes in BoundingBoxes3D, frame dropped");
      return;
    }

    // Sim reset / bag loop: stamps jump back by more than reset_jump_ -> start from scratch.
    if (have_stamp_ && t < last_stamp_ - reset_jump_) {
      ROS_WARN("[scot_tracker] time jumped back %.2f s -> %.2f s, resetting tracks", last_stamp_, t);
      store_.reset();
      fs_map_.reset();
      depth_buffer_.clear();
      cache2d_.clear();
    }

    // TF once per frame, at the message stamp.
    Eigen::Matrix3d rot = Eigen::Matrix3d::Identity();  // optical -> output frame
    Eigen::Vector3d trans = Eigen::Vector3d::Zero();    // optical origin in output frame
    const std::string& src = msg->header.frame_id;
    if (!src.empty() && src != output_frame_) {
      try {
        const geometry_msgs::TransformStamped tfs =
            tf_buffer_.lookupTransform(output_frame_, src, stamp, ros::Duration(tf_timeout_));
        const geometry_msgs::Quaternion& q = tfs.transform.rotation;
        Eigen::Quaterniond qe(q.w, q.x, q.y, q.z);
        qe.normalize();
        rot = qe.toRotationMatrix();
        trans << tfs.transform.translation.x, tfs.transform.translation.y, tfs.transform.translation.z;
      } catch (const tf2::TransformException& ex) {
        ROS_WARN_THROTTLE(1.0, "[scot_tracker] TF %s <- %s @ %.3f failed: %s -- frame skipped (no message)",
                          output_frame_.c_str(), src.c_str(), t, ex.what());
        return;  // unknown, not "nothing there": publish nothing
      }
    }

    // Detections in the output frame. The 2D boxes of the same stamp are index-aligned with the 3D
    // boxes (umap publishes both lists from one pass and drops the same boxes from each); a stamp
    // without 2D boxes or with different box lists is reported loudly, and the frame then has no
    // truncation information (no box = not flagged).
    const std::map<ros::Time, umap::BoundingBoxes2D>::const_iterator it2 = cache2d_.find(stamp);
    const umap::BoundingBoxes2D* b2 = (it2 == cache2d_.end()) ? nullptr : &it2->second;
    ++frames_total_;
    if (b2 == nullptr) {
      ++frames_no_2d_;
      ROS_ERROR_THROTTLE(5.0, "[scot_tracker] no 2D boxes for stamp %.3f (%u of %u frames so far): truncation is not detected in these frames",
                         t, frames_no_2d_, frames_total_);
    } else if (b2->box_ids.size() != n || b2->x.size() < n || b2->y.size() < n || b2->width.size() < n ||
               b2->height.size() < n) {
      ++frames_misaligned_;
      ROS_ERROR_THROTTLE(5.0, "[scot_tracker] 2D/3D box lists differ at stamp %.3f (%zu 2D vs %zu 3D boxes; %u frames so far): 2D boxes ignored for this frame",
                         t, b2->box_ids.size(), n, frames_misaligned_);
      b2 = nullptr;
    }
    const int img_w = (b2 != nullptr && b2->image_width > 0) ? static_cast<int>(b2->image_width)
                                                              : static_cast<int>(msg->image_width);
    const int img_h = (b2 != nullptr && b2->image_height > 0) ? static_cast<int>(b2->image_height)
                                                               : static_cast<int>(msg->image_height);
    scot::TrackStore::DetVec dets;
    dets.reserve(n);
    for (size_t i = 0; i < n; ++i) {
      const Eigen::Vector3d p_cam(msg->x[i], msg->y[i], msg->z[i]);
      const Eigen::Vector3d p_out = rot * p_cam + trans;
      // Ground filter (as in v1): drop detections on/below the floor. NaN passes here and is
      // rejected by the TrackStore, which keeps it away from the KF.
      if (p_out.z() < min_obstacle_z_) continue;
      scot::Detection d;
      d.id = static_cast<int>(msg->box_ids[i]);
      d.z = p_out.head<2>();
      d.width = msg->width[i];
      d.height = msg->height[i];
      d.thickness = msg->thickness[i];
      d.z_height = p_out.z();
      d.depth = p_cam.z();
      if (b2 != nullptr) {
        if (b2->box_ids[i] != msg->box_ids[i]) {  // same index must mean same box
          ++frames_misaligned_;
          ROS_ERROR_THROTTLE(5.0, "[scot_tracker] box id %u (3D) != %u (2D) at index %zu, stamp %.3f: 2D box ignored",
                             msg->box_ids[i], b2->box_ids[i], i, t);
        } else {
          d.has_box = true;
          d.box_x = static_cast<int>(b2->x[i]);
          d.box_y = static_cast<int>(b2->y[i]);
          d.box_w = static_cast<int>(b2->width[i]);
          d.box_h = static_cast<int>(b2->height[i]);
          // Image-border truncation: the box edge is at (or within the margin of) the border, so the
          // object continues outside the image and the visible centroid is not its centre.
          if (img_w > 0) d.truncated_lr = d.box_x <= trunc_margin_px_ || d.box_x + d.box_w >= img_w - trunc_margin_px_;
          if (img_h > 0) d.truncated_tb = d.box_y <= trunc_margin_px_ || d.box_y + d.box_h >= img_h - trunc_margin_px_;
          if (d.truncated_lr) ++dets_trunc_lr_;
          if (d.truncated_tb) ++dets_trunc_tb_;
          // V6: the U-map surface continues past the box (flags from the detector; absent in old bags = not flagged)
          const bool cl = i < b2->cont_left.size() && b2->cont_left[i] != 0, cr = i < b2->cont_right.size() && b2->cont_right[i] != 0;
          if (cl || cr) ++dets_cont_flagged_;
          if (um_cont_censor_ && (cl || cr)) {
            d.truncated_um = true;
            ++dets_trunc_um_;
          }
        }
      }
      ++dets_total_;
      if (range_edge_censor_) {
        d.truncated_range = scot::rangeEdgeTruncated(p_cam, d.thickness, range_edge_max_, range_edge_bin_);
        if (d.truncated_range) ++dets_trunc_range_;
      }
      scot::MeasurementExtent ext;
      ext.width = d.width;
      ext.thickness = d.thickness;
      ext.truncated_lr = d.truncated_lr || d.truncated_um;  // same lateral inflation (cv_filter.h measurementCovariance)
      ext.truncated_range = d.truncated_range;
      d.R = scot::measurementCovariance(p_cam, rot, noise_, ext);
      dets.push_back(d);
    }

    // FOV predicate from the camera pose at the stamp. Range = axial depth along the optical axis
    // (the horizontal part of it; the camera is level), bearing = angle off that axis.
    const double cx = trans.x(), cy = trans.y();
    const Eigen::Vector3d axis = rot.col(2);
    const double half = fov_half_deg_ * M_PI / 180.0;
    const double dmin = fov_min_depth_, dmax = fov_max_depth_ + fov_centroid_margin_;
    const double ax = axis.x(), ay = axis.y();
    const scot::FovPredicate fov = [cx, cy, ax, ay, half, dmin, dmax](const Eigen::Vector2d& pos) -> bool {
      const double dx = pos.x() - cx, dy = pos.y() - cy;
      const double depth = dx * ax + dy * ay;    // along the optical axis
      const double lateral = -dx * ay + dy * ax; // perpendicular to it (horizontal)
      if (!(depth >= dmin && depth <= dmax)) return false;
      return std::fabs(std::atan2(lateral, depth)) <= half;
    };

    // Visibility-aware P_D: project each track's predicted centroid into the depth image of this
    // stamp. Without an image for the stamp the table value is used (counted, warned throttled).
    scot::DepthView dview;
    const cv::Mat* depth = use_depth_ ? findDepth(stamp) : nullptr;
    if (depth != nullptr && !depth->empty()) {
      dview.data = depth->ptr<float>(0);
      dview.width = depth->cols;
      dview.height = depth->rows;
      dview.stride = static_cast<int>(depth->step1());
      if (!depth_frame_checked_ && !depth_frame_id_.empty() && depth_frame_id_ != src) {
        ROS_WARN("[scot_tracker] depth frame '%s' != box frame '%s': depth is projected with the box-frame TF (assumes aligned)",
                 depth_frame_id_.c_str(), src.c_str());
      }
      depth_frame_checked_ = true;
    } else if (use_depth_) {
      ++depth_missing_;
      ROS_WARN_THROTTLE(5.0, "[scot_tracker] no depth image within %.3f s of stamp %.3f (%u frames so far): P_D from the table only",
                        depth_stamp_tol_, t, depth_missing_);
    }
    const Eigen::Matrix3d rotT = rot.transpose();
    const scot::Pinhole cam = cam_;
    const scot::PdTable table = pd_table_;
    const scot::VisibilityParams vis = vis_;
    const double p_d_default = store_params_.p_d;
    const scot::PdFunction pd_fn = [rotT, trans, cam, table, vis, p_d_default, dview](const scot::Track& tr, const Eigen::Vector2d& pos) -> double {
      const Eigen::Vector3d p_odom(pos.x(), pos.y(), tr.z);
      const Eigen::Vector3d p_cam = rotT * (p_odom - trans);
      return scot::visibilityPd(p_cam, cam, dview, table, p_d_default, vis);
    };

    // Free-space evidence: classify every detection against the map as it was BEFORE this frame,
    // then integrate the frame. Without a depth image: nothing is classified or integrated.
    double ms_classify = 0.0, ms_integrate = 0.0;
    int n_classified = 0;
    if (store_params_.fs_mode > 0 && dview.valid()) {
      const std::chrono::steady_clock::time_point c0 = std::chrono::steady_clock::now();
      for (size_t k = 0; k < dets.size(); ++k) {
        scot::Detection& d = dets[k];
        if (!d.has_box || !std::isfinite(d.depth)) continue;
        d.fs = fs_map_.classify(dview, cam_, rot, trans, d.box_x, d.box_y, d.box_w, d.box_h,
                                std::max(0.0, d.depth - 0.5 * d.thickness - store_params_.app_depth_margin),
                                d.depth + 0.5 * d.thickness + store_params_.app_depth_margin);
        if (d.fs.valid) ++n_classified;
      }
      const std::chrono::steady_clock::time_point c1 = std::chrono::steady_clock::now();
      fs_map_.integrate(dview, cam_, rot, trans, t);
      const std::chrono::steady_clock::time_point c2 = std::chrono::steady_clock::now();
      ms_classify = std::chrono::duration<double, std::milli>(c1 - c0).count();
      ms_integrate = std::chrono::duration<double, std::milli>(c2 - c1).count();
    }

    // DODT point voting: member points of every detection (odom) + the camera pose of this frame. Without a depth image the
    // detections carry no points and cannot vote.
    if (store_params_.mover_test == 1) {
      store_.setCameraPose(trans, rot);
      if (dview.valid()) {
        const double z_min = fs_params_.floor_z + dv_ground_height_;
        for (size_t k = 0; k < dets.size(); ++k) {
          scot::Detection& d = dets[k];
          if (!d.has_box || !std::isfinite(d.depth)) continue;
          d.pts = scot::dodtBoxPoints(dview, cam_, rot, trans, d.box_x, d.box_y, d.box_w, d.box_h,
                                      std::max(0.0, d.depth - 0.5 * d.thickness), d.depth + 0.5 * d.thickness, z_min,
                                      dv_pixel_stride_, dv_voxel_);
        }
      }
    }

    if (!store_.process(t, dets, fov, pd_fn)) {
      ROS_DEBUG_NAMED("scot_tracker", "frame at %.3f ignored (stamp not finite or older than %.3f)", t, store_.lastStamp());
      return;
    }
    have_stamp_ = true;
    last_stamp_ = store_.lastStamp();

    publishAppearanceRequest(msg->header);
    publishTracks(stamp);
    if (store_params_.fs_mode > 0 || debug_tracks_) publishDebug(stamp);
    if (store_params_.fs_mode > 0) {
      std_msgs::Float64MultiArray st;
      const scot::FsStats& fst = fs_map_.stats();
      st.data.push_back(t);
      st.data.push_back(store_params_.fs_mode);
      st.data.push_back(dview.valid() ? 1.0 : 0.0);
      st.data.push_back(static_cast<double>(dview.valid() ? fst.rays : 0));
      st.data.push_back(static_cast<double>(dview.valid() ? fst.vox_touched : 0));
      st.data.push_back(static_cast<double>(fst.ever_free_total));
      st.data.push_back(n_classified);
      st.data.push_back(ms_classify);
      st.data.push_back(ms_integrate);
      st.data.push_back(ms_classify + ms_integrate);
      fs_stats_pub_.publish(st);
    }

    const std::chrono::duration<double, std::milli> dur = std::chrono::steady_clock::now() - t_start;
    std_msgs::Float32 ms;
    ms.data = static_cast<float>(dur.count());
    ms_pub_.publish(ms);
    ROS_DEBUG_NAMED("scot_tracker", "frame %.3f: %zu dets (%d rejected), %zu tracks, %d births, %d episodes (%d branches), %zu crop requests, %.2f ms",
                    t, dets.size(), store_.stats().n_rejected, store_.tracks().size(), store_.stats().n_births,
                    store_.stats().n_episodes_open, store_.stats().n_branches, store_.appearanceQueries().size(), dur.count());
  }

  // Every track of the store per frame (also tentative / non-mover), for the free-space diagnosis.
  static const char* debugColumns() {
    return "t,track_id,status,confirmed,mover,x,y,vx,vy,existence,updated,det_id,censored,glrt_valid,glrt_n,glrt_T,glrt_speed,"
           "fs_lambda,T_comb,on_count,off_count,sig_used,sig_alt,fs_label,fs_n_vox,fs_n_free,fs_n_prior,fs_n_self,"
           "fs_n_unknown,radius,age,fs_mode,episode_id,"
           "mover_test,dv_evaluated,dv_gap,dv_npts,dv_neff,dv_votes,dv_vote_ratio,dv_skip_ratio,dv_vkf,dv_cand,dv_dyn,dv_forced,dv_consist,"
           "mover_int,um_trunc";  // column 'mover' = published flag (V5: 0 while coasting with coast_mover drop); mover_int = the decision itself; um_trunc = the detection of this frame is U-map-continuation truncated (V6)
  }
  void publishDebug(const ros::Time& stamp) {
    static const int kCols = 48;
    std_msgs::Float64MultiArray m;
    const scot::TrackStore::TrackVec& tv = store_.tracks();
    m.layout.dim.resize(2);
    m.layout.dim[0].label = "tracks";
    m.layout.dim[0].size = static_cast<uint32_t>(tv.size());
    m.layout.dim[0].stride = static_cast<uint32_t>(tv.size() * kCols);
    m.layout.dim[1].label = debugColumns();
    m.layout.dim[1].size = kCols;
    m.layout.dim[1].stride = kCols;
    const double t = stamp.toSec();
    for (scot::TrackStore::TrackVec::const_iterator it = tv.begin(); it != tv.end(); ++it) {
      const scot::Track& tr = *it;
      const bool dv = store_params_.mover_test == 1 && tr.updated;
      const double row[kCols] = {t, static_cast<double>(tr.id), static_cast<double>(tr.status), tr.confirmed ? 1.0 : 0.0,
                                 tr.mover_out ? 1.0 : 0.0, tr.kf.x(0), tr.kf.x(1), tr.kf.x(2), tr.kf.x(3), tr.r,
                                 tr.updated ? 1.0 : 0.0, tr.updated ? static_cast<double>(tr.last_det_id) : -1.0,
                                 (tr.updated && tr.censored_last) ? 1.0 : 0.0, tr.glrt_valid ? 1.0 : 0.0,
                                 static_cast<double>(tr.glrt_n), tr.motion_m, tr.glrt_speed, tr.fs_lambda, tr.motion_comb,
                                 static_cast<double>(tr.on_count), static_cast<double>(tr.off_count),
                                 tr.sig_used ? 1.0 : 0.0, tr.sig_alt ? 1.0 : 0.0, static_cast<double>(tr.fs_label_last),
                                 static_cast<double>(tr.fs_n_vox), static_cast<double>(tr.fs_n_free),
                                 static_cast<double>(tr.fs_n_prior), static_cast<double>(tr.fs_n_self),
                                 static_cast<double>(tr.fs_n_unknown), tr.radius(store_params_), t - tr.t_birth,
                                 static_cast<double>(store_params_.fs_mode), static_cast<double>(tr.episode_id),
                                 // DODT voting of this frame (-1: the track had no associated detection / mover_test glrt)
                                 static_cast<double>(store_params_.mover_test), dv ? (tr.dv.evaluated ? 1.0 : 0.0) : -1.0,
                                 dv ? static_cast<double>(tr.dv.gap) : -1.0, dv ? static_cast<double>(tr.dv.n_pts) : -1.0,
                                 dv ? static_cast<double>(tr.dv.n_eff) : -1.0, dv ? static_cast<double>(tr.dv.votes) : -1.0,
                                 dv ? tr.dv.vote_ratio : -1.0, dv ? tr.dv.skip_ratio : -1.0, dv ? tr.dv.v_kf : -1.0,
                                 dv ? (tr.dv.candidate ? 1.0 : 0.0) : -1.0, dv ? (tr.dv.dynamic ? 1.0 : 0.0) : -1.0,
                                 dv ? (tr.dv.forced ? 1.0 : 0.0) : -1.0, dv ? static_cast<double>(tr.dv.consist) : -1.0,
                                 tr.mover ? 1.0 : 0.0, (tr.updated && tr.um_trunc_last) ? 1.0 : 0.0};
      m.data.insert(m.data.end(), row, row + kCols);
    }
    dbg_pub_.publish(m);
  }

  void publishAppearanceRequest(const std_msgs::Header& header) {
    const std::vector<scot::AppearanceQuery>& qs = store_.appearanceQueries();
    if (qs.empty()) return;
    umap::AppearanceRequest req;
    req.header = header;  // stamp = stamp of the RGB image the detections came from
    for (std::vector<scot::AppearanceQuery>::const_iterator it = qs.begin(); it != qs.end(); ++it) {
      req.det_ids.push_back(static_cast<uint32_t>(std::max(0, it->det_id)));
      req.box_x.push_back(static_cast<uint32_t>(std::max(0, it->box_x)));
      req.box_y.push_back(static_cast<uint32_t>(std::max(0, it->box_y)));
      req.box_w.push_back(static_cast<uint32_t>(std::max(0, it->box_w)));
      req.box_h.push_back(static_cast<uint32_t>(std::max(0, it->box_h)));
      req.depth_min.push_back(static_cast<float>(it->depth_min));
      req.depth_max.push_back(static_cast<float>(it->depth_max));
      req.reason.push_back(static_cast<uint8_t>(it->reason));
    }
    app_req_pub_.publish(req);
  }

  static void fillMode(umap::ScotTrackMode& mode, double weight, const scot::CVState& kf) {
    mode.weight = weight;
    for (int i = 0; i < 4; ++i) {
      mode.x[i] = kf.x(i);
      for (int j = 0; j < 4; ++j) mode.P[4 * i + j] = kf.P(i, j);  // row-major
    }
  }

  void publishTracks(const ros::Time& stamp) {
    umap::ScotTrackArray out;
    out.header.stamp = stamp;  // sensor time all states refer to
    out.header.frame_id = output_frame_;
    umap::TrackerDetailArray legacy;
    legacy.header = out.header;

    for (scot::TrackStore::TrackVec::const_iterator it = store_.tracks().begin(); it != store_.tracks().end(); ++it) {
      const scot::Track& tr = *it;
      // Tentative tracks are exported too (STATUS_TENTATIVE, existence r < r_confirm possible): the
      // consumer weighs every track by its existence probability (T-MPC: eps_h = eps / (M_kept p_h)),
      // so there is no confirmation gate in the interface. Only the mover gate below stays.
      if (!tr.mover_out && !publish_static_) continue;  // export follows the published flag (V5: not set while coasting with coast_mover: drop)

      umap::ScotTrack st;
      st.id = tr.id;
      switch (tr.status) {
        case scot::Track::TENTATIVE: st.status = umap::ScotTrack::STATUS_TENTATIVE; break;
        case scot::Track::COASTING: st.status = umap::ScotTrack::STATUS_COASTING; break;
        default: st.status = umap::ScotTrack::STATUS_CONFIRMED; break;
      }
      st.mover = tr.mover_out;
      st.existence = static_cast<float>(tr.r);
      st.radius = static_cast<float>(tr.radius(store_params_));
      st.z = static_cast<float>(tr.z);
      st.height = static_cast<float>(tr.height);
      st.last_update = tr.last_update;
      // one mode per branch of an open episode (weights sum to 1), else the single KF state
      if (tr.modes.empty()) {
        umap::ScotTrackMode mode;
        fillMode(mode, 1.0, tr.kf);
        st.modes.push_back(mode);
      } else {
        for (size_t b = 0; b < tr.modes.size(); ++b) {
          umap::ScotTrackMode mode;
          fillMode(mode, tr.modes[b].weight, tr.modes[b].kf);
          st.modes.push_back(mode);
        }
      }
      st.episode_id = tr.episode_id;
      st.ambiguity_mass = static_cast<float>(tr.ambiguity_mass);
      st.n_candidates = tr.n_candidates;
      st.appearance_margin = static_cast<float>(tr.appearance_margin);  // NaN if unknown
      out.tracks.push_back(st);

      umap::TrackerDetail td;  // legacy view: best mode (tr.kf = top branch)
      td.tracker_id = tr.id;
      td.position.x = tr.kf.x(0);
      td.position.y = tr.kf.x(1);
      td.position.z = tr.z;
      td.velocity.x = tr.kf.x(2);
      td.velocity.y = tr.kf.x(3);
      td.velocity.z = 0.0;
      td.box_dimensions.x = tr.width;  // same convention as v1: (width, height, thickness)
      td.box_dimensions.y = tr.height;
      td.box_dimensions.z = tr.thickness;
      td.last_update_time = tr.last_update;
      td.age = stamp.toSec() - tr.last_update;
      td.confidence = tr.mover_out ? 1.0f : 0.0f;
      td.sigma2_xx = static_cast<float>(tr.kf.P(0, 0));
      td.sigma2_yy = static_cast<float>(tr.kf.P(1, 1));
      td.sigma2_vxvx = static_cast<float>(tr.kf.P(2, 2));
      td.sigma2_vyvy = static_cast<float>(tr.kf.P(3, 3));
      legacy.trackers.push_back(td);
    }
    tracks_pub_.publish(out);  // also when empty: "observed, nothing there"
    details_pub_.publish(legacy);
  }

  // parameters
  scot::TrackStoreParams store_params_;
  scot::DepthNoiseParams noise_;
  scot::VisibilityParams vis_;
  scot::PdTable pd_table_;
  scot::Pinhole cam_;
  scot::FreeSpaceParams fs_params_;
  scot::FreeSpaceMap fs_map_;
  int dv_pixel_stride_ = 2;        // [px] DODT depth_skip_pixel (detector_param_arena.yaml:17)
  double dv_voxel_ = 0.05;         // [m] point downsampling grid = umap static_cloud_voxel_m (params.h:47)
  double dv_ground_height_ = 0.2;  // [m] above freespace/floor_z: DODT ground_height = floor_z + 0.2 (dodt_live.launch:13)
  std::string output_frame_ = "odom";
  double tf_timeout_ = 0.2;        // [s]
  double min_obstacle_z_ = 0.1;    // [m]
  bool publish_static_ = false;
  double reset_jump_ = 1.0;        // [s]
  double fov_half_deg_ = 43.0;     // [deg]
  double fov_min_depth_ = 0.3;     // [m] axial depth z (optical axis)
  double fov_max_depth_ = 7.0;     // [m] limit for the front surface (= detector max_dist)
  double fov_centroid_margin_ = 0.3;  // [m] centroid lies up to ~half a thickness behind the front face
  int trunc_margin_px_ = 3;        // [px] a 2D box this close to the left/right/top/bottom border counts as cut
  bool use_depth_ = true;
  double depth_scale_ = 1.0;       // [m/unit] 1.0 for 32FC1 metres, 0.001 for 16UC1 millimetres
  double depth_stamp_tol_ = 0.05;  // [s]
  int depth_buffer_size_ = 8;
  int queue_size_ = 10;
  std::string topic_boxes3d_ = "/umap/3D_bounding_boxes";
  std::string topic_boxes2d_ = "/umap/2D_bounding_boxes";
  std::string topic_tracks_ = "/scot/tracks";
  std::string topic_details_ = "/scot/tracker_details";
  std::string topic_ms_ = "/scot/tracker_ms";
  std::string topic_depth_ = "/d435/depth/image_raw";
  std::string topic_camera_info_ = "/d435/depth/camera_info";
  std::string topic_app_request_ = "/scot/appearance_request";
  std::string topic_app_result_ = "/scot/appearance_result";

  // state
  scot::TrackStore store_;
  bool have_stamp_ = false;
  double last_stamp_ = 0.0;
  bool have_info_ = false;
  bool depth_frame_checked_ = false;
  std::string depth_frame_id_;
  unsigned int depth_missing_ = 0;
  unsigned int frames_total_ = 0, frames_no_2d_ = 0, frames_misaligned_ = 0;
  unsigned long dets_total_ = 0, dets_trunc_lr_ = 0, dets_trunc_tb_ = 0, dets_trunc_range_ = 0, dets_trunc_um_ = 0, dets_cont_flagged_ = 0;
  bool um_cont_censor_ = false;     // V6: use the detector's U-map continuation flags (default off)
  bool range_edge_censor_ = false;  // censor detections whose far face reaches the depth cutoff (default off)
  bool debug_tracks_ = false;       // publish /scot/tracks_debug also with freespace/mode off (logging only)
  double range_edge_max_ = 0.0, range_edge_bin_ = 0.0;  // [m] U-map max_dist and one depth bin
  std::map<ros::Time, umap::BoundingBoxes2D> cache2d_;
  std::map<ros::Time, cv::Mat> depth_buffer_;

  tf2_ros::Buffer tf_buffer_;
  tf2_ros::TransformListener tf_listener_;
  ros::Publisher tracks_pub_, details_pub_, ms_pub_, app_req_pub_, dbg_pub_, fs_stats_pub_;
  ros::Subscriber boxes2d_sub_, boxes3d_sub_, depth_sub_, info_sub_, app_res_sub_;
};

}  // namespace

int main(int argc, char** argv) {
  ros::init(argc, argv, "scot_tracker");
  ros::NodeHandle nh;
  ros::NodeHandle pnh("~");
  ScotTrackerNode node(nh, pnh);
  ros::spin();
  return 0;
}
