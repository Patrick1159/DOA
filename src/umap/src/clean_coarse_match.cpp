/// @file clean_coarse_match.cpp
/// @brief Coarse match ROS node entry point — subscribers, publishers, parameter loading, callbacks, main()

#include <umap/coarse_match.h>
#include <umap/legacy_flags.h>
#include <umap/box2d_align.h>
#include <geometry_msgs/PointStamped.h>
#include <tf2_geometry_msgs/tf2_geometry_msgs.h>

/// @brief Constructor for the trackerNode class.
/// @param nh
trackerNode::trackerNode(ros::NodeHandle& nh) : nh_(nh), tf_listener_(tf_buffer_) {
    // Subscribe to hardware bounding boxes
    boxes3D_sub_ = nh_.subscribe("/umap/3D_bounding_boxes", 10, &trackerNode::boxes3DCallback, this);
    boxes2D_sub_ = nh_.subscribe("/umap/2D_bounding_boxes", 10, &trackerNode::boxes2DCallback, this);

    // Publishers for visualization
    marker_pub_ = nh_.advertise<visualization_msgs::MarkerArray>("tracker/cubes", 10);
    text_marker_pub_ = nh_.advertise<visualization_msgs::MarkerArray>("tracker/text_markers", 10);
    path_pub_ = nh_.advertise<nav_msgs::Path>("tracker/obstacle_paths", 10);
    obstacles_pub_ = nh_.advertise<umap::Obstacles>("tracker/dynamic_obstacles", 10);

    // Params in match module
    nh_.param("tracker_node/DYNAMIC_IOU_THRESHOLD", params_.DYNAMIC_IOU_THRESHOLD, 0.3);
    nh_.param("tracker_node/DYNAMIC_DIST_THRESHOLD", params_.DYNAMIC_DIST_THRESHOLD, 0.5);
    nh_.param("tracker_node/IOU_WEIGHT", params_.iou_weight, 0.5);
    nh_.param("tracker_node/DIST_WEIGHT", params_.dist_weight, 0.5);

    // Params in isDynamic module 
    nh_.param("tracker_node/DYNAMIC_VELOCITY_THRESHOLD", params_.DYNAMIC_VELOCITY_THRESHOLD, 1.0);
    nh_.param("tracker_node/DYNAMIC_VELOCITY_MAX", params_.DYNAMIC_VELOCITY_MAX, 5.0);
    nh_.param("tracker_node/SUSTAINED_VELOCITY_THRESHOLD", params_.SUSTAINED_VELOCITY_THRESHOLD, 0.3);
    nh_.param("tracker_node/SUSTAINED_VELOCITY_COUNT", params_.SUSTAINED_VELOCITY_COUNT, 3);
    nh_.param("tracker_node/AVERAGE_DEPLACEMENT_THRESHOLD", params_.AVERAGE_DEPLACEMENT_THRESHOLD, 0.2);
    nh_.param("tracker_node/HISTORY_SIZE", params_.HISTORY_SIZE, 10); // control the length of history_pos and history_vel
    nh_.param("tracker_node/STATUS_HISTORY_SIZE", params_.STATUS_HISTORY_SIZE, 10); // control the length of status
    nh_.param("tracker_node/MIN_CONSECUTIVE_FRAMES_FOR_STATUS_CHANGE", params_.MIN_CONSECUTIVE_FRAMES_FOR_STATUS_CHANGE, 3); // control the length of status
    nh_.param("tracker_node/MAX_TRACKER_AGE", params_.MAX_TRACKER_AGE, 1.0); // seconds
    nh_.param("tracker_node/UNMATCHED_PUBLISH_TIMEOUT", params_.UNMATCHED_PUBLISH_TIMEOUT, 0.5); // seconds, independent of MAX_TRACKER_AGE
    nh_.param("tracker_node/EXPANSION_RATE", params_.EXPANSION_RATE, 0.3); // per second dimension expansion rate for dynamic trackers
    nh_.param("tracker_node/CANDIDATE_VELOCITY_THRESHOLD", params_.CANDIDATE_VELOCITY_THRESHOLD, 0.2); // candidate early-publish |v| threshold
    nh_.param("tracker_node/MIN_OBSTACLE_Z", params_.MIN_OBSTACLE_Z, 0.1); // ground filter: drop detections with output-frame z below this
    nh_.param("tracker_node/EXTERNAL_IDS", params_.EXTERNAL_IDS, false); // segmentation-first front end: pair detections to trackers by box id (external_ids.h)

    // Visualization param
    nh_.param("tracker_node/COARSE_VIS_FRAME", params_.COARSE_VIS_FRAME, std::string("camera_color_optical_frame"));
    // Output frame: frame_id stamped on obstacles_msg / paths consumed downstream.
    // Defaults to VIS_FRAME so old configs remain backward-compatible.
    nh_.param("tracker_node/COARSE_OUTPUT_FRAME", params_.COARSE_OUTPUT_FRAME, std::string(""));
    if (params_.COARSE_OUTPUT_FRAME.empty()) {
        params_.COARSE_OUTPUT_FRAME = params_.COARSE_VIS_FRAME;
    }

    umap::legacy::readFlags(nh_);

    // v1.1 Kalman filter: process noise and depth-dependent measurement noise (see params.h)
    nh_.param("kf/q_xy", params_.KF_Q_XY, 1.0);
    nh_.param("kf/q_z", params_.KF_Q_Z, 0.05);
    nh_.param("kf/a_d", params_.KF_A_D, 0.05);
    nh_.param("kf/b_d", params_.KF_B_D, 0.01);
    nh_.param("kf/a_l", params_.KF_A_L, 0.03);
    nh_.param("kf/b_l", params_.KF_B_L, 0.01);
    nh_.param("kf/GATE_CHI2", params_.KF_GATE_CHI2, 0.0);  // off by default: method change on hold (2026-11-24)
    nh_.param("kf/GRAVITY_FRAME", params_.KF_GRAVITY_FRAME, std::string("odom"));
    grav_ = umap::GravityRotation("Coarse tracker", params_.COARSE_OUTPUT_FRAME, params_.KF_GRAVITY_FRAME);

    // switch B v2, stage-2 confirmation: the latch needs confirm_m passes among the last confirm_n valid readings of a track (default 1 of 1 = first pass latches)
    nh_.param("dyntest/confirm_m", confirm_m_, 1);
    nh_.param("dyntest/confirm_n", confirm_n_, 1);
    if (confirm_m_ < 1 || confirm_n_ < confirm_m_)
        throw std::runtime_error("[Coarse tracker] dyntest/confirm_m / confirm_n must satisfy 1 <= m <= n, got m=" + std::to_string(confirm_m_) +
                                 " n=" + std::to_string(confirm_n_));
    // v1 fusion: the latch also needs v1's motion cues (tracker.isDynamic of isDynamicTracker: speed band, mean displacement, sustained speed, consecutive-status rule)
    nh_.param("dyntest/fuse_v1", fuse_v1_, false);

    // Re-match interface (default off; plan 2026-11-26). Needs the coarse-stage latch: the pool holds latched tracks and the relink message latches.
    nh_.param("tracker_node/rematch/enable", rm_.enable, false);
    nh_.param("tracker_node/rematch/T_lost", rm_.T_lost, 5.0);
    nh_.param("tracker_node/rematch/v_max", rm_.v_max, 2.0);
    nh_.param("tracker_node/rematch/margin", rm_.margin, 0.5);
    nh_.param("tracker_node/rematch/probation_s", rm_.probation_s, 1.0);
    rm_on_ = rm_.enable && umap::legacy::flags().dyntestCoarse();
    if (rm_.enable && !rm_on_)
        ROS_WARN("[Coarse tracker] rematch/enable is true but legacy/dyntest stage coarse is off: the re-match interface needs the coarse-stage latch, it stays OFF");

    // K6 logs
    nh_.param("kf_log/DIR", params_.KF_LOG_DIR, std::string(""));
    if (!params_.KF_LOG_DIR.empty()) {
        log_dets_.open(params_.KF_LOG_DIR, "coarse_dets.csv.gz",
                       "stamp,box_idx,meas_x,meas_y,meas_z,depth,R00,R01,R02,R11,R12,R22");
        log_nis_.open(params_.KF_LOG_DIR, "coarse_nis.csv.gz",
                      "stamp,track_id,t_since_update,d2,logdetS,nu_x,nu_y,nu_z,outlier");
        // switch B v2: the latch columns are appended only when the coarse-stage latch is on, so a flag-off file is unchanged
        log_tracks_.open(params_.KF_LOG_DIR, "coarse_tracks.csv.gz",
                         std::string("stamp,track_id,box_idx,x,y,z,vx,vy,vz,speed,is_dynamic,matched,dyn_inst,born,P00,P11,P22,P33,P34,P35,P44,P45,P55") +
                             (umap::legacy::flags().dyntestCoarse() ? ",isDynamic_v1,latched,latch_stamp,T_trigger" : ""));
        // pass_count (passes among the track's last N valid readings) is appended only under M > 1 or N > 1, so a 1/1 file is unchanged
        if (umap::legacy::flags().dyntestCoarse())
            log_latch_.open(params_.KF_LOG_DIR, "coarse_latch.csv.gz",
                            std::string("stamp,box_id,track_id,n,T,pass,late,newly_latched,mapped,latest_coarse_stamp,latch_state_before") +
                                ((confirm_m_ > 1 || confirm_n_ > 1) ? ",pass_count" : "") + (fuse_v1_ ? ",v1_dyn" : ""));
    }
    if (rm_on_) {
        // relative name: /<ns>/rematch/relink in the Arena (the fine node advertises the same relative name in the same namespace)
        relink_sub_ = nh_.subscribe("rematch/relink", 20, &trackerNode::relinkCallback, this);
        if (!params_.KF_LOG_DIR.empty())
            log_rm_.open(params_.KF_LOG_DIR, "rematch_coarse.csv.gz", "stamp,n_pool,n_probation,n_relinked_total");
        ROS_INFO("[Coarse tracker] rematch ON: pool T_lost=%.2f s, reach v_max=%.2f m/s + margin %.2f m, probation_s=%.2f s; subscribed to rematch/relink",
                 rm_.T_lost, rm_.v_max, rm_.margin, rm_.probation_s);
    }
    // switch B v2 (legacy/dyntest, stage coarse): observed-track topic out, readings in. Topic names are relative / absolute exactly as the other topics
    // of this node (the Arena launch remaps the absolute one into the /v11 namespace).
    if (umap::legacy::flags().dyntestCoarse()) {
        observed_pub_ = nh_.advertise<umap::Obstacles>("tracker/observed_obstacles", 10);
        velmeas_sub_ = nh_.subscribe("/model_output/velmeas_all", 50, &trackerNode::velmeasCallback, this);
        ROS_INFO("[Coarse tracker] legacy/dyntest stage coarse: significance test T > %.4f with latch L1 (confirm %d of last %d valid readings, fuse_v1 %d); publishing tracker/observed_obstacles, "
                 "subscribed to /model_output/velmeas_all", umap::dyntest::kChi2_3_99, confirm_m_, confirm_n_, fuse_v1_ ? 1 : 0);
    }
    ROS_INFO("[Tracker] Node initialized (kf q_xy=%.3f q_z=%.3f gravity_frame='%s' output_frame='%s', R: a_d=%.3f b_d=%.3f a_l=%.3f b_l=%.3f, outlier gate chi2=%.2f, kf_log='%s')",
             params_.KF_Q_XY, params_.KF_Q_Z, params_.KF_GRAVITY_FRAME.c_str(), params_.COARSE_OUTPUT_FRAME.c_str(),
             params_.KF_A_D, params_.KF_B_D, params_.KF_A_L, params_.KF_B_L, params_.KF_GATE_CHI2, params_.KF_LOG_DIR.c_str());
}

trackerNode::~trackerNode() {
    log_dets_.close();
    log_nis_.close();
    log_tracks_.close();
    log_latch_.close();
    log_rm_.close();
    if (umap::legacy::flags().dyntestCoarse())
        ROS_INFO("[Tracker] latch: readings=%ld pass=%ld late=%ld late_and_latched=%ld latched_tracks=%ld unmapped=%ld", n_readings_, n_pass_, n_late_,
                 n_late_latched_, n_latched_, n_unmapped_);
    ROS_INFO("[Tracker] Node shutting down");
}

/// @brief  Main function for processing 3D boxes. Convert 3D bounding boxes to tracker measurements.
/// @param boxes3D_msg
void trackerNode::boxes3DCallback(const umap::BoundingBoxes3D& boxes3D_msg) {
    ROS_INFO("[Coarse tracker]\n\n========== [Tracker] New Frame ==========");
    curr_boxes3D_raw_ = boxes3D_msg; // Store raw 3D boxes from message

    const std::string source_frame = boxes3D_msg.header.frame_id;
    const ros::Time stamp = boxes3D_msg.header.stamp;

    // 0. Extract 3D bounding boxes from the message and transform each
    //    centroid from the sensor optical frame to COARSE_OUTPUT_FRAME
    //    (typically `odom`). KF state is stored in OUTPUT_FRAME.
    //    Sizes (width/height/thickness) are scalar dimensions, not points,
    //    so they are not transformed — we keep the same axis-aligned
    //    convention as the source AABB. A future change may upgrade to a
    //    full OBB by tracking orientation alongside dimensions; see
    //    findings.md "Future plan: full OBB" for the design sketch.
    //    Detections whose output-frame z falls below MIN_OBSTACLE_Z are
    //    dropped as ground noise.
    std::vector<Eigen::Vector3d> measurements;
    std::vector<Eigen::Vector3d> sizes;
    std::vector<sensor_msgs::Image> masks;
    std::vector<size_t> kept_indices;  // original boxes3D_msg index per kept measurement

    // Process-noise frame: G = R(output <- gravity) once per frame at the message stamp, set on every
    // tracker before any predict / innovation of this frame (Q_out = G Q_grav G').
    {
        const Eigen::Matrix3d& G = grav_.update(tf_buffer_, stamp);
        for (auto& tr : trackers_) tr.setGravityRotation(G);
    }

    // One TF lookup per frame at the measurement stamp. The same rotation C
    // takes the point and its covariance into the output frame.
    Eigen::Matrix3d C = Eigen::Matrix3d::Identity();
    Eigen::Vector3d t_src_out = Eigen::Vector3d::Zero();
    int tf_failure_count = 0;
    const bool tf_ok = lookupSourceToOutput(source_frame, stamp, C, t_src_out);
    if (!tf_ok) tf_failure_count = static_cast<int>(boxes3D_msg.box_ids.size());

    std::vector<Eigen::Matrix3d> covariances;
    std::vector<double> depths;
    for (size_t i = 0; tf_ok && i < boxes3D_msg.box_ids.size(); i++) {
        Eigen::Vector3d measurement_src, measurement_out, size;
        measurement_src << boxes3D_msg.x[i], boxes3D_msg.y[i], boxes3D_msg.z[i];
        measurement_out = C * measurement_src + t_src_out;

        // Ground filter: drop detections sitting on/below the floor.
        // Output frame z=0 is assumed to be the ground plane (true for
        // `odom` in the standard ROS convention).
        if (measurement_out.z() < params_.MIN_OBSTACLE_Z) {
            ROS_DEBUG_NAMED("Coarse tracker",
                "[Coarse tracker] Box %zu skipped: out-frame z=%.3f < MIN_OBSTACLE_Z=%.3f",
                i, measurement_out.z(), params_.MIN_OBSTACLE_Z);
            continue;
        }

        // Measurement covariance from the optical-axis depth, rotated to the output frame.
        const double z_cam = measurement_src.z();
        const Eigen::Matrix3d R_out = C * opticalCovariance(z_cam) * C.transpose();

        size << boxes3D_msg.width[i], boxes3D_msg.height[i], boxes3D_msg.thickness[i];
        measurements.push_back(measurement_out);
        covariances.push_back(R_out);
        depths.push_back(z_cam);
        sizes.push_back(size);
        if (i < boxes3D_msg.mask.size()) {
            masks.push_back(boxes3D_msg.mask[i]);
        } else {
            masks.push_back(sensor_msgs::Image());
        }
        kept_indices.push_back(i);

        log_dets_.row("%.6f,%zu,%.6f,%.6f,%.6f,%.6f,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g\n",
                      stamp.toSec(), i, measurement_out.x(), measurement_out.y(), measurement_out.z(), z_cam,
                      R_out(0, 0), R_out(0, 1), R_out(0, 2), R_out(1, 1), R_out(1, 2), R_out(2, 2));

        ROS_INFO_STREAM("[Coarse tracker] Box " << i
                        << " src(" << source_frame << "): [" << measurement_src.transpose()
                        << "] → out(" << params_.COARSE_OUTPUT_FRAME << "): ["
                        << measurement_out.transpose() << "], size: [" << size.transpose() << "]");
    }

    // Rebuild curr_boxes2D_raw_ alignment: downstream visualization indexes
    // into curr_sizes_/curr_masks_ by the matched detection index, which now
    // refers to the kept-index space. Reindex curr_boxes2D_raw_ accordingly.
    {
        umap::BoundingBoxes2D b2d_kept;
        b2d_kept.header = curr_boxes2D_raw_.header;
        // One entry per kept detection in each array (box2d_align.h): the 2-D message can be the previous frame's, or empty, when the 3-D message is
        // handled first. A missing entry is 0; indexing an empty array was a null reference (SIGSEGV).
        b2d_kept.x = umap::box2d::pickKept(curr_boxes2D_raw_.x, kept_indices);
        b2d_kept.y = umap::box2d::pickKept(curr_boxes2D_raw_.y, kept_indices);
        b2d_kept.width = umap::box2d::pickKept(curr_boxes2D_raw_.width, kept_indices);
        b2d_kept.height = umap::box2d::pickKept(curr_boxes2D_raw_.height, kept_indices);
        curr_boxes2D_raw_ = b2d_kept;
    }

    curr_measurements_ = measurements;
    curr_R_ = covariances;
    curr_depth_ = depths;
    curr_kept_indices_ = kept_indices;
    curr_sizes_ = sizes;
    curr_masks_ = masks;

    // 1. Perform matching and updating
    matchAndUpdate(measurements, sizes);

    for (size_t i = 0; i < trackers_.size(); ++i) {
        auto state = trackers_[i].getState();
        ROS_DEBUG_STREAM_NAMED("Coarse tracker", "Tracker " << i
            << " | ID: " << state.id
            << " | Position: [" << state.position.transpose() << "]"
            << " | Velocity: [" << state.velocity.transpose() << "]");
    }

    // 2. Publish visualization
    publishVisualization();

    log_dets_.flush();
    log_nis_.flush();
    log_tracks_.flush();
    if (rm_on_) {
        log_rm_.row("%.6f,%zu,%zu,%ld\n", stamp.toSec(), rm_pool_.size(), rm_probation_.size(), rm_n_relink_);
        log_rm_.flush();
    }

    const size_t total_boxes = boxes3D_msg.box_ids.size();
    ROS_INFO_STREAM("[Coarse tracker] Frame summary: " << measurements.size()
                    << " of " << total_boxes << " boxes kept"
                    << " (dropped=" << (total_boxes - measurements.size())
                    << ", tf_failures=" << tf_failure_count << ")");

    ROS_DEBUG_NAMED("Coarse tracker", "=================Frame end================");
}

/// @brief Switch B v2: /model_output/velmeas_all. One entry per observed detection of a coarse frame (box id = coarse track id, switch-1 velocity,
/// covariance, n tracked points; n = 0: no reading). Each reading is applied to the coarse track that was published under that box id at that stamp:
/// T = v' Sigma^-1 v > chi2_3(0.99) latches the track (L1, never reverts). The reading stays valid whenever it arrives (the latch is monotone); a reading
/// that arrives after a newer coarse frame has been published is counted and logged as late. The coarse node is single-threaded (ros::spin), so the
/// trackers are not shared with another thread.
void trackerNode::velmeasCallback(const umap::Obstacles& msg) {
    const double stamp = msg.header.stamp.toSec();
    const bool frame_ok = msg.header.frame_id == params_.COARSE_OUTPUT_FRAME;
    if (!frame_ok)
        ROS_WARN_THROTTLE(5.0, "[Coarse tracker] velmeas_all frame '%s' differs from the coarse output frame '%s': T is rotation invariant and is used, but no init_vel is stored",
                          msg.header.frame_id.c_str(), params_.COARSE_OUTPUT_FRAME.c_str());
    const bool late = stamp_tracks_.isLate(stamp);
    const bool confirm_on = confirm_m_ > 1 || confirm_n_ > 1;
    // row formats: the default (1/1, fuse_v1 off) is the original 11-column format
    const std::string fmt_unmapped = std::string("%.6f,%u,%d,%zu,nan,0,%d,0,0,%.6f,-1") + (confirm_on ? ",-1" : "") + (fuse_v1_ ? ",-1" : "") + "\n";
    const std::string fmt_mapped = std::string("%.6f,%u,%d,%zu,%.6g,%d,%d,%d,1,%.6f,%d") + (confirm_on ? ",%d" : "") + (fuse_v1_ ? ",%d" : "") + "\n";
    for (size_t i = 0; i < msg.box_ids.size(); ++i) {
        const size_t n = i < msg.meas_vel_n.size() ? msg.meas_vel_n[i] : 0;
        if (n == 0 || msg.meas_vel.size() < 3 * (i + 1) || msg.meas_vel_cov.size() < 9 * (i + 1)) continue;   // no reading for this entry
        ++n_readings_;
        const int track_id = stamp_tracks_.lookup(stamp, msg.box_ids[i]);
        onboardDetector::ObstacleTracker* tr = nullptr;
        if (track_id >= 0)
            for (auto& t : trackers_)
                if (t.track_id == track_id) { tr = &t; break; }
        if (!tr) {   // the frame's record was pruned, the box was not published at that stamp, or the track has been removed since
            ++n_unmapped_;
            log_latch_.row(fmt_unmapped.c_str(), stamp, msg.box_ids[i], track_id, n,
                           late ? 1 : 0, latest_coarse_stamp_);
            continue;
        }
        Eigen::Vector3d v(msg.meas_vel[3 * i], msg.meas_vel[3 * i + 1], msg.meas_vel[3 * i + 2]);
        Eigen::Matrix3d S;
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c) S(r, c) = msg.meas_vel_cov[9 * i + 3 * r + c];
        const int before = tr->latched ? 1 : 0;
        // v1 status = tracker.isDynamic: set by isDynamicTracker() in matchAndUpdate at every coarse frame, so it is already computed when the reading arrives
        const int v1_dyn = tr->isDynamic ? 1 : 0;
        const auto o = umap::latch::applyReading(*tr, v, S, stamp, frame_ok, umap::dyntest::kChi2_3_99, confirm_m_, confirm_n_, !fuse_v1_ || v1_dyn);
        if (!o.tested) continue;
        if (o.pass) ++n_pass_;
        if (late) ++n_late_;
        if (o.newly_latched) { ++n_latched_; if (late) ++n_late_latched_; }
        // appended columns, in order: pass_count (under M > 1 or N > 1), v1_dyn (under fuse_v1); extra arguments are ignored by a shorter format
        log_latch_.row(fmt_mapped.c_str(), stamp, msg.box_ids[i], track_id, n,
                       o.T, o.pass ? 1 : 0, late ? 1 : 0, o.newly_latched ? 1 : 0, latest_coarse_stamp_, before, confirm_on ? o.pass_count : v1_dyn, v1_dyn);
    }
    log_latch_.flush();
}

/// @brief Re-match interface: the fine node accepted a re-link of the candidate entry `id` (a probation entry) to a lost fine track. The coarse track
/// is latched now (latch_stamp = the frame stamp of the relink, trig_v = the fine KF velocity, cause = relink). One CSV-style log line per event; ids that
/// are not live unlatched coarse tracks are logged and ignored. Single-threaded node (ros::spin), no locking.
void trackerNode::relinkCallback(const umap::TrackFeedbackArray& msg) {
    if (!rm_on_) return;
    for (const auto& f : msg.tracks) {
        onboardDetector::ObstacleTracker* tr = nullptr;
        for (auto& t : trackers_)
            if (t.track_id == f.id) { tr = &t; break; }
        if (!tr) {
            ROS_INFO("[Coarse tracker] RELINK stamp=%.6f coarse_id=%d result=ignored_not_live", f.state_time, f.id);
            continue;
        }
        if (tr->latched) {
            ROS_INFO("[Coarse tracker] RELINK stamp=%.6f coarse_id=%d result=ignored_already_latched", f.state_time, f.id);
            continue;
        }
        tr->latched = true;
        tr->latch_stamp = f.state_time;
        tr->trig_v = Eigen::Vector3d(f.x[3], f.x[4], f.x[5]);
        tr->latch_cause = 1;
        ++rm_n_relink_;
        ROS_INFO("[Coarse tracker] RELINK stamp=%.6f coarse_id=%d result=latched cause=relink", f.state_time, f.id);
    }
}

/// @brief Look up source_frame -> COARSE_OUTPUT_FRAME at `stamp`; p_out = C p_in + t.
/// Returns false on lookup failure; the caller MUST skip every measurement of
/// the frame in that case (do not write a fallback value into KF state — that
/// would mix frames). Logs a WARN on failure.
bool trackerNode::lookupSourceToOutput(const std::string& source_frame,
                                       const ros::Time& stamp,
                                       Eigen::Matrix3d& C,
                                       Eigen::Vector3d& t) const {
    const std::string& target = params_.COARSE_OUTPUT_FRAME;
    C = Eigen::Matrix3d::Identity();
    t = Eigen::Vector3d::Zero();
    if (source_frame.empty() || source_frame == target) return true;
    try {
        // Wait for the transform — covers stamp-vs-now skew. 0.2s is
        // generous enough for real UMAP image timestamps that may lag
        // behind the TF buffer's latest available transform.
        geometry_msgs::TransformStamped tf = tf_buffer_.lookupTransform(target, source_frame, stamp, ros::Duration(0.2));
        const auto& q = tf.transform.rotation;
        C = Eigen::Quaterniond(q.w, q.x, q.y, q.z).normalized().toRotationMatrix();
        t << tf.transform.translation.x, tf.transform.translation.y, tf.transform.translation.z;
    } catch (const tf2::TransformException& ex) {
        ROS_WARN("[Coarse tracker] TF lookup %s <- %s @ %.3f failed: %s — skipping all measurements of this frame",
                 target.c_str(), source_frame.c_str(), stamp.toSec(), ex.what());
        return false;
    }
    return true;
}

Eigen::Matrix3d trackerNode::opticalCovariance(double z_cam) const {
    const double sd = params_.KF_A_D + params_.KF_B_D * z_cam * z_cam; // along the optical axis
    const double sl = params_.KF_A_L + params_.KF_B_L * z_cam;         // lateral
    return Eigen::Vector3d(sl * sl, sl * sl, sd * sd).asDiagonal();
}

/// @brief Save 2D bounding boxes from the message.
/// @param tracker 
void trackerNode::boxes2DCallback(const umap::BoundingBoxes2D& boxes2D_msg) {
    curr_boxes2D_raw_ = boxes2D_msg;
}


int main(int argc, char** argv) {
    ros::init(argc, argv, "coarse_match_node");
    ros::NodeHandle nh;
    trackerNode tracker(nh);
    ROS_INFO("[Coarse Match] Node is running");

    ros::spin();

    return 0;
}