/// @file  clean_detailed_match.cpp
/// @brief Detailed (re-match) ROS node entry point — subscribers, publishers, parameter loading, obstacles callback
#include <umap/rematch.h>
#include <umap/legacy_flags.h>
#include <umap/dyntest.h>
#include <limits>

using namespace std::chrono;

// Helper: duration between two steady_clock time_points in milliseconds
static inline float ms_between(const std::chrono::steady_clock::time_point& t0,
                                const std::chrono::steady_clock::time_point& t1) {
    return static_cast<float>(
        duration_cast<microseconds>(t1 - t0).count()) / 1000.0f;
}

rematchNode::rematchNode(ros::NodeHandle &nh) : nh_(nh), tf_listener_(tf_buffer_)
{
    obstacles_sub_ = nh_.subscribe("/model_output/obstacles", 10, &rematchNode::obstacles2Tracker, this);
    marker_pub_ = nh_.advertise<visualization_msgs::MarkerArray>("rematch/visualization/tracked_obstacles", 10);
    text_marker_pub_ = nh_.advertise<visualization_msgs::MarkerArray>("rematch/visualization/text_markers", 10);
    path_pub_ = nh_.advertise<nav_msgs::Path>("rematch/obstacle_paths", 10);
    tracker_details_pub_ = nh_.advertise<umap::TrackerDetailArray>("/rematch/tracker_details", 10);
    statistics_pub_ = nh_.advertise<umap::RematchStatistics>("/rematch_statistics", 10);

    umap::legacy::readFlags(nh_);
    if (umap::legacy::flags().instsel)   // switch 2: advertised only when on, so nothing is published with the flag off
        track_feedback_pub_ = nh_.advertise<umap::TrackFeedbackArray>("/rematch/track_feedback", 10);
    nh_.param("kf/a_d", kf_a_d_, 0.05);
    nh_.param("kf/b_d", kf_b_d_, 0.01);
    nh_.param("kf/a_l", kf_a_l_, 0.03);
    nh_.param("kf/b_l", kf_b_l_, 0.01);
    // v1 cost parameters (read always, used only under legacy/cost; v1 names and defaults)
    nh_.param("rematch_node/SIMILARITY_THRESHOLD", rematch_params_.SIMILARITY_THRESHOLD, 0.6);
    nh_.param("rematch_node/SIMILARITY_WEIGHT", rematch_params_.SIMILARITY_WEIGHT, 0.5);
    nh_.param("rematch_node/IOU_THRESHOLD", rematch_params_.IOU_THRESHOLD, 0.5);
    nh_.param("rematch_node/IOU_WEIGHT", rematch_params_.IOU_WEIGHT, 0.5);
    nh_.param("rematch_node/DISTANCE_THRESHOLD", rematch_params_.DISTANCE_THRESHOLD, 0.1);
    nh_.param("rematch_node/DISTANCE_WEIGHT", rematch_params_.DISTANCE_WEIGHT, 0.5);
    // v1.1 cost = -(kinematic LLR + appearance LLR); no hand-set weights or thresholds
    nh_.param("rematch/GATE_CHI2", rematch_params_.GATE_CHI2, 11.34);
    nh_.param("rematch/BETA", rematch_params_.BETA, 0.05);
    nh_.param("rematch/LLR_APP_CLIP", rematch_params_.LLR_APP_CLIP, 4.0);
    nh_.param("rematch/USE_APPEARANCE", rematch_params_.USE_APPEARANCE, true);
    nh_.param("rematch/CONFIRM_M", rematch_params_.CONFIRM_M, 1);
    nh_.param("rematch/CONFIRM_N", rematch_params_.CONFIRM_N, 1);
    if (rematch_params_.CONFIRM_N < rematch_params_.CONFIRM_M) rematch_params_.CONFIRM_N = rematch_params_.CONFIRM_M;
    nh_.param("rematch/APPEARANCE_CALIB_FILE", rematch_params_.APPEARANCE_CALIB_FILE, std::string(""));
    nh_.param("kf/q_xy", rematch_params_.KF_Q_XY, 1.0);
    nh_.param("kf/q_z", rematch_params_.KF_Q_Z, 0.05);
    nh_.param("kf/GRAVITY_FRAME", rematch_params_.KF_GRAVITY_FRAME, std::string("odom"));
    nh_.param("kf_log/DIR", rematch_params_.KF_LOG_DIR, std::string(""));
    nh_.param("rematch_node/REMATCH_VIS_FRAME", rematch_params_.REMATCH_VIS_FRAME, std::string("camera_color_optical_frame"));
    // Output frame: frame_id stamped on tracker_details / obstacles consumed downstream.
    // Defaults to VIS_FRAME so old configs remain backward-compatible.
    nh_.param("rematch_node/REMATCH_OUTPUT_FRAME", rematch_params_.REMATCH_OUTPUT_FRAME, std::string(""));
    if (rematch_params_.REMATCH_OUTPUT_FRAME.empty()) {
        rematch_params_.REMATCH_OUTPUT_FRAME = rematch_params_.REMATCH_VIS_FRAME;
    }
    grav_ = umap::GravityRotation("Rematch", rematch_params_.REMATCH_OUTPUT_FRAME, rematch_params_.KF_GRAVITY_FRAME);
    nh_.param("rematch_node/MAX_TRACKER_AGE", rematch_params_.MAX_TRACKER_AGE, 1.0);
    nh_.param("rematch_node/UNMATCHED_PUBLISH_TIMEOUT", rematch_params_.UNMATCHED_PUBLISH_TIMEOUT, 0.5);
    nh_.param("rematch_node/EXPANSION_RATE", rematch_params_.EXPANSION_RATE, 0.3);

    // Re-match interface (default off; plan 2026-11-26). Names and defaults: plan section 2.
    nh_.param("rematch_node/rematch/enable", rm_.enable, false);
    nh_.param("rematch_node/rematch/T_lost", rm_.T_lost, 5.0);
    nh_.param("rematch_node/rematch/v_max", rm_.v_max, 2.0);
    nh_.param("rematch_node/rematch/margin", rm_.margin, 0.5);
    nh_.param("rematch_node/rematch/q_xy", rm_.q_xy, 0.22);
    nh_.param("rematch_node/rematch/log_prior_odds", rm_.log_prior_odds, 0.0);
    nh_.param("rematch_node/rematch/app_calib_file", rm_app_calib_file_, std::string(""));
    nh_.param("rematch_node/rematch/ema_alpha", rm_.ema_alpha, 0.9);
    nh_.param("rematch_node/rematch/border_px", rm_.border_px, 2.0);
    nh_.param("rematch_node/rematch/image_w", rm_.image_w, 0);
    nh_.param("rematch_node/rematch/image_h", rm_.image_h, 0);
    rm_on_ = rm_.enable;

    global_tracker_id_ = 0; // Initialize global tracker ID

    if (rematch_params_.USE_APPEARANCE) {
        if (rematch_params_.APPEARANCE_CALIB_FILE.empty() || !calib_.load(rematch_params_.APPEARANCE_CALIB_FILE)) {
            ROS_WARN("[Rematch] appearance calibration '%s' missing or empty: uncalibrated, LLR_app = 0 (similarity is still logged)",
                     rematch_params_.APPEARANCE_CALIB_FILE.c_str());
        } else {
            ROS_INFO("[Rematch] appearance calibration loaded: %zu points from %s", calib_.s.size(),
                     rematch_params_.APPEARANCE_CALIB_FILE.c_str());
        }
    }

    if (!rematch_params_.KF_LOG_DIR.empty()) {
        const std::string &d = rematch_params_.KF_LOG_DIR;
        log_assoc_.open(d, "fine_assoc.csv.gz", "stamp,track_id,cand_idx,cand_box_id,t_since_update,d2,logdetS,llr_kin,s,llr_app,assigned,iou,dist,cost");
        log_cands_.open(d, "fine_cands.csv.gz", "stamp,cand_idx,cand_box_id,observed,meas_x,meas_y,meas_z,depth,R00,R01,R02,R11,R12,R22");
        // switch B v2: column birth_vel (1 = the track was born with the measured init_vel) appended only under the coarse-stage latch
        log_tracks_.open(d, "fine_tracks.csv.gz", std::string("stamp,track_id,x,y,z,vx,vy,vz,P00,P11,P22,P33,P44,P55,t_since_update,updated,P34,P35,P45,tentative,conf,dyn_state,T_last,published") +
                                                      (umap::legacy::flags().dyntestCoarse() ? ",birth_vel" : ""));
        log_nis_.open(d, "fine_nis.csv.gz", "stamp,track_id,t_since_update,d2,logdetS");
        log_confirm_.open(d, "fine_confirm.csv.gz", "stamp,track_id,event,frames,hits");
        if (umap::legacy::flags().velmeas)
            log_vel_nis_.open(d, "fine_vel_nis.csv.gz", "stamp,track_id,d2,n,Pvv0,Pvv1,Pvv2,Rv0,Rv1,Rv2");
        if (umap::legacy::flags().dyntestFine())   // superseded fine-stage build only
            log_dyntest_.open(d, "fine_dyntest.csv.gz", "stamp,track_id,T,vx,vy,vz,s0,s1,s2,n,state_before,state_after");
    }
    if (rm_on_) {
        // relative name: /<ns>/rematch/relink in the Arena (the coarse node subscribes to the same relative name in the same namespace)
        relink_pub_ = nh_.advertise<umap::TrackFeedbackArray>("rematch/relink", 20);
        if (!rematch_params_.KF_LOG_DIR.empty()) {
            const std::string &d = rematch_params_.KF_LOG_DIR;
            log_rm_cands_.open(d, "rematch_cands.csv.gz",
                               "stamp,cand_coarse_id,cand_kind,target_fine_id,target_where,gap_s,dist_xy,reach_r,cos,feat_ok,accepted,target_x,target_y,cand_x,cand_y,d2,logdetS,llr_kin,llr_app,score");
            log_rm_events_.open(d + "/relink_events.csv");
            log_rm_events_ << "stamp,fine_id,coarse_id,gap_s,dist_xy,cos,target_x,target_y,cand_x,cand_y,llr_kin,llr_app\n";
        }
        // LLR1: appearance term of the relink score, "s,llr" table calibrated on GT-labelled pairs (llr/llr_calib.py). Missing table = kinematics only (loud).
        if (rm_app_calib_file_.empty() || !rm_calib_.load(rm_app_calib_file_))
            ROS_ERROR("[Rematch] re-match appearance table '%s' missing or unreadable: relink score uses the kinematic LLR only", rm_app_calib_file_.c_str());
        else
            ROS_INFO("[Rematch] re-match appearance table loaded: %zu points from %s", rm_calib_.s.size(), rm_app_calib_file_.c_str());
        ROS_INFO("[Rematch] re-match ON (LLR score): T_lost=%.2f s v_max=%.2f m/s margin=%.2f m q_xy=%.4f log_prior_odds=%.2f llr_app_clip=%.1f ema_alpha=%.2f border_px=%.1f image=%dx%d",
                 rm_.T_lost, rm_.v_max, rm_.margin, rm_.q_xy, rm_.log_prior_odds, rematch_params_.LLR_APP_CLIP, rm_.ema_alpha, rm_.border_px, rm_.image_w, rm_.image_h);
    }
    ROS_INFO("Rematch node initialized (M-of-N confirm M=%d N=%d, gate chi2=%.2f beta=%.3f llr_app_clip=%.1f use_appearance=%d kf q_xy=%.3f q_z=%.3f gravity_frame='%s' output_frame='%s' kf_log='%s').",
             rematch_params_.CONFIRM_M, rematch_params_.CONFIRM_N,
             rematch_params_.GATE_CHI2, rematch_params_.BETA, rematch_params_.LLR_APP_CLIP, rematch_params_.USE_APPEARANCE,
             rematch_params_.KF_Q_XY, rematch_params_.KF_Q_Z, rematch_params_.KF_GRAVITY_FRAME.c_str(),
             rematch_params_.REMATCH_OUTPUT_FRAME.c_str(), rematch_params_.KF_LOG_DIR.c_str());
}

rematchNode::~rematchNode()
{
    log_assoc_.close();
    log_cands_.close();
    log_tracks_.close();
    log_nis_.close();
    log_confirm_.close();
    log_vel_nis_.close();
    log_dyntest_.close();
    log_rm_cands_.close();
    if (log_rm_events_.is_open()) log_rm_events_.close();
    ROS_INFO("Rematch node shutting down.");
}

/// @brief Callback function. Convert Obstacle message to tracker measurements & features.
/// @param dync_obstacle_msg
void rematchNode::obstacles2Tracker(const umap::Obstacles &dync_obstacle_msg)
{
    // ── Profiling: record callback entry time ─────────────────────────────────
    tp_cb_start_ = std::chrono::steady_clock::now();

    curr_obstacles_raw_ = dync_obstacle_msg;
    stat_num_unobserved_ = 0;

    // Process-noise frame: G = R(output <- gravity) once per frame at the message stamp, set on every
    // tracker before any predict / innovation of this frame (Q_out = G Q_grav G').
    {
        const Eigen::Matrix3d& G = grav_.update(tf_buffer_, dync_obstacle_msg.header.stamp);
        for (auto& tr : trackers_) tr.setGravityRotation(G);
    }

    ROS_INFO("[Rematch] msg sizes -- box_ids:%zu centroid_x:%zu centroid_y:%zu centroid_z:%zu width:%zu height:%zu thickness:%zu box_w:%zu box_h:%zu features:%zu", 
             dync_obstacle_msg.box_ids.size(), dync_obstacle_msg.centroid_x.size(), dync_obstacle_msg.centroid_y.size(), dync_obstacle_msg.centroid_z.size(),
             dync_obstacle_msg.width.size(), dync_obstacle_msg.height.size(), dync_obstacle_msg.thickness.size(),
             dync_obstacle_msg.box_width.size(), dync_obstacle_msg.box_height.size(), dync_obstacle_msg.features.size());

    // 1. Extract 3D bounding boxes from the message
    std::vector<Eigen::Vector3d> centroid_measurements;
    std::vector<Eigen::Vector3d> dimensions;
    std::vector<Eigen::Vector2d> HWboxes;
    std::vector<std::vector<float>> features;
    std::vector<rematchNode::ObstacleMeasureFeature> curr_obstacles;

    for (size_t i = 0; i < dync_obstacle_msg.box_ids.size(); i++)
    {
        bool index_ok = true;
        if (i >= dync_obstacle_msg.centroid_x.size() || i >= dync_obstacle_msg.centroid_y.size() || i >= dync_obstacle_msg.centroid_z.size()) {
            ROS_ERROR("[Rematch][IdxMismatch] centroid size too short for i=%zu: cx=%zu cy=%zu cz=%zu", i,
                      dync_obstacle_msg.centroid_x.size(), dync_obstacle_msg.centroid_y.size(), dync_obstacle_msg.centroid_z.size());
            index_ok = false;
        }
        if (i >= dync_obstacle_msg.width.size() || i >= dync_obstacle_msg.height.size() || i >= dync_obstacle_msg.thickness.size()) {
            ROS_ERROR("[Rematch][IdxMismatch] dimension size too short for i=%zu: w=%zu h=%zu t=%zu", i,
                      dync_obstacle_msg.width.size(), dync_obstacle_msg.height.size(), dync_obstacle_msg.thickness.size());
            index_ok = false;
        }
        if (i >= dync_obstacle_msg.box_width.size() || i >= dync_obstacle_msg.box_height.size()) {
            ROS_ERROR("[Rematch][IdxMismatch] box2D size too short for i=%zu: bw=%zu bh=%zu", i,
                      dync_obstacle_msg.box_width.size(), dync_obstacle_msg.box_height.size());
            index_ok = false;
        }
        if (i >= dync_obstacle_msg.features.size()) {
            ROS_ERROR("[Rematch][IdxMismatch] features vector shorter than box_ids: i=%zu features.size=%zu", i, dync_obstacle_msg.features.size());
            index_ok = false;
        } else {
            ROS_INFO("[Rematch] det %zu feature length: %zu", i, dync_obstacle_msg.features[i].data.size());
        }

        if (!index_ok) {
            ROS_WARN("[Rematch] Skip det %zu due to index mismatch", i);
            continue;
        }

        // v1.1 (K3): the filter measurement is the raw detection the coarse stage associated
        // (meas_*), not the coarse posterior (centroid_*). Entries with observed=false are
        // coarse predictions, not detections: they do not enter association.
        // legacy/dataflow (v1): the measurement is the coarse posterior centroid_* of every entry, `observed` is ignored.
        const bool legacy_flow = umap::legacy::flags().dataflow;
        const bool has_meas = i < dync_obstacle_msg.meas_x.size() && i < dync_obstacle_msg.meas_y.size() &&
                              i < dync_obstacle_msg.meas_z.size() && i < dync_obstacle_msg.meas_depth.size() &&
                              dync_obstacle_msg.meas_cov.size() >= 9 * (i + 1);
        bool observed = true;
        if (i < dync_obstacle_msg.observed.size()) observed = dync_obstacle_msg.observed[i];

        Eigen::Vector3d centroid_measurement;
        Eigen::Matrix3d R_meas;
        double depth = std::numeric_limits<double>::quiet_NaN();
        if (has_meas && !legacy_flow) {
            centroid_measurement << dync_obstacle_msg.meas_x[i], dync_obstacle_msg.meas_y[i], dync_obstacle_msg.meas_z[i];
            depth = dync_obstacle_msg.meas_depth[i];
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c)
                    R_meas(r, c) = dync_obstacle_msg.meas_cov[9 * i + 3 * r + c];
            if (!centroid_measurement.allFinite() || !R_meas.allFinite()) observed = false; // NaN = no detection
        } else {
            if (!legacy_flow && !warned_no_meas_) {
                ROS_WARN("[Rematch] Obstacles message has no v1.1 meas_* fields: falling back to centroid_* and a default R (0.1 m)^2 I");
                warned_no_meas_ = true;
            }
            centroid_measurement << dync_obstacle_msg.centroid_x[i], dync_obstacle_msg.centroid_y[i], dync_obstacle_msg.centroid_z[i];
            R_meas = Eigen::Matrix3d::Identity() * 0.01; // (legacy/dataflow: only used if legacy/R is false)
        }

        // K6: every candidate of the message, observed or not
        log_cands_.row("%.6f,%zu,%u,%d,%.6f,%.6f,%.6f,%.6f,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g\n",
                       dync_obstacle_msg.header.stamp.toSec(), i, dync_obstacle_msg.box_ids[i], observed ? 1 : 0,
                       centroid_measurement.x(), centroid_measurement.y(), centroid_measurement.z(), depth,
                       R_meas(0, 0), R_meas(0, 1), R_meas(0, 2), R_meas(1, 1), R_meas(1, 2), R_meas(2, 2));

        if (!observed && !legacy_flow) {
            ++stat_num_unobserved_;
            continue;
        }
        centroid_measurements.push_back(centroid_measurement);

        // Get dimensions
        Eigen::Vector3d dimension;
        dimension << dync_obstacle_msg.width[i], dync_obstacle_msg.height[i], dync_obstacle_msg.thickness[i];
        dimensions.push_back(dimension);

        // Get HW box
        Eigen::Vector2d box2D;
        box2D << dync_obstacle_msg.box_width[i], dync_obstacle_msg.box_height[i];
        HWboxes.push_back(box2D);

        // Get features
        std::vector<float> feature;
        for (size_t j = 0; j < dync_obstacle_msg.features[i].data.size(); j++)
        {
            feature.push_back(dync_obstacle_msg.features[i].data[j]);
        }
        features.push_back(feature);

        // Create obstacle
        rematchNode::ObstacleMeasureFeature obstacle;
        obstacle.centroid_measurement = centroid_measurement;
        obstacle.R = R_meas;
        obstacle.depth = depth;
        obstacle.raw_idx = static_cast<int>(i);
        obstacle.box_id = static_cast<int>(dync_obstacle_msg.box_ids[i]);
        obstacle.dimension = dimension;
        obstacle.box2D = box2D;
        obstacle.feature = feature;
        // Forward upstream confidence; default 1.0 if the array is short
        // (back-compat with old upstream that did not populate the field).
        if (i < dync_obstacle_msg.confidence.size()) {
            obstacle.confidence = dync_obstacle_msg.confidence[i];
        }
        if (rm_on_) {   // re-match interface: confidence 0.5 = probation entry (coarse track not latched); 2-D box corner for the clean-box test
            obstacle.probation = obstacle.confidence < 0.999f;
            if (i < dync_obstacle_msg.box_x.size()) obstacle.box_x = dync_obstacle_msg.box_x[i];
            if (i < dync_obstacle_msg.box_y.size()) obstacle.box_y = dync_obstacle_msg.box_y[i];
        }
        // switch 1 (legacy/velmeas): tracked-point velocity measurement carried with the detection (n = 0: none)
        if (umap::legacy::flags().velmeas && i < dync_obstacle_msg.meas_vel_n.size() && dync_obstacle_msg.meas_vel_n[i] > 0 &&
            dync_obstacle_msg.meas_vel.size() >= 3 * (i + 1) && dync_obstacle_msg.meas_vel_cov.size() >= 9 * (i + 1)) {
            Eigen::Vector3d vm;
            Eigen::Matrix3d Rv;
            vm << dync_obstacle_msg.meas_vel[3 * i], dync_obstacle_msg.meas_vel[3 * i + 1], dync_obstacle_msg.meas_vel[3 * i + 2];
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c) Rv(r, c) = dync_obstacle_msg.meas_vel_cov[9 * i + 3 * r + c];
            if (vm.allFinite() && Rv.allFinite()) {
                obstacle.vel = vm;
                obstacle.vel_cov = Rv;
                obstacle.vel_n = static_cast<int>(dync_obstacle_msg.meas_vel_n[i]);
            }
        }
        // switch B v2: the triggering reading of the coarse latch, zero covariance = none (only used for a track born from this entry)
        if (umap::legacy::flags().dyntestCoarse() && dync_obstacle_msg.init_vel.size() >= 3 * (i + 1) && dync_obstacle_msg.init_vel_cov.size() >= 9 * (i + 1)) {
            Eigen::Vector3d iv;
            Eigen::Matrix3d ic;
            iv << dync_obstacle_msg.init_vel[3 * i], dync_obstacle_msg.init_vel[3 * i + 1], dync_obstacle_msg.init_vel[3 * i + 2];
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c) ic(r, c) = dync_obstacle_msg.init_vel_cov[9 * i + 3 * r + c];
            if (iv.allFinite() && ic.allFinite() && ic.diagonal().maxCoeff() > 0.0) {
                obstacle.init_vel = iv;
                obstacle.init_vel_cov = ic;
                obstacle.has_init_vel = true;
            }
        }
        curr_obstacles.push_back(obstacle);

        ROS_INFO_STREAM("\033[1;35m[Rematch] Receive obstacle " << i 
            << " position: [" << centroid_measurement.transpose() 
            << "], size: [" << dimension.transpose() << "]\033[0m");
    }
    curr_centroidMeasurements_ = centroid_measurements;
    curr_sizes_ = dimensions;
    curr_cands_ = curr_obstacles;
    ROS_INFO("[Rematch] %zu observed candidates, %d unobserved dropped before association",
             curr_obstacles.size(), stat_num_unobserved_);

    // ── Profiling: parsing done ───────────────────────────────────────────────
    tp_parse_done_ = std::chrono::steady_clock::now();
    stat_num_detections_ = static_cast<int>(curr_obstacles.size());
    stat_num_trackers_   = static_cast<int>(trackers_.size());

    try {
        matchAndUpdate(curr_obstacles);
    } catch (const std::exception& e) {
        ROS_ERROR_STREAM("Exception caught in ## matchAndUpdate ##: " << e.what());
    }


    if (umap::legacy::flags().instsel) {   // switch 2: right after the update, before the (slow) visualisation
        try {
            publishTrackFeedback(dync_obstacle_msg.header.stamp);
        } catch (const std::exception& e) {
            ROS_ERROR_STREAM("Exception caught in ## publishTrackFeedback ##: " << e.what());
        }
    }

    try {
        publishVisualization();
    } catch (const std::exception& e) {
        ROS_ERROR_STREAM("Exception caught in ## publishVisualization ##: " << e.what());
    }

    // ── Profiling: visualization done ────────────────────────────────────────
    tp_vis_done_ = std::chrono::steady_clock::now();

    try {
        publishTrackerDetails(dync_obstacle_msg.header.stamp.toSec());
    } catch (const std::exception& e) {
        ROS_ERROR_STREAM("Exception caught in ## publishTrackerDetails ##: " << e.what());
    }

    // ── Profiling: assemble and publish statistics ────────────────────────────
    {
        auto tp_end = std::chrono::steady_clock::now();
        umap::RematchStatistics stats;
        stats.header.stamp    = dync_obstacle_msg.header.stamp;
        stats.header.frame_id = "rematch_profiler";

        stats.num_detections    = stat_num_detections_;
        stats.num_trackers      = stat_num_trackers_;
        stats.num_matched       = stat_num_matched_;
        stats.num_unmatched_det = stat_num_unmatched_;

        stats.t_parse_ms       = ms_between(tp_cb_start_,   tp_parse_done_);
        stats.t_cost_matrix_ms = ms_between(tp_parse_done_,  tp_cost_done_);
        stats.t_association_ms = ms_between(tp_cost_done_,   tp_assoc_done_);
        stats.t_update_ms      = ms_between(tp_assoc_done_,  tp_update_done_);
        stats.t_publish_vis_ms = ms_between(tp_update_done_, tp_vis_done_);
        stats.t_publish_det_ms = ms_between(tp_vis_done_,    tp_end);
        stats.t_total_ms       = ms_between(tp_cb_start_,    tp_end);

        publishStatistics(stats);
    }

    log_cands_.flush();
    log_assoc_.flush();
    log_tracks_.flush();
    log_nis_.flush();
    log_confirm_.flush();
    log_vel_nis_.flush();
    log_dyntest_.flush();
    if (rm_on_) {
        log_rm_cands_.flush();
        if (log_rm_events_.is_open()) log_rm_events_.flush();
    }
}
