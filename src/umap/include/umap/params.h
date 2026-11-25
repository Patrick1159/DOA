/// @brief Params used in each module

#ifndef UMAP_PARAMS_H
#define UMAP_PARAMS_H

#include <ros/ros.h>

struct umapParams {
    int max_dist = 5000;
    int min_dist = 500;
    float depth_factor = 1.0f;
    int hist_size = 150;
    float threshold_point = 0.05f;
    float threshold_line = 5.0f;
    int min_length_line = 30;
    bool inverse_depth = false;  // 控制是否翻转深度图
    bool enable_horizontal_merge = false;
    int merge_horizontal_gap = 30;
    int merge_max_row_gap = 8;
    float merge_min_vertical_overlap_ratio = 0.3f;

    bool enable_adaptive_horizontal_merge = true;
    int adaptive_merge_min_gap = 20;
    int adaptive_merge_max_gap = 100;
    float adaptive_merge_near_ratio = 0.25f;
    float adaptive_merge_far_ratio = 0.85f;

    std::string camera_frame = "camera_color_optical_frame"; // default frame id
    float fx = 525.0;
    float fy = 525.0;
    float px = 319.5;
    float py = 239.5;
    bool legacy_nanbox = false;  // legacy/nanbox: v1 box geometry, no NaN-box filter

    // Item C, used only with legacy/udepth_thresh = false (the v2 far-range scheme; values and names as the v2 umapParams, DOA/src/umap/include/umap/params.h)
    float min_height_m = 0.30f;       // point of interest: slab pixel count >= fy * min_height_m / z_bin (v2 params.h:19)
    bool ground_removal = true;       // v2 params.h:38
    float ground_z_max = 0.10f;       // m above the ground plane: pixels below are ground (v2 params.h:39)
    std::string ground_frame = "odom";  // z up, ground at z = ground_z_offset (v2 params.h:40)
    float ground_z_offset = 0.0f;     // v2 params.h:41
    float tf_timeout_s = 0.1f;        // wait for TF at the image stamp (v2 params.h:42)
    float tf_fatal_after_s = 5.0f;    // ROS_FATAL + shutdown if no TF for this long, wall time (v2 params.h:43)
};

struct trackerParams{
    double DYNAMIC_IOU_THRESHOLD; // IoU threshold for in matching process
    double DYNAMIC_DIST_THRESHOLD; // m threshold for dynamic obstacles
    double iou_weight;
    double dist_weight;

    double DYNAMIC_VELOCITY_THRESHOLD; // m/s threshold for dynamic obstacles
    double DYNAMIC_VELOCITY_MAX; // m/s threshold for dynamic obstacles
    double SUSTAINED_VELOCITY_THRESHOLD;
    int SUSTAINED_VELOCITY_COUNT; // number of frames to check sustained velocity
    double MAX_TRACKER_AGE; // seconds, max age of a tracker without updates
    double UNMATCHED_PUBLISH_TIMEOUT; // seconds, how long to keep publishing unmatched dynamic trackers
    double EXPANSION_RATE = 0.3; // per second dimension expansion rate for dynamic trackers

    // Candidate publishing: trackers that have at least 1 KF-estimated velocity
    // and whose latest |v| > CANDIDATE_VELOCITY_THRESHOLD are published with
    // confidence=0.5 even before the SUSTAINED hysteresis fires. Set to a
    // large value (e.g. 1e6) to disable.
    double CANDIDATE_VELOCITY_THRESHOLD = 0.2;

    std::string COARSE_VIS_FRAME = "camera_color_optical_frame"; // visualization frame for RViz markers
    std::string COARSE_OUTPUT_FRAME = ""; // frame_id stamped on obstacles_msg downstream; empty -> fallback to COARSE_VIS_FRAME

    // Ground filter: detections whose centroid in COARSE_OUTPUT_FRAME has
    // z below this value are dropped. Targets the camera's view of the
    // floor being misclassified as a low dynamic obstacle. Assumes the
    // output frame's z-axis is up and z=0 lies on the ground (true for
    // `odom` in the standard ROS convention).
    double MIN_OBSTACLE_Z = 0.1; // meters

    // Segmentation-first front end: true = detections carry a persistent track id in BoundingBoxes3D.box_ids and are paired to trackers by id
    // (include/umap/external_ids.h); IoU + Munkres is not run. false = the shipped association.
    bool EXTERNAL_IDS = false;

    // v1.1 Kalman filter: process noise (continuous white-noise acceleration,
    // m^2/s^3) and the depth-dependent measurement model of the U-box centroid.
    // In the camera optical frame R = diag(s_l(z)^2, s_l(z)^2, s_d(z)^2),
    // s_d(z) = a_d + b_d z^2 along the optical axis, s_l(z) = a_l + b_l z laterally.
    double KF_Q_XY = 1.0;
    double KF_Q_Z = 0.05;
    double KF_A_D = 0.05;
    double KF_B_D = 0.01;
    double KF_A_L = 0.03;
    double KF_B_L = 0.01;
    // v1.1 r5 outlier gate: a coarse association whose squared Mahalanobis distance exceeds this is an outlier
    // (no update, the track coasts, the detection is not used to birth a track). chi2_{3,0.99}.
    double KF_GATE_CHI2 = 0.0;   // <= 0: coarse outlier gate off (on hold pending user decision, 2026-11-24)
    // Q is defined in this gravity-aligned frame (z up) and rotated into the filter's output frame.
    std::string KF_GRAVITY_FRAME = "odom";
    std::string KF_LOG_DIR = ""; // empty = no K6 logging

    double AVERAGE_DEPLACEMENT_THRESHOLD; // m threshold for average displacement of a tracker
    int HISTORY_SIZE; // 每个tracker的历史vel和pos留存长度
    int STATUS_HISTORY_SIZE; // 每个tracker的历史STATUS留存长度
    int MIN_CONSECUTIVE_FRAMES_FOR_STATUS_CHANGE; // tracker改变状态所需要的最小稳定帧, <= STATUS_HISTORY_SIZE!
};

struct rematchParams{
    // v1.1 association cost = -(kinematic LLR + appearance LLR), gated by chi2
    double GATE_CHI2 = 11.34;        // chi2_{3, 0.99}: gate on the squared Mahalanobis distance
    double BETA = 0.05;              // spatial density of new/false candidates (1/m^3)
    double LLR_APP_CLIP = 4.0;       // |LLR_app| is clipped to this value
    bool USE_APPEARANCE = true;      // false: LLR_app = 0 (geometry-only ablation)
    // v1.1 r5 M-of-N confirmation: a new fine track is tentative (not published) until it has CONFIRM_M hits in its
    // first CONFIRM_N frames (fine-stage messages since birth, the birth frame is frame 1 and a hit); otherwise deleted.
    // CONFIRM_M <= 1: confirmed at birth (round-4 behaviour).
    int CONFIRM_M = 1;
    int CONFIRM_N = 1;
    std::string APPEARANCE_CALIB_FILE = ""; // CSV "s,llr"; empty/missing: LLR_app = 0 ("uncalibrated")

    // v1 fine-stage cost and gates, read only under legacy/cost (defaults = the v1 code defaults)
    double SIMILARITY_THRESHOLD = 0.6;
    double SIMILARITY_WEIGHT = 0.5;
    double IOU_THRESHOLD = 0.5;       // < 0 disables the IoU gate
    double IOU_WEIGHT = 0.5;
    double DISTANCE_THRESHOLD = 0.1;
    double DISTANCE_WEIGHT = 0.5;

    // Kalman filter process noise (same parameters as the coarse node)
    double KF_Q_XY = 1.0;
    double KF_Q_Z = 0.05;
    std::string KF_GRAVITY_FRAME = "odom"; // frame in which Q is defined (z up), see trackerParams
    std::string KF_LOG_DIR = ""; // empty = no K6 logging

    double MAX_TRACKER_AGE; // seconds, max age of a tracker without updates
    double UNMATCHED_PUBLISH_TIMEOUT; // seconds, how long to keep publishing unmatched trackers
    double EXPANSION_RATE = 0.3; // per second dimension expansion rate for dynamic trackers

    std::string REMATCH_VIS_FRAME = "camera_color_optical_frame";
    std::string REMATCH_OUTPUT_FRAME = ""; // frame_id stamped on tracker_details / obstacles downstream; empty -> fallback to REMATCH_VIS_FRAME
};

#endif // UMAP_PARAMS_H