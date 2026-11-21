/// @brief Params used in each module

#ifndef UMAP_PARAMS_H
#define UMAP_PARAMS_H

#include <string>

struct umapParams {
    // Depth range of the U-map [m] (depth_factor = 1: depth images are in metres).
    // Keep bin width (max_dist - min_dist) / hist_size = 0.04 m when changing max_dist:
    // the 9-row blur and the 1.3x box thickness are defined in bins.
    float max_dist = 7.0f;
    float min_dist = 0.0f;
    float depth_factor = 1.0f;
    int hist_size = 175;
    // Point of interest: slab pixel count >= fy * min_height_m / z_bin (physical, umap_core.h). min_height_m is the
    // height of the counted (above ground_z_max) part of a structure. 0.3 m: well below a pedestrian (1.6 m counted,
    // a child ~0.9 m), above ground-removal residue and depth noise (counts of those are < 1 px per 4 cm bin).
    float min_height_m = 0.30f;
    // Depth extent of a detected box = robust spread (p10..p90) of its member pixels, floored at this body-depth prior
    // (the back of an object is never seen by the depth camera); see umap_core.h BoxMembers. 0.4 m = footprint depth of a
    // walking pedestrian (torso 0.25-0.3 m + arm/leg swing; GT disc radius 0.25): picked from a 0.3/0.4/0.5 replay sweep, it
    // gives tracker radius 0.22-0.26 m and the smallest radial bias of the box centre (the centre sits half a thickness
    // behind the front surface).
    float min_thickness_m = 0.40f;
    // DEPRECATED, ignored (replaced by min_height_m): per-column normalised fraction and the line-sum test.
    float threshold_point = 0.05f;
    float threshold_line = 5.0f;

    // Minimum line length in the U-map, metric: L(z) = max(min_length_floor_px, fx * min_width_m / z).
    float min_width_m = 0.20f;
    int min_length_floor_px = 4;
    // DEPRECATED, ignored (replaced by min_width_m / min_length_floor_px). Kept so old yaml files
    // still parse; the node warns when it is set.
    int min_length_line = 30;

    // Ground removal (needs a camera->ground_frame TF at the image stamp; fails loudly if missing).
    bool ground_removal = true;
    float ground_z_max = 0.10f;       // m above the ground plane: pixels below are ground
    std::string ground_frame = "odom";  // z-axis up, ground plane at z = ground_z_offset
    float ground_z_offset = 0.0f;
    float tf_timeout_s = 0.1f;        // wait for TF at the image stamp
    float tf_fatal_after_s = 5.0f;    // ROS_FATAL + shutdown if no TF for this long (wall time)

    // Static channel clouds (planner static obstacles from perception only). Off by default; see umap_core.h depthVoxelPoints.
    bool static_cloud_enable = false;
    float static_cloud_voxel_m = 0.05f;         // non-ground points (marking + clearing)
    float static_cloud_ground_voxel_m = 0.10f;  // ground points (clearing only)
    int static_cloud_stride = 2;                // use every 2nd pixel (both directions)
    std::string static_cloud_topic = "/umap/nonground_points";
    std::string static_cloud_ground_topic = "/umap/ground_points";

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

    double AVERAGE_DEPLACEMENT_THRESHOLD; // m threshold for average displacement of a tracker
    int HISTORY_SIZE; // 每个tracker的历史vel和pos留存长度
    int STATUS_HISTORY_SIZE; // 每个tracker的历史STATUS留存长度
    int MIN_CONSECUTIVE_FRAMES_FOR_STATUS_CHANGE; // tracker改变状态所需要的最小稳定帧, <= STATUS_HISTORY_SIZE!
};

struct rematchParams{
    double SIMILARITY_THRESHOLD;
    double SIMILARITY_WEIGHT;

    double DISTANCE_THRESHOLD;
    double DISTANCE_WEIGHT;

    double IOU_THRESHOLD;
    double IOU_WEIGHT; // TODO: 在rematch中订阅yaml的参数更新

    double MAX_TRACKER_AGE; // seconds, max age of a tracker without updates
    double UNMATCHED_PUBLISH_TIMEOUT; // seconds, how long to keep publishing unmatched trackers
    double EXPANSION_RATE = 0.3; // per second dimension expansion rate for dynamic trackers

    std::string REMATCH_VIS_FRAME = "camera_color_optical_frame";
    std::string REMATCH_OUTPUT_FRAME = ""; // frame_id stamped on tracker_details / obstacles downstream; empty -> fallback to REMATCH_VIS_FRAME
};

#endif // UMAP_PARAMS_H