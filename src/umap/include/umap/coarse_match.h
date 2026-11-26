/// @file tracker_demo.h
/// @brief: Header file for the demo_node that uses the ObstacleTracker class
#include <umap/KalmanFilter.h>
#include <umap/ObstacleTracker.h>
#include <umap/umapType.h>
#include <umap/params.h>
#include <umap/gz_log.h>
#include <umap/coarse_latch.h>
#include <umap/Obstacles.h>
#include <umap/TrackFeedbackArray.h>
#include <umap/rematch_pool.h>
#include <umap/gravity_rotation.h>
#include <Eigen/Dense>
#include <vector>
#include <ros/ros.h>
#include <visualization_msgs/MarkerArray.h>
#include <nav_msgs/Path.h>
#include <geometry_msgs/PoseStamped.h>
#include <std_msgs/ColorRGBA.h>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>
#include <array>
#include <set>


class trackerNode{
public:
    trackerNode(ros::NodeHandle& nh);
    ~trackerNode();
    trackerParams params_; // Parameters for the coarse tracker
    
    void boxes3DCallback(const umap::BoundingBoxes3D& boxes3D_msg);
    void boxes2DCallback(const umap::BoundingBoxes2D& boxes2D_msg);

private:
    ros::NodeHandle& nh_;
    ros::Subscriber HW_bbox_sub_;
    ros::Subscriber boxes3D_sub_;
    ros::Subscriber boxes2D_sub_;

    ros::Publisher marker_pub_;
    ros::Publisher text_marker_pub_;
    ros::Publisher path_pub_;
    ros::Publisher obstacles_pub_; // Publisher for obstacles message (tracker/dynamic_obstacles)
    // switch B v2 (legacy/dyntest, stage coarse): tracker/observed_obstacles (every observed track) out, /model_output/velmeas_all (switch-1 readings) in
    ros::Publisher observed_pub_;
    ros::Subscriber velmeas_sub_;
    umap::latch::StampTrackMap stamp_tracks_;   // (stamp, box id) -> coarse track id of the published frames
    umap::GzCsv log_latch_;                     // coarse_latch.csv.gz: one row per received reading
    double latest_coarse_stamp_ = -1.0;
    bool fuse_v1_ = false;                      // dyntest/fuse_v1: the latch also needs v1's motion cues (tracker.isDynamic) to agree
    int confirm_m_ = 1, confirm_n_ = 1;         // dyntest/confirm_m, confirm_n: stage-2 M-of-N confirmation of the latch (1 / 1 = latch at the first passing reading)
    long n_readings_ = 0, n_pass_ = 0, n_late_ = 0, n_late_latched_ = 0, n_latched_ = 0, n_unmapped_ = 0;
    /// /model_output/velmeas_all callback: apply every reading with n > 0 to its coarse track (latch L1)
    void velmeasCallback(const umap::Obstacles& msg);

    // Re-match interface (rematch/enable, plan 2026-11-26): pool of recently lost LATCHED tracks, probation entries, relink subscriber. All of it is inert
    // (rm_on_ false) with the default parameters.
    umap::rematch::Params rm_;                        // rematch/* parameters
    bool rm_on_ = false;                              // rematch/enable AND the coarse-stage latch (legacy/dyntest, stage coarse)
    umap::rematch::LostPool<umap::rematch::LostPoint> rm_pool_;   // lost latched coarse tracks (position at the last update, last update time)
    std::map<int, double> rm_birth_;                  // coarse id -> stamp of the birth of the tracker
    std::set<int> rm_probation_;                      // coarse ids sent as probation entries in the last dynamic_obstacles message
    ros::Subscriber relink_sub_;                      // rematch/relink (TrackFeedbackArray) from the fine node
    umap::GzCsv log_rm_;                              // rematch_coarse.csv.gz: pool size and probation entries per frame
    long rm_n_relink_ = 0;                            // trackers latched by a relink message
    /// rematch/relink callback: latch the live unlatched coarse track named by each TrackFeedback (cause: relink).
    void relinkCallback(const umap::TrackFeedbackArray& msg);

    std::vector<onboardDetector::ObstacleTracker> trackers_; // Global list of trackers
    std::vector<Eigen::Vector3d> curr_measurements_; // x, y, z (output frame)
    std::vector<Eigen::Matrix3d> curr_R_;            // measurement covariance of each kept detection, output frame
    std::vector<double> curr_depth_;                 // optical-axis depth z_cam of each kept detection (m)
    std::vector<size_t> curr_kept_indices_;          // original coarse_dets box index of each kept detection (K6 coarse_tracks)
    std::vector<Eigen::Vector3d> curr_sizes_; // width, height, thickness
    std::vector<sensor_msgs::Image> curr_masks_; // Store masks for each bounding box
    umap::BoundingBoxes2D curr_boxes2D_raw_; // raw 2D boxes from message
    umap::BoundingBoxes3D curr_boxes3D_raw_; // raw 3D boxes from message


    std::map<int, int> id_mapping_; // TODO: 改为绝对索引，而非trackers_ 索引到 measurements索引之间的映射
    std::map<int, std::vector<int>> invalid_match_mapping_; // For storing invalid matches (tracker idx -> list of detection idxs)

    int nextAvailableTrackerId = 0; // For generating unique tracker IDs

    // TF buffer + listener: used to transform measurements from the source
    // sensor frame (e.g. d435_color_optical_frame) to COARSE_OUTPUT_FRAME
    // (typically `odom`) at the message stamp. KF state is stored in
    // COARSE_OUTPUT_FRAME so that robot motion does NOT appear as obstacle
    // motion (no fake-dynamic-obstacle artifacts during turns).
    tf2_ros::Buffer tf_buffer_;
    tf2_ros::TransformListener tf_listener_;
    umap::GravityRotation grav_; // G = R(COARSE_OUTPUT_FRAME <- kf/GRAVITY_FRAME), Q is defined in the gravity frame

    /// @brief Look up the transform source_frame -> COARSE_OUTPUT_FRAME at `stamp`
    /// once per frame. A point p maps to C*p + t, a covariance R to C*R*C'.
    /// On lookup failure returns false — caller MUST skip the KF update for the
    /// frame's detections (only predict() is allowed). Do not silently fall back
    /// to a different frame, which would pollute KF state semantics.
    bool lookupSourceToOutput(const std::string& source_frame,
                              const ros::Time& stamp,
                              Eigen::Matrix3d& C,
                              Eigen::Vector3d& t) const;

    /// Measurement covariance in the optical frame for a detection at depth z (m):
    /// diag(s_l(z)^2, s_l(z)^2, s_d(z)^2).
    Eigen::Matrix3d opticalCovariance(double z_cam) const;

    // K6 logs (gzip CSV in params_.KF_LOG_DIR; no-ops when the dir is empty)
    umap::GzCsv log_dets_;
    umap::GzCsv log_nis_;
    umap::GzCsv log_tracks_;
    void logCoarseTracks(double stamp, const std::set<int>& born_ids);

    std::map<int, std::vector<geometry_msgs::PoseStamped>> tracker_paths_; // Store historical positions for each tracker
    const size_t max_path_length_ = 100; // Maximum number of historical positions to store
    std::set<int> last_published_ids_; // Tracker IDs whose cube/text markers were published last frame

    // Last observed data per tracker (to continue publishing when unmatched)
    std::map<int, sensor_msgs::Image> last_mask_by_tracker_;
    std::map<int, std::array<int,4>> last_box2d_by_tracker_; // x,y,width,height
    std::map<int, Eigen::Vector3d> last_size3d_by_tracker_; // width, height, thickness

    Eigen::MatrixXd getCost_matrix(std::vector<onboardDetector::ObstacleTracker>& trackers, const std::vector<Eigen::Vector3d>& measurements, const std::vector<Eigen::Vector3d>& bbox_sizes, 
        const double iou_threshold, const double dist_threshold,
        const double iou_weight, const double dist_weight);
    std::vector<std::pair<int, int>> association(const Eigen::MatrixXd& cost_matrix);
    void matchAndUpdate(const std::vector<Eigen::Vector3d>& measurements, const std::vector<Eigen::Vector3d>& bbox_sizes);
    void publishVisualization();
    void publishDynamicBoxes2D(const ros::Time& stamp); // New function to publish dynamic boxes

    bool isDynamicTracker(onboardDetector::ObstacleTracker& tracker) const;
};
