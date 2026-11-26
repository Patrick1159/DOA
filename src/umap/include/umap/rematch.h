/// @file rematch.h

#include <umap/KalmanFilter.h>
#include <umap/ObstacleTracker.h>
#include <umap/params.h>
#include <umap/gz_log.h>
#include <umap/gravity_rotation.h>
#include <umap/Obstacles.h>
#include <umap/TrackerDetailArray.h>
#include <umap/RematchStatistics.h>
#include <umap/TrackFeedbackArray.h>
#include <umap/rematch_pool.h>

#include <Eigen/Dense>
#include <vector>
#include <chrono>
#include <limits>
#include <ros/ros.h>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>
#include <visualization_msgs/MarkerArray.h>
#include <nav_msgs/Path.h>
#include <geometry_msgs/PoseStamped.h>
#include <std_msgs/ColorRGBA.h>
#include <set>
#include <map>
#include <string>
#include <fstream>

class rematchNode{
public:
    rematchNode(ros::NodeHandle& nh);
    ~rematchNode();
    
    void obstacles2Tracker(const umap::Obstacles& dync_boxes3D_msg);

    struct ObstacleMeasureFeature {
        Eigen::Vector3d centroid_measurement; // raw detection centroid (v1.1), output frame
        Eigen::Matrix3d R = Eigen::Matrix3d::Identity(); // measurement covariance, output frame
        double depth = std::numeric_limits<double>::quiet_NaN(); // optical-axis depth (m)
        Eigen::Vector3d dimension;
        Eigen::Vector2d box2D;
        std::vector<float> feature;
        float confidence = 1.0f;  // forwarded from upstream Obstacles.confidence
        int raw_idx = -1;         // index in the Obstacles message (join key of the K6 logs)
        int box_id = -1;          // coarse tracker id carried in Obstacles.box_ids
        // switch 1 (legacy/velmeas): tracked-point velocity measurement of this detection, output frame; vel_n = 0: none
        Eigen::Vector3d vel = Eigen::Vector3d::Zero();
        Eigen::Matrix3d vel_cov = Eigen::Matrix3d::Identity();
        int vel_n = 0;
        // switch B v2 (coarse-stage latch): the reading that made the coarse track dynamic (same frame as the measurement); used only to initialise a track
        // BORN from this entry (v = init_vel, P_vv = init_vel_cov). has_init_vel = false: none.
        Eigen::Vector3d init_vel = Eigen::Vector3d::Zero();
        Eigen::Matrix3d init_vel_cov = Eigen::Matrix3d::Zero();
        bool has_init_vel = false;
        // re-match interface (rematch/enable): 2-D box top-left (px) and the entry kind. probation = a coarse entry that is not latched (confidence != 1.0):
        // it enters the re-link step only, never normal association or a birth.
        double box_x = 0.0, box_y = 0.0;
        bool probation = false;
    };

    /// Appearance log-likelihood ratio ln p(s|same) - ln p(s|diff) as a function of the
    /// cosine similarity s. CSV with header "s,llr", s ascending on [-1, 1]; linear
    /// interpolation, clamped at both ends.
    struct AppearanceCalib {
        std::vector<double> s, llr;
        bool loaded = false;
        bool load(const std::string& path);   // false (and loaded=false) if missing/empty/malformed
        double lookup(double sim) const;
    };
private:
    ros::NodeHandle& nh_;
    ros::Subscriber obstacles_sub_;
    ros::Publisher marker_pub_;
    ros::Publisher text_marker_pub_;
    ros::Publisher path_pub_;
    ros::Publisher tracker_details_pub_;
    ros::Publisher statistics_pub_;   ///< Publishes to /rematch_statistics
    ros::Publisher track_feedback_pub_; ///< switch 2 (legacy/instsel): /rematch/track_feedback, advertised only when the flag is on
    
    rematchParams rematch_params_;

    // TF for the gravity-frame rotation G = R(REMATCH_OUTPUT_FRAME <- kf/GRAVITY_FRAME) (Q is defined in the gravity frame)
    tf2_ros::Buffer tf_buffer_;
    tf2_ros::TransformListener tf_listener_;
    umap::GravityRotation grav_;

    std::vector<onboardDetector::ObstacleTracker> trackers_;
    std::vector<Eigen::Vector3d> curr_centroidMeasurements_; // x, y, z
    std::vector<Eigen::Vector3d> curr_sizes_; // width, height, thickness
    umap::Obstacles curr_obstacles_raw_; // raw 3D boxes from message


    AppearanceCalib calib_;
    bool warned_no_meas_ = false;     // one-time WARN: upstream message lacks the v1.1 meas_* fields

    /// One (track, candidate) pair inside the chi2 gate (K6 fine_assoc.csv.gz).
    struct PairInfo {
        int track_idx, cand_idx;   // cand_idx indexes the observed-candidate list of this frame
        double d2, logdetS, llr_kin, s, llr_app;
        bool assigned = false;
        double iou = std::numeric_limits<double>::quiet_NaN();   // legacy/cost only
        double dist = std::numeric_limits<double>::quiet_NaN();
        double cost = std::numeric_limits<double>::quiet_NaN();
    };
    std::vector<PairInfo> pair_info_;
    std::vector<ObstacleMeasureFeature> curr_cands_; // observed candidates of the current frame
    int stat_num_unobserved_ = 0;     // observed=false entries dropped before association

    // K6 logs (gzip CSV in rematch_params_.KF_LOG_DIR; no-ops when the dir is empty)
    umap::GzCsv log_assoc_, log_cands_, log_tracks_, log_nis_, log_confirm_;
    double kf_a_d_ = 0.05, kf_b_d_ = 0.01, kf_a_l_ = 0.03, kf_b_l_ = 0.01;  // v1.1 R(z) parameters (switch 2 feedback only)
    umap::GzCsv log_vel_nis_;         // switch 1: fine_vel_nis.csv.gz, opened only under legacy/velmeas
    umap::GzCsv log_dyntest_;         // switch B: fine_dyntest.csv.gz (one row per test), opened only under legacy/dyntest

    std::map<int, int> id_mapping_; // Maps tracker ID(global ID) to measurement ID(current frame ID)
    size_t global_tracker_id_;

    std::map<int, std::vector<geometry_msgs::PoseStamped>> tracker_paths_; // Store historical positions for each tracker
    const size_t max_path_length_ = 100; // Maximum number of historical positions to store
    std::set<int> last_tracker_ids_;

    void matchAndUpdate(const std::vector<rematchNode::ObstacleMeasureFeature>& curr_obstacles);

    // ── Re-match interface (rematch/enable, plan 2026-11-26): lost-track pool, re-link step, EMA feature, link map. Inert (rm_on_ false) by default. ──
    umap::rematch::Params rm_;
    bool rm_on_ = false;
    umap::rematch::LostPool<onboardDetector::ObstacleTracker> rm_pool_;   // dropped non-tentative fine tracks (never published)
    umap::rematch::LinkMap rm_links_;                                      // coarse id -> fine id of accepted re-links
    ros::Publisher relink_pub_;                                            // rematch/relink (TrackFeedbackArray)
    umap::GzCsv log_rm_cands_;                                             // rematch_cands.csv.gz
    std::ofstream log_rm_events_;                                          // relink_events.csv
    long rm_n_relink_ = 0;
    AppearanceCalib rm_calib_;                                             // LLR1 appearance table of the relink score (rematch/app_calib_file)
    std::string rm_app_calib_file_;
    /// Re-link step: candidates = unmatched latched entries + unlinked probation entries; targets = pool entries + unmatched live tracks silent for
    /// >= UNMATCHED_PUBLISH_TIMEOUT. Accepted pairs revive the target under its old fine id; `matched` gets the (tracker idx, candidate idx) pair of each.
    void rematchRelink(const std::vector<ObstacleMeasureFeature>& curr_obstacles, std::vector<std::pair<int, int>>& matched, double current_time);
    /// Feature update of a matched / revived tracker under rematch/enable: EMA with the clean-box rule (replaces the overwrite).
    void rematchFeature(onboardDetector::ObstacleTracker& tr, const ObstacleMeasureFeature& cand, const std::vector<float>& stored_before) const;
    /// Birth of a track: initWithFeature, then (switch B v2, init_vel present) the measured birth velocity and the same-frame velocity update.
    void birthTrack(onboardDetector::ObstacleTracker& tr, const ObstacleMeasureFeature& cand, double current_time);
    std::vector<Eigen::Vector3d> getNextKFrameState(const onboardDetector::ObstacleTracker& tracker, int K);
    /// Hungarian on the augmented (n+m)x(n+m) matrix; cost >= kInvalidCost marks a forbidden pair.
    std::vector<std::pair<int, int>> association(const Eigen::MatrixXd &cost_matrix);
    static constexpr double kInvalidCost = 1.0e4;
    /// legacy/cost: v1 cost matrix (posterior position, no predict) and v1 Munkres post-processing, verbatim.
    Eigen::MatrixXd getCostMatrixLegacy(std::vector<onboardDetector::ObstacleTracker>& trackers, const std::vector<ObstacleMeasureFeature>& measurements);
    std::vector<std::pair<int, int>> associationLegacy(Eigen::MatrixXd &cost_matrix);
    std::map<int, std::vector<int>> invalid_match_mapping_; // v1: (tracker idx -> invalid detection idx), legacy/cost only
    void publishVisualization();
    void publishTrackerDetails(double current_time);
    void publishTrackFeedback(const ros::Time& stamp);   ///< switch 2 (legacy/instsel)
    void logAssociation(double current_time);
    void publishStatistics(const umap::RematchStatistics& stats);

    Eigen::MatrixXd getCostMatrix(std::vector<onboardDetector::ObstacleTracker>& trackers, const std::vector<ObstacleMeasureFeature>& measurements);

    // ── Per-frame profiling timestamps (set inside obstacles2Tracker) ─────────
    using TimePoint = std::chrono::steady_clock::time_point;
    TimePoint tp_cb_start_;
    TimePoint tp_parse_done_;
    TimePoint tp_cost_done_;
    TimePoint tp_assoc_done_;
    TimePoint tp_update_done_;
    TimePoint tp_vis_done_;

    // Cached counts for statistics message
    int stat_num_detections_  = 0;
    int stat_num_trackers_    = 0;
    int stat_num_matched_     = 0;
    int stat_num_unmatched_   = 0;

    // Helper functions for visualization
    int findTrackerIndexById(int tracker_id) const;
    std::vector<geometry_msgs::Point> createBoundingBoxCorners(float width, float height, float depth) const;
    void addBoundingBoxEdges(visualization_msgs::Marker& marker, const std::vector<geometry_msgs::Point>& corners) const;
    double calculateAverageMovement(const std::vector<Eigen::Vector3d>& history) const;
    visualization_msgs::Marker createObstacleMarker(int tracker_id, int tracker_idx, int measurement_id, const ros::Time& timestamp) const;
    visualization_msgs::Marker createTextMarker(int tracker_id, int tracker_idx, const geometry_msgs::Point& position, const ros::Time& timestamp) const;
    void updateTrackerPath(int tracker_id, const geometry_msgs::Point& position, const std_msgs::Header& header);
    visualization_msgs::Marker createPathMarker(int tracker_id, const ros::Time& timestamp) const;
    void hsvToRgb(float h, float s, float v, float& r, float& g, float& b) const;
    void deleteRemovedTrackerMarkers(const std::set<int>& current_tracker_ids, visualization_msgs::MarkerArray& marker_array, visualization_msgs::MarkerArray& text_marker_array, visualization_msgs::MarkerArray& path_marker_array, const ros::Time& timestamp);
    void cleanupStalePaths();
};

