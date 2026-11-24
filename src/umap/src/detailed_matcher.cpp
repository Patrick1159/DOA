/// @file detailed_matcher.cpp
/// @brief Detailed (re-match) matching algorithm implementations — cost matrix (IoU+distance+CLIP similarity), Hungarian association, match-and-update, tracker details publishing

#include <umap/rematch.h>
#include <umap/match_utils.hpp>
#include <umap/outlier_gate.h>
#include <umap/legacy_flags.h>
#include <umap/dyntest.h>
#include <munkres/munkres.h>
#include <numeric>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>

constexpr double rematchNode::kInvalidCost;

// ───────────────────────────── appearance calibration ─────────────────────────────

bool rematchNode::AppearanceCalib::load(const std::string& path) {
    s.clear(); llr.clear(); loaded = false;
    std::ifstream in(path);
    if (!in) return false;
    std::string line;
    std::getline(in, line); // header "s,llr"
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        std::stringstream ss(line);
        std::string a, b;
        if (!std::getline(ss, a, ',') || !std::getline(ss, b, ',')) return false;
        try {
            const double sv = std::stod(a), lv = std::stod(b);
            if (!s.empty() && sv <= s.back()) return false; // s must be ascending
            s.push_back(sv);
            llr.push_back(lv);
        } catch (const std::exception&) {
            return false;
        }
    }
    loaded = !s.empty();
    return loaded;
}

double rematchNode::AppearanceCalib::lookup(double sim) const {
    if (sim <= s.front()) return llr.front();
    if (sim >= s.back()) return llr.back();
    const size_t k = std::upper_bound(s.begin(), s.end(), sim) - s.begin(); // s[k-1] <= sim < s[k]
    const double w = (sim - s[k - 1]) / (s[k] - s[k - 1]);
    return llr[k - 1] + w * (llr[k] - llr[k - 1]);
}

// ───────────────────────────── cost and association ─────────────────────────────

/// @brief Association cost c_ij = -(LLR_kin + LLR_app) for track i and observed candidate j.
///
/// The track is predicted to the candidate time on a copy; nu, S give the squared
/// Mahalanobis distance d2 and ln|S|. Pairs outside the chi2 gate, or whose total
/// LLR is not positive, get kInvalidCost (they stay unassigned). pair_info_ keeps
/// every pair inside the gate for the K6 log.
Eigen::MatrixXd rematchNode::getCostMatrix(std::vector<onboardDetector::ObstacleTracker> &trackers, const std::vector<ObstacleMeasureFeature> &measurements)
{
    const int n_trackers = trackers.size();
    const int m_detections = measurements.size();
    Eigen::MatrixXd cost_matrix = Eigen::MatrixXd::Constant(n_trackers, m_detections, kInvalidCost);
    pair_info_.clear();

    const double t = curr_obstacles_raw_.header.stamp.toSec(); // D6: all candidates share the message stamp
    const double ln_2pi_3 = 3.0 * std::log(2.0 * M_PI);

    for (int i = 0; i < n_trackers; ++i)
    {
        for (int j = 0; j < m_detections; ++j)
        {
            Eigen::Vector3d nu;
            Eigen::Matrix3d S;
            double d2, logdetS;
            if (!trackers[i].innovationAt(measurements[j].centroid_measurement, measurements[j].R, t, nu, S) ||
                !onboardDetector::ObstacleTracker::nis(nu, S, d2, logdetS) || !std::isfinite(d2))
                continue;
            if (d2 > rematch_params_.GATE_CHI2) continue;

            PairInfo p;
            p.track_idx = i;
            p.cand_idx = j;
            p.d2 = d2;
            p.logdetS = logdetS;
            p.llr_kin = -0.5 * d2 - 0.5 * (ln_2pi_3 + logdetS) - std::log(rematch_params_.BETA);

            // Cosine similarity of the stored track descriptor and the candidate descriptor
            const auto &feature1 = trackers[i].obcstacleClipFeatures;
            const auto &feature2 = measurements[j].feature;
            p.s = std::numeric_limits<double>::quiet_NaN();
            if (!feature1.empty() && feature1.size() == feature2.size()) {
                double dot = std::inner_product(feature1.begin(), feature1.end(), feature2.begin(), 0.0);
                double norm1 = std::sqrt(std::inner_product(feature1.begin(), feature1.end(), feature1.begin(), 0.0));
                double norm2 = std::sqrt(std::inner_product(feature2.begin(), feature2.end(), feature2.begin(), 0.0));
                if (norm1 > 1e-6 && norm2 > 1e-6) p.s = dot / (norm1 * norm2);
            } else {
                ROS_WARN_THROTTLE(1.0, "Feature dimension mismatch or empty: T[%d]=%zu, D[%d]=%zu",
                                  i, feature1.size(), j, feature2.size());
            }

            // Appearance LLR from the calibration, clipped (sparse tails would be over-confident)
            p.llr_app = 0.0;
            if (rematch_params_.USE_APPEARANCE && calib_.loaded && std::isfinite(p.s)) {
                p.llr_app = std::max(-rematch_params_.LLR_APP_CLIP,
                                     std::min(rematch_params_.LLR_APP_CLIP, calib_.lookup(p.s)));
            }

            const double total = p.llr_kin + p.llr_app;
            if (total > 0.0) cost_matrix(i, j) = -total;
            pair_info_.push_back(p);

            ROS_INFO_NAMED("Rematch", "Track %d <-> Cand %d: d2=%.2f llr_kin=%.2f s=%.3f llr_app=%.2f",
                           i, j, d2, p.llr_kin, p.s, p.llr_app);
        }
    }

    // ── Profiling: cost matrix computation done ───────────────────────────────
    tp_cost_done_ = std::chrono::steady_clock::now();

    return cost_matrix;
}


// findUnmatchedDetections / updateTrackerLifecycles moved to
// <umap/match_utils.hpp> for reuse between coarse and detailed match nodes.

/// @brief Hungarian association with a non-assignment cost of 0.
///
/// A pair is only worth assigning when its total LLR is positive (cost < 0), so
/// "unassigned" has cost 0. This is solved exactly as a square (n+m)x(n+m) problem:
///   [ C          diag(0)/BIG ]   rows 0..n-1   : tracks, then m candidate dummies
///   [ diag(0)/BIG    0       ]   cols 0..m-1   : candidates, then n track dummies
/// C holds the pair costs (kInvalidCost where forbidden); track i may take its own
/// dummy column m+i at cost 0, candidate j its own dummy row n+j at cost 0, and the
/// dummy-dummy block is 0. Every complete assignment uses exactly n+m cells, so
/// adding one constant to every entry (done below to make all entries non-negative,
/// which Munkres needs) does not change the optimum. munkres marks the assigned
/// cells with exactly 0 and every other cell with -1.
/// @return (tracker index, candidate index) pairs of the pairs actually assigned.
std::vector<std::pair<int, int>> rematchNode::association(const Eigen::MatrixXd &cost_matrix) {
    const int n = cost_matrix.rows(), m = cost_matrix.cols();
    if (n == 0 || m == 0) {
        tp_assoc_done_ = std::chrono::steady_clock::now();
        return {};
    }
    const int N = n + m;

    Eigen::MatrixXd aug = Eigen::MatrixXd::Constant(N, N, kInvalidCost);
    aug.topLeftCorner(n, m) = cost_matrix;
    for (int i = 0; i < n; ++i) aug(i, m + i) = 0.0;       // track i unassigned
    for (int j = 0; j < m; ++j) aug(n + j, j) = 0.0;       // candidate j unassigned
    aug.bottomRightCorner(m, n).setZero();

    const double shift = -std::min(0.0, aug.minCoeff());
    Matrix<double> munkres_matrix(N, N);
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j)
            munkres_matrix(i, j) = aug(i, j) + shift;

    Munkres<double> mk;
    mk.solve(munkres_matrix);

    std::vector<std::pair<int, int>> assignments;
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < m; ++j) {
            if (munkres_matrix(i, j) == 0 && cost_matrix(i, j) < kInvalidCost) {
                assignments.emplace_back(i, j);
            }
        }
    }

    // ── Profiling: Munkres association done ──────────────────────────────────
    tp_assoc_done_ = std::chrono::steady_clock::now();

    return assignments;
}



// ───────────────────────────── legacy/cost: v1 cost and association (verbatim) ─────────────────────────────

/// @brief v1 cost matrix (archive 2774b7f detailed_matcher.cpp getCostMatrix): on the tracker POSTERIOR position (no
/// predict to the candidate time), cost = w_a (1-cos) + w_o (1-IoU) + w_r dist inside the gates (cos > tau_s, dist < tau_r,
/// IoU > tau_o, tau_o < 0 disables the IoU gate), 999999 outside, and the invalid pairs recorded for the post-processing.
/// pair_info_ keeps every (track, candidate) pair for the K6 log: s = the cosine used (0 when the descriptors are not
/// comparable, as in v1), iou, dist, cost; the LLR columns (d2, logdetS, llr_kin, llr_app) are NaN.
Eigen::MatrixXd rematchNode::getCostMatrixLegacy(std::vector<onboardDetector::ObstacleTracker> &trackers, const std::vector<ObstacleMeasureFeature> &measurements)
{
    const int n_trackers = trackers.size();
    const int m_detections = measurements.size();
    invalid_match_mapping_.clear();
    pair_info_.clear();
    Eigen::MatrixXd cost_matrix(n_trackers, m_detections);
    const double nan = std::numeric_limits<double>::quiet_NaN();

    const double SIMILARITY_THRESHOLD = rematch_params_.SIMILARITY_THRESHOLD;
    const double SIMILARITY_WEIGHT = rematch_params_.SIMILARITY_WEIGHT;
    const double IOU_THRESHOLD = rematch_params_.IOU_THRESHOLD;
    const double IOU_WEIGHT = rematch_params_.IOU_WEIGHT;
    const double DISTANCE_THRESHOLD = rematch_params_.DISTANCE_THRESHOLD;
    const double DISTANCE_WEIGHT = rematch_params_.DISTANCE_WEIGHT;

    for (size_t i = 0; i < n_trackers; ++i)
    {
        for (size_t j = 0; j < m_detections; ++j)
        {
            Eigen::Vector3d center_box = trackers[i].getState().position;
            Eigen::Vector3d center_detection = measurements[j].centroid_measurement;
            Eigen::Vector3d size_tracker = trackers[i].box_dimensions;
            Eigen::Vector3d size_detection = measurements[j].dimension;

            double iou = umap::match_utils::computeIoU3D(center_box, size_tracker, center_detection, size_detection);
            double distance = (center_box - center_detection).norm();

            const auto &feature1 = trackers[i].obcstacleClipFeatures;
            const auto &feature2 = measurements[j].feature;

            double cosine_similarity = 0.0;
            if (!feature1.empty() && !feature2.empty() && feature1.size() == feature2.size()) {
                double dot_product = std::inner_product(feature1.begin(), feature1.end(), feature2.begin(), 0.0);
                double norm1 = std::sqrt(std::inner_product(feature1.begin(), feature1.end(), feature1.begin(), 0.0));
                double norm2 = std::sqrt(std::inner_product(feature2.begin(), feature2.end(), feature2.begin(), 0.0));
                if (norm1 > 1e-6 && norm2 > 1e-6) {
                    cosine_similarity = dot_product / (norm1 * norm2);
                }
            } else {
                ROS_WARN_THROTTLE(1.0, "Feature dimension mismatch or empty: T[%zu]=%zu, D[%zu]=%zu", i, feature1.size(), j, feature2.size());
            }

            bool iou_valid = iou > IOU_THRESHOLD;
            bool distance_valid = distance < DISTANCE_THRESHOLD;
            if (IOU_THRESHOLD < 0.0) // disable iou check
                iou_valid = true;
            bool feature_match = cosine_similarity > SIMILARITY_THRESHOLD;

            if (!feature_match || !iou_valid || !distance_valid) {
                cost_matrix(i, j) = 999999.0;
                invalid_match_mapping_[i].push_back(j); // invalid (tracker idx, detection idx)
            } else {
                double iou_cost = 1.0 - iou;
                double similarity_cost = 1.0 - cosine_similarity;
                double distance_cost = distance;
                cost_matrix(i, j) = SIMILARITY_WEIGHT * similarity_cost
                                  + IOU_WEIGHT * iou_cost
                                  + DISTANCE_WEIGHT * distance_cost;
            }

            PairInfo p;
            p.track_idx = i;
            p.cand_idx = j;
            p.d2 = nan; p.logdetS = nan; p.llr_kin = nan; p.llr_app = nan;
            p.s = cosine_similarity;
            p.iou = iou;
            p.dist = distance;
            p.cost = cost_matrix(i, j);
            pair_info_.push_back(p);
        }
    }

    tp_cost_done_ = std::chrono::steady_clock::now();
    return cost_matrix;
}

/// @brief v1 association (archive detailed_matcher.cpp association): plain Munkres on the n x m cost matrix, a 1x1 special
/// case (cost > 1 -> no match), invalid pairs overwritten with -1 after the solve, assignments = cells equal to 0.
std::vector<std::pair<int, int>> rematchNode::associationLegacy(Eigen::MatrixXd &cost_matrix) {
    if (cost_matrix.rows() == 0 || cost_matrix.cols() == 0)
        return {};

    if (cost_matrix.rows() == 1 && cost_matrix.cols() == 1 && cost_matrix(0, 0) > 1) {
        ROS_ERROR("1 tracker: No match! Cost matrix is too large.");
        return {};
    }

    Matrix<double> munkres_matrix(cost_matrix.rows(), cost_matrix.cols());
    for (size_t i = 0; i < cost_matrix.rows(); ++i)
        for (size_t j = 0; j < cost_matrix.cols(); ++j)
            munkres_matrix(i, j) = cost_matrix(i, j);

    Munkres<double> m;
    m.solve(munkres_matrix);

    Eigen::MatrixXd result_matrix(cost_matrix.rows(), cost_matrix.cols());
    for (size_t i = 0; i < cost_matrix.rows(); ++i)
        for (size_t j = 0; j < cost_matrix.cols(); ++j)
            result_matrix(i, j) = munkres_matrix(i, j);

    for (const auto& invalid_match : invalid_match_mapping_) {
        int tracker_idx = invalid_match.first;
        for (int detection_idx : invalid_match.second) {
            result_matrix(tracker_idx, detection_idx) = -1.00; // Mark as invalid
        }
    }

    std::vector<std::pair<int, int>> assignments;
    for(size_t i = 0; i < result_matrix.rows(); ++i) { // row index = tracker index
        for(size_t j = 0; j < result_matrix.cols(); ++j) { // column index = detection index
            if(result_matrix(i,j) == 0) {
                assignments.emplace_back(i, j);
            }
        }
    }

    tp_assoc_done_ = std::chrono::steady_clock::now();
    return assignments;
}

/// @brief Birth of a track from detection `cand`. Without init_vel (every flag-off run, and every entry that carries none) this is exactly initWithFeature as
/// before: KF velocity 0 and P_vv = 1.0 I (ObstacleTracker.cpp initializeKalmanFilter lines 71-73: P0 = 1.0 I(6) with the position block replaced by R0;
/// initWithFeature then leaves the velocity state at its zero initial value and the first update seeds it by finite difference, filterUpdate lines 197-210).
/// Switch B v2: an entry born from a latched coarse track carries the reading that triggered the latch: v = init_vel, P_vv = init_vel_cov (= the reading's
/// covariance R_v), and the finite-difference warm start is suppressed (it would overwrite v). If the entry also carries a same-frame switch-1 reading
/// (vel_n > 0), the normal velocity update follows the birth; the state is at the measurement time, so no predict is involved.
void rematchNode::birthTrack(onboardDetector::ObstacleTracker& tr, const ObstacleMeasureFeature& cand, double current_time) {
    if (!(umap::legacy::flags().dyntestCoarse() && cand.has_init_vel)) return;
    if (!tr.initVelocity(cand.init_vel, cand.init_vel_cov)) return;
    tr.birth_vel_src = 1;
    if (umap::legacy::flags().velmeas && cand.vel_n > 0) {
        double vd2 = 0.0, vlogdet = 0.0;
        const Eigen::Matrix3d &Rvl = cand.vel_cov;
        const double pv0 = tr.getCovariance(3, 3), pv1 = tr.getCovariance(4, 4), pv2 = tr.getCovariance(5, 5);
        if (tr.velocityUpdate(cand.vel, cand.vel_cov, vd2, vlogdet)) {
            log_vel_nis_.row("%.6f,%d,%.6g,%d,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g\n", current_time, tr.track_id, vd2, cand.vel_n, pv0, pv1, pv2, Rvl(0, 0), Rvl(1, 1), Rvl(2, 2));
        }
    }
}

/// @brief 主匹配函数Match and update trackers with new measurements.
/// @param curr_obstacles Vector of current obstacles
void rematchNode::matchAndUpdate(const std::vector<rematchNode::ObstacleMeasureFeature> &curr_obstacles)
{
    // Preserve the source measurement timestamp through the asynchronous
    // appearance path; wall-clock completion time is not a measurement time.
    const double current_time = curr_obstacles_raw_.header.stamp.toSec();
    id_mapping_.clear();

    // 0. 若tracker列表为空，则直接将观测的obstacles转为tracker加入
    if (trackers_.empty()) {
        for (size_t i = 0; i < curr_obstacles.size(); i++) {
            onboardDetector::ObstacleTracker new_tracker(rematch_params_.KF_Q_XY, rematch_params_.KF_Q_Z, grav_.G());
            new_tracker.initWithFeature(curr_obstacles[i].centroid_measurement, curr_obstacles[i].dimension, curr_obstacles[i].feature, current_time, global_tracker_id_, curr_obstacles[i].R);
            birthTrack(new_tracker, curr_obstacles[i], current_time);   // switch B v2: measured birth velocity (no-op without init_vel)
            // Do not immediately update with the same measurement/timestamp:
            // velocity warm-start needs two distinct observations.
            new_tracker.last_confidence = curr_obstacles[i].confidence;
            umap::outlier::beginConfirmation(new_tracker, rematch_params_.CONFIRM_M); // tentative until M hits in N frames
            
            trackers_.push_back(new_tracker);

            id_mapping_[global_tracker_id_] = i;
            ROS_DEBUG_NAMED("rematch", "current tracker id is : %ld ", global_tracker_id_);
            global_tracker_id_++;
        }
        return;
    }

    // 1. 计算cost
    const bool legacy_cost = umap::legacy::flags().cost;
    Eigen::MatrixXd cost_matrix = legacy_cost ? getCostMatrixLegacy(trackers_, curr_obstacles) : getCostMatrix(trackers_, curr_obstacles);

    // 2. 执行匈牙利算法
    auto matched_pairs = legacy_cost ? associationLegacy(cost_matrix) : association(cost_matrix);
    for (const auto &match : matched_pairs) {
        for (auto &p : pair_info_) {
            if (p.track_idx == match.first && p.cand_idx == match.second) p.assigned = true;
        }
    }
    logAssociation(current_time);
    // ROS_ERROR("Matched Pairs:");
    // for (const auto& match : matched_pairs) {
    //     ROS_INFO("Tracker idx %d matched with Detection idx %d", match.first, match.second);
    // }
    // ROS_INFO("Current measurement num: %ld", curr_obstacles.size());

    // 3. 更新匹配的tracker
    for (const auto &match : matched_pairs) {
        int tracker_idx = match.first;
        int measurement_idx = match.second;

        if (tracker_idx < trackers_.size() && measurement_idx < curr_obstacles.size()) {
            trackers_[tracker_idx].updateWithFeature(curr_obstacles[measurement_idx].centroid_measurement, curr_obstacles[measurement_idx].dimension, curr_obstacles[measurement_idx].R, curr_obstacles[measurement_idx].feature, current_time);
            const auto &st = trackers_[tracker_idx].getLastUpdateStat();
            if (st.valid) {
                log_nis_.row("%.6f,%d,%.6f,%.6f,%.6f\n", current_time, trackers_[tracker_idx].track_id,
                             st.t_since_update, st.d2, st.logdetS);
            }
            // switch 1 (legacy/velmeas): velocity measurement of this detection, sequential update after the position update
            if (umap::legacy::flags().velmeas && curr_obstacles[measurement_idx].vel_n > 0) {
                double vd2 = 0.0, vlogdet = 0.0;
                // logging only (no filter change): diag P_vv before the velocity update (= after the position update) and diag R_v
                const auto &Tk = trackers_[tracker_idx];
                const double pv0 = Tk.getCovariance(3, 3), pv1 = Tk.getCovariance(4, 4), pv2 = Tk.getCovariance(5, 5);
                const Eigen::Matrix3d &Rvl = curr_obstacles[measurement_idx].vel_cov;
                if (trackers_[tracker_idx].velocityUpdate(curr_obstacles[measurement_idx].vel, curr_obstacles[measurement_idx].vel_cov, vd2, vlogdet)) {
                    log_vel_nis_.row("%.6f,%d,%.6g,%d,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g\n", current_time, trackers_[tracker_idx].track_id, vd2,
                                     curr_obstacles[measurement_idx].vel_n, pv0, pv1, pv2, Rvl(0, 0), Rvl(1, 1), Rvl(2, 2));
                }
            }
            // switch B (legacy/dyntest): significance test on the velocity measurement of this detection, "most recent test" rule or, with dyntest/rule=latch, the latch rule
            if (umap::legacy::flags().dyntestFine()) {   // superseded fine-stage build; the coarse-stage latch (stage coarse) has no fine-stage test
                const auto &cm = curr_obstacles[measurement_idx];
                const auto o = umap::dyntest::applyTest(trackers_[tracker_idx], cm.vel_n > 0, cm.vel, cm.vel_cov, umap::dyntest::kChi2_3_99,
                                                          umap::legacy::flags().dyntest_latch ? umap::dyntest::Latch : umap::dyntest::Recent);
                if (o.tested) {
                    log_dyntest_.row("%.6f,%d,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%d,%d,%d\n", current_time, trackers_[tracker_idx].track_id, o.T,
                                     cm.vel.x(), cm.vel.y(), cm.vel.z(), cm.vel_cov(0, 0), cm.vel_cov(1, 1), cm.vel_cov(2, 2), cm.vel_n, o.before, o.after);
                }
            }
            trackers_[tracker_idx].was_dimension_expanded = false; // Reset flag when getting new measurements
            trackers_[tracker_idx].last_confidence = curr_obstacles[measurement_idx].confidence;
            ROS_DEBUG_NAMED("rematch", "Updating tracker %d with boxSize %f\t%f\t%f", tracker_idx, trackers_[tracker_idx].box_dimensions.x(), trackers_[tracker_idx].box_dimensions.y(), trackers_[tracker_idx].box_dimensions.z()); 
            // id_mapping_[tracker_idx] = measurement_idx;
            int tracker_id = trackers_[tracker_idx].track_id;
            id_mapping_[tracker_id] = measurement_idx;
        }else{
            ROS_ERROR("Tracker %d or measurement %d out of bounds", tracker_idx, measurement_idx);
        }
    }

    // 4. 处理未匹配的检测: 将其作为new_tracker加入
    const size_t n_old_trackers = trackers_.size(); // tracks that existed before this message's births
    // 4.1. 找到未匹配的detections
    std::vector<int> unmatched = umap::match_utils::findUnmatchedDetections(matched_pairs, curr_obstacles.size());
    // 4.2. 创建new_tracker并加入
    for (int idx : unmatched) {
        ROS_INFO_STREAM("Creating new tracker for unmatched detection " << idx);
        onboardDetector::ObstacleTracker new_tracker(rematch_params_.KF_Q_XY, rematch_params_.KF_Q_Z, grav_.G());

        new_tracker.initWithFeature(curr_obstacles[idx].centroid_measurement, curr_obstacles[idx].dimension, curr_obstacles[idx].feature, current_time, global_tracker_id_, curr_obstacles[idx].R);
        birthTrack(new_tracker, curr_obstacles[idx], current_time);   // switch B v2: measured birth velocity (no-op without init_vel)
        // Do not immediately update with the same measurement/timestamp:
        // velocity warm-start needs two distinct observations.
        new_tracker.last_confidence = curr_obstacles[idx].confidence;
        umap::outlier::beginConfirmation(new_tracker, rematch_params_.CONFIRM_M); // tentative until M hits in N frames
        trackers_.push_back(new_tracker);
        
        id_mapping_[global_tracker_id_] = idx;
        ROS_INFO_STREAM("\033[1;32m[Detailed] Created new tracker with ID : " << global_tracker_id_ << "\033[0m");
        global_tracker_id_++;
        
    }

    ROS_DEBUG_NAMED("rematch", "[Match & Update] Current ID Mapping:");
    for (const auto &mapping : id_mapping_)
        ROS_DEBUG_NAMED("rematch", "  Tracker ID %d -> Measurement ID %d", mapping.first, mapping.second);

    // 5. 打印dynamic tracker数据(history pos, vel) — DEBUG only.
    // The "future positions" computed via getNextKFrameState are NOT consumed
    // downstream (TrackerDetail.msg has no future_positions field, MPC does
    // its own constant-velocity extrapolation). Keep the print as a debug
    // aid but stop spamming INFO every frame.
    ROS_DEBUG_NAMED("rematch", "========== Dynamic Trackers Analysis ==========");
    ROS_DEBUG_NAMED("rematch", "Total active trackers: %zu", trackers_.size());

    for (size_t i = 0; i < trackers_.size(); ++i) {
        const auto& tracker = trackers_[i];
        auto state = tracker.getState();

        ROS_DEBUG_NAMED("rematch", "--- Tracker ID: %d ---", tracker.track_id);
        ROS_DEBUG_NAMED("rematch", "  Current Position: [%.3f, %.3f, %.3f]",
                 state.position.x(), state.position.y(), state.position.z());
        ROS_DEBUG_NAMED("rematch", "  Current Velocity: [%.3f, %.3f, %.3f] (magnitude: %.3f m/s)",
                 state.velocity.x(), state.velocity.y(), state.velocity.z(),
                 state.velocity.norm());
        ROS_DEBUG_NAMED("rematch", "  Box Dimensions: [%.3f, %.3f, %.3f]",
                 tracker.box_dimensions.x(), tracker.box_dimensions.y(), tracker.box_dimensions.z());
        ROS_DEBUG_NAMED("rematch", "  Last Update Time: %.3f", tracker.getLastUpdateTime());
        ROS_DEBUG_NAMED("rematch", "  Age: %.3f seconds", current_time - tracker.getLastUpdateTime());

        // Print predicted future positions (constant-velocity, KF state-based).
        // Currently only used for debug visibility; not exported to downstream.
        auto future_positions = getNextKFrameState(tracker, 5);
        ROS_DEBUG_NAMED("rematch", "  Predicted next 5 positions:");
        for (size_t k = 0; k < future_positions.size(); ++k) {
            ROS_DEBUG_NAMED("rematch", "    Frame +%zu: [%.3f, %.3f, %.3f]", k+1,
                     future_positions[k].x(), future_positions[k].y(), future_positions[k].z());
        }
        ROS_DEBUG_NAMED("rematch", "  --------------------------------");
    }
    ROS_DEBUG_NAMED("rematch", "===============================================");

    // 6. Predict for unmatched dynamic trackers so their KF state is up-to-date
    if (!trackers_.empty()) {
        std::vector<bool> is_tracker_matched(trackers_.size(), false);
        for (const auto& match : matched_pairs) {
            if (match.first >= 0 && match.first < static_cast<int>(trackers_.size())) {
                is_tracker_matched[match.first] = true;
            }
        }
        for (size_t i = 0; i < trackers_.size(); ++i) {
            if (is_tracker_matched[i]) continue;
            // Only continue prediction/publishing for trackers that haven't timed out
            double time_since_update = current_time - trackers_[i].getLastUpdateTime();
            if (time_since_update <= rematch_params_.UNMATCHED_PUBLISH_TIMEOUT) {
                // Use dimension expansion prediction for dynamic trackers
                trackers_[i].predictOnlyWithDimensionExpansion(current_time, rematch_params_.EXPANSION_RATE);
                trackers_[i].was_dimension_expanded = true; // Mark as dimension expanded
                
                ROS_DEBUG_NAMED("Detailed rematch", "[Dimension Expansion] Tracker ID %d: time_since_update=%.3fs, dimensions=[%.3f, %.3f, %.3f]", 
                               trackers_[i].track_id, time_since_update, 
                               trackers_[i].box_dimensions.x(), trackers_[i].box_dimensions.y(), trackers_[i].box_dimensions.z());
            }
        }
    }

    // 6b. M-of-N confirmation: advance the tentative tracks that existed before this message (hit = assigned
    // a measurement now); confirm at M hits, delete at N frames with fewer than M. Deleted tracks are erased here,
    // so it runs after step 6, which uses the association indices.
    std::vector<bool> hit_flags(trackers_.size(), false);
    for (const auto &match : matched_pairs)
        if (match.first >= 0 && match.first < static_cast<int>(hit_flags.size())) hit_flags[match.first] = true;
    umap::outlier::advanceTentative(trackers_, hit_flags, n_old_trackers, rematch_params_.CONFIRM_M, rematch_params_.CONFIRM_N,
        [&](const onboardDetector::ObstacleTracker &tr, umap::outlier::ConfirmEvent ev, int frames, int hits) {
            log_confirm_.row("%.6f,%d,%s,%d,%d\n", current_time, tr.track_id,
                             ev == umap::outlier::ConfirmEvent::Confirmed ? "confirmed" : "deleted", frames, hits);
            ROS_INFO("[Rematch] track %d %s (frames=%d hits=%d, M=%d N=%d)", tr.track_id,
                     ev == umap::outlier::ConfirmEvent::Confirmed ? "CONFIRMED" : "DELETED (tentative)", frames, hits,
                     rematch_params_.CONFIRM_M, rematch_params_.CONFIRM_N);
        });

    // 7. 更新tracker的生命周期
    umap::match_utils::removeStaleTrackers(
        trackers_, current_time, rematch_params_.MAX_TRACKER_AGE,
        [](int /*dead_id*/) { /* detailed node has no per-tracker caches to prune */ });

    // ── Profiling: matchAndUpdate done ────────────────────────────────────────
    tp_update_done_ = std::chrono::steady_clock::now();
    stat_num_matched_   = static_cast<int>(matched_pairs.size());
    stat_num_unmatched_ = static_cast<int>(unmatched.size());
}

/// @brief K6: one row per (track, candidate) pair inside the gate, after the assignment is known.
void rematchNode::logAssociation(double current_time) {
    for (const auto &p : pair_info_) {
        const auto &tr = trackers_[p.track_idx];
        const auto &c = curr_cands_[p.cand_idx];
        log_assoc_.row("%.6f,%d,%d,%d,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%d,%.6f,%.6f,%.6f\n", current_time, tr.track_id, c.raw_idx, c.box_id,
                       current_time - tr.getLastUpdateTime(), p.d2, p.logdetS, p.llr_kin, p.s, p.llr_app, p.assigned ? 1 : 0,
                       p.iou, p.dist, p.cost);
    }
}

std::vector<Eigen::Vector3d> rematchNode::getNextKFrameState(const onboardDetector::ObstacleTracker& tracker, int K) {
    std::vector<Eigen::Vector3d> future_states;
    Eigen::Vector3d current_position = tracker.getState().position;
    Eigen::Vector3d current_velocity = tracker.getState().velocity;

    for (int k = 1; k <= K; ++k) {
        Eigen::Vector3d future_position = current_position + current_velocity * static_cast<double>(k);
        future_states.push_back(future_position);
    }
    return future_states;
}

/// @brief Publish tracker details for logging and analysis
/// @param current_time Current timestamp
void rematchNode::publishTrackerDetails(double current_time) {
    umap::TrackerDetailArray tracker_details_msg;
    
    // Set header
    tracker_details_msg.header.stamp = ros::Time(current_time);
    tracker_details_msg.header.frame_id = rematch_params_.REMATCH_OUTPUT_FRAME;
    
    // Populate tracker data: confirmed tracks only (a tentative track has not yet had M hits in N frames)
    const bool dyntest_on = umap::legacy::flags().dyntestFine();   // fine-stage export filter: superseded build only (v2 coarse: everything the fine stage gets is dynamic)
    const bool birth_col = umap::legacy::flags().dyntestCoarse();
    for (const size_t ti : umap::outlier::publishedIndices(trackers_)) {
        const auto& tracker = trackers_[ti];
        if (!umap::dyntest::exported(tracker, dyntest_on)) continue;   // switch B: only dynamic tracks leave the fine stage
        auto state = tracker.getState();
        
        umap::TrackerDetail detail;
        detail.tracker_id = tracker.track_id;
        
        detail.position.x = state.position.x();
        detail.position.y = state.position.y();
        detail.position.z = state.position.z();
        
        detail.velocity.x = state.velocity.x();
        detail.velocity.y = state.velocity.y();
        detail.velocity.z = state.velocity.z();
        
        detail.box_dimensions.x = tracker.box_dimensions.x();
        detail.box_dimensions.y = tracker.box_dimensions.y();
        detail.box_dimensions.z = tracker.box_dimensions.z();
        
        detail.last_update_time = tracker.getLastUpdateTime();
        detail.age = current_time - tracker.getLastUpdateTime();
        detail.confidence = tracker.last_confidence;

        // KF covariance diagonal — used by MPC to inflate the swept-capsule
        // radius along the prediction horizon. Cross terms ~= 0 in the CV
        // KF used here (see TrackerDetail.msg for justification).
        detail.sigma2_xx    = static_cast<float>(tracker.getCovariance(0, 0));
        detail.sigma2_yy    = static_cast<float>(tracker.getCovariance(1, 1));
        detail.sigma2_vxvx  = static_cast<float>(tracker.getCovariance(3, 3));
        detail.sigma2_vyvy  = static_cast<float>(tracker.getCovariance(4, 4));

        tracker_details_msg.trackers.push_back(detail);
    }
    for (const auto& tracker : trackers_) {
        const auto state = tracker.getState();
        const bool updated = std::fabs(tracker.getLastUpdateTime() - current_time) < 1e-9;
        // switch B columns (appended): dyn_state (flag off: 1, every row counts as dynamic), T_last (NaN: never tested), published = this row left
        // the fine stage in /rematch/tracker_details (confirmed, and dynamic under legacy/dyntest)
        const int dyn_log = dyntest_on ? tracker.dyn_state : 1;
        const int published = (!tracker.tentative && umap::dyntest::exported(tracker, dyntest_on)) ? 1 : 0;
        log_tracks_.row(birth_col ? "%.6f,%d,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6f,%d,%.6g,%.6g,%.6g,%d,%.2f,%d,%.6g,%d,%d\n"
                                  : "%.6f,%d,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6f,%d,%.6g,%.6g,%.6g,%d,%.2f,%d,%.6g,%d\n",
                        current_time, tracker.track_id,
                        state.position.x(), state.position.y(), state.position.z(),
                        state.velocity.x(), state.velocity.y(), state.velocity.z(),
                        tracker.getCovariance(0, 0), tracker.getCovariance(1, 1), tracker.getCovariance(2, 2),
                        tracker.getCovariance(3, 3), tracker.getCovariance(4, 4), tracker.getCovariance(5, 5),
                        current_time - tracker.getLastUpdateTime(), updated ? 1 : 0,
                        tracker.getCovariance(3, 4), tracker.getCovariance(3, 5), tracker.getCovariance(4, 5), tracker.tentative ? 1 : 0,
                        static_cast<double>(tracker.last_confidence), dyn_log, tracker.dyn_T_last, published, tracker.birth_vel_src);   // the last argument is ignored by the flag-off format
    }
    ROS_DEBUG_NAMED("rematch", "Publishing tracker details with %zu entries", tracker_details_msg.trackers.size());
    tracker_details_pub_.publish(tracker_details_msg);
}

/// @brief Publish per-frame profiling statistics to /rematch_statistics
/// @param stats Fully populated RematchStatistics message
void rematchNode::publishStatistics(const umap::RematchStatistics& stats)
{
    statistics_pub_.publish(stats);
    ROS_DEBUG("[Rematch profiler] total=%.2f ms  parse=%.2f  cost=%.2f  assoc=%.2f  update=%.2f  vis=%.2f  det=%.2f",
              stats.t_total_ms, stats.t_parse_ms, stats.t_cost_matrix_ms,
              stats.t_association_ms, stats.t_update_ms,
              stats.t_publish_vis_ms, stats.t_publish_det_ms);
}

/// @brief switch 2 (legacy/instsel): publish every confirmed track (post-update state, covariance, state time, stored descriptor)
/// for masktrack_node's track-guided instance selection. header.stamp = the fine frame's stamp.
void rematchNode::publishTrackFeedback(const ros::Time& stamp) {
    umap::TrackFeedbackArray msg;
    msg.header.stamp = stamp;
    msg.header.frame_id = rematch_params_.REMATCH_OUTPUT_FRAME;
    msg.legacy_R = umap::legacy::flags().R;
    msg.a_d = static_cast<float>(kf_a_d_);
    msg.b_d = static_cast<float>(kf_b_d_);
    msg.a_l = static_cast<float>(kf_a_l_);
    msg.b_l = static_cast<float>(kf_b_l_);
    for (const size_t ti : umap::outlier::publishedIndices(trackers_)) {
        const auto& tr = trackers_[ti];
        if (!tr.isInitialized()) continue;
        const auto st = tr.getState();
        umap::TrackFeedback f;
        f.id = tr.track_id;
        f.state_time = tr.getStateTime();
        f.x[0] = st.position.x(); f.x[1] = st.position.y(); f.x[2] = st.position.z();
        f.x[3] = st.velocity.x(); f.x[4] = st.velocity.y(); f.x[5] = st.velocity.z();
        for (int r = 0; r < 6; ++r)
            for (int c = 0; c < 6; ++c) f.P[6 * r + c] = tr.getCovariance(r, c);
        f.feat = tr.obcstacleClipFeatures;
        msg.tracks.push_back(f);
    }
    track_feedback_pub_.publish(msg);
}
