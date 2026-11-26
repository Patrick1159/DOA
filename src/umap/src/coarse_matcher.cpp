/// @file coarse_matcher.cpp
/// @brief Coarse matching algorithm implementations — cost matrix, Hungarian association, match-and-update, dynamic classification

#include <umap/coarse_match.h>
#include <umap/match_utils.hpp>
#include <umap/utils.h>
#include <munkres/munkres.h>
#include <umap/outlier_gate.h>
#include <umap/external_ids.h>

/// @brief Check if the tracker is dynamic.
/// @param tracker: ObstacleTracker object
bool trackerNode::isDynamicTracker(onboardDetector::ObstacleTracker& tracker) const {
    auto state = tracker.getState();
    double velocity = state.velocity.norm();
    double avg_movement = 0.0;

    // 1. Average movement over history
    if (!tracker.history_pos.empty()) {
        for (const auto& pos : tracker.history_pos) {
            avg_movement += pos.norm();
        }
        avg_movement /= tracker.history_pos.size();
    }

    // 2. Check sustained velocity over n frames
    const double SUSTAINED_SPEED_THRESHOLD = params_.SUSTAINED_VELOCITY_THRESHOLD;
    const int MIN_CONSECUTIVE_FRAMES = params_.SUSTAINED_VELOCITY_COUNT;
    bool is_velocity_sustained = false;

    if (tracker.history_vel.size() >= MIN_CONSECUTIVE_FRAMES) {
        int consecutive_count = 0;
        for (size_t i = tracker.history_vel.size() - MIN_CONSECUTIVE_FRAMES; i < tracker.history_vel.size(); ++i) {
            double vel_norm = tracker.history_vel[i].norm();
            if (vel_norm > SUSTAINED_SPEED_THRESHOLD) {
                consecutive_count++;
            } else {
                consecutive_count = 0;
            }
        }
        is_velocity_sustained = (consecutive_count >= MIN_CONSECUTIVE_FRAMES);
    }

    // 综合判断动态性
    bool isDynamic = (velocity >= params_.DYNAMIC_VELOCITY_THRESHOLD) &&
                     (velocity <= params_.DYNAMIC_VELOCITY_MAX) &&
                     (avg_movement >= params_.AVERAGE_DEPLACEMENT_THRESHOLD) &&
                     (is_velocity_sustained); // 加入持续性检查

    // Append the new dynamic status to the history
    tracker.isDynamicHistory.push_back(isDynamic);

    // Queue: Ensure the history size does not exceed the limit
    const size_t STATUS_HISTORY_SIZE = params_.STATUS_HISTORY_SIZE; // 10
    if (tracker.isDynamicHistory.size() > STATUS_HISTORY_SIZE) {
        tracker.isDynamicHistory.erase(tracker.isDynamicHistory.begin());
    }



    // TODO: 上面下面看下哪个好
    // 1. 根据最后n帧是否连续来判断
    // Check the last few frames for consistent dynamic status
    int consecutive_dynamic_count = 0;
    int consecutive_static_count = 0;

    for (size_t i = tracker.isDynamicHistory.size() - std::min(tracker.isDynamicHistory.size(), static_cast<size_t>(params_.MIN_CONSECUTIVE_FRAMES_FOR_STATUS_CHANGE)); 
         i < tracker.isDynamicHistory.size(); ++i) {
        if (tracker.isDynamicHistory[i]) {
            consecutive_dynamic_count++;
            consecutive_static_count = 0; // Reset static count
        } else {
            consecutive_static_count++;
            consecutive_dynamic_count = 0; // Reset dynamic count
        }

        // If either dynamic or static status is consistent for the required number of frames, finalize it
        if (consecutive_dynamic_count >= params_.MIN_CONSECUTIVE_FRAMES_FOR_STATUS_CHANGE) {
            tracker.isDynamic = true;
            break;
        } else if (consecutive_static_count >= params_.MIN_CONSECUTIVE_FRAMES_FOR_STATUS_CHANGE) {
            tracker.isDynamic = false;
            break;
        }
    }
    // Logging for debugging
    // ROS_INFO("[Tracker] ID: %d - Velocity: %.2f m/s, Avg Movement: %.2f, Sustained: %d, isDynamic: %d",
    //          tracker.track_id, velocity, avg_movement, is_velocity_sustained, isDynamic);

    // for (size_t i = 0; i < tracker.isDynamicHistory.size(); ++i) {
    //     ROS_INFO("[Tracker] isDynamicHistory[%zu]: %s", i, tracker.isDynamicHistory[i] ? "true" : "false");
    // }
    // // Output velocity history for the tracker
    // ROS_INFO("[Tracker] Velocity History for Tracker ID: %d", tracker.track_id);
    // for (size_t i = 0; i < tracker.history_vel.size(); ++i) {
    //     ROS_INFO("[Tracker] history_vel[%zu]: [%.2f, %.2f, %.2f] (norm: %.2f)", 
    //              i, 
    //              tracker.history_vel[i].x(), tracker.history_vel[i].y(), tracker.history_vel[i].z(),
    //              tracker.history_vel[i].norm());
    // }
    
    return isDynamic;
}

/// @brief Get Munkres cost matrix between trackers and measurements.
/// @param trackers
/// @param measurements
Eigen::MatrixXd trackerNode::getCost_matrix(std::vector<onboardDetector::ObstacleTracker>& trackers,
        const std::vector<Eigen::Vector3d>& measurements, const std::vector<Eigen::Vector3d>& bbox_sizes,
        const double iou_threshold, const double dist_threshold,
        const double iou_weight, const double dist_weight) {
    int n_trackers = trackers.size();
    int m_detections = measurements.size();
    int n_bbox_sizes = bbox_sizes.size();
    invalid_match_mapping_.clear(); // Clear previous invalid matches
    Eigen::MatrixXd cost_matrix(n_trackers, m_detections);

    if (n_bbox_sizes == m_detections) {
        // Print measurements information
        ROS_DEBUG_NAMED("Coarse tracker", "=== Current Measurements ===");
        for (int j = 0; j < m_detections; ++j) {
            ROS_DEBUG_NAMED("Coarse tracker", "Detection[%d] position: (%.3f, %.3f, %.3f) size(WHT): (%.3f, %.3f, %.3f)",
                j,
                measurements[j].x(), measurements[j].y(), measurements[j].z(),
                bbox_sizes[j].x(), bbox_sizes[j].y(), bbox_sizes[j].z());
        }

        // Print tracker information
        ROS_DEBUG_NAMED("Coarse tracker", "=== Current Trackers ===");
        for (int i = 0; i < n_trackers; ++i) {
            auto state = trackers[i].getState();
            ROS_DEBUG_NAMED("Coarse tracker", "Tracker[%d] position: (%.3f, %.3f, %.3f) velocity: (%.3f, %.3f, %.3f)",
                i,
                state.position.x(), state.position.y(), state.position.z(),
                state.velocity.x(), state.velocity.y(), state.velocity.z());
            ROS_DEBUG_NAMED("Coarse tracker", "Tracker[%d] dimensions: (%.3f, %.3f, %.3f)", 
                i, 
                trackers[i].box_dimensions.x(), trackers[i].box_dimensions.y(), trackers[i].box_dimensions.z());
        }

        // 1. Calculate costs
        ROS_DEBUG_NAMED("Coarse tracker", "=== Cost Matrix [%d x %d] ===", n_trackers, m_detections);

        for (int i = 0; i < n_trackers; ++i) {
            for (int j = 0; j < m_detections; ++j) {
                Eigen::Vector3d center_of_tracker = trackers[i].getState().position;
                Eigen::Vector3d center_of_detection = measurements[j];
                Eigen::Vector3d size_tracker = trackers[i].box_dimensions;
                Eigen::Vector3d size_detection = bbox_sizes[j];
                
                // 1. IoU cost (volumetric IoU between tracker and detection AABBs)
                double iou = umap::match_utils::computeIoU3D(
                    center_of_tracker, size_tracker,
                    center_of_detection, size_detection);
                double iou_cost = 1.0 - iou;
                
                // 2. Distance cost (Euclidean)
                double distance = (center_of_tracker - center_of_detection).norm();
                
                if (iou < iou_threshold) {
                    iou_cost = 999999.0;
                    invalid_match_mapping_[i].push_back(j); // 记录无效匹配(tracker_idx, detection_idx)
                    // ROS_INFO("[Coarse tracker] Invalid match: T[%d] vs D[%d] - IoU: %.3f < threshold: %.3f", i, j, iou, iou_threshold);
                }else if (distance > dist_threshold) {
                    iou_cost = 999999.0;
                    invalid_match_mapping_[i].push_back(j);
                    // ROS_INFO("[Coarse tracker] Invalid match: T[%d] vs D[%d] - Distance: %.3f > threshold: %.3f", i, j, distance, dist_threshold);
                }

                cost_matrix(i, j) = iou_weight * iou_cost + dist_weight * distance;

                // ROS_INFO("[Coarse tracker] T[%d] vs D[%d]: dist=%.3f cost=%.3f iou=%.3f", 
                //     i, j, (center_of_tracker - center_of_detection).norm(), cost_matrix(i, j), iou);
            }
        }
        
        // Print the entire matrix
        // ROS_INFO("=== Final Cost Matrix ===");
        // for (int i = 0; i < cost_matrix.rows(); ++i) {
        //     std::stringstream row_stream;
        //     for (int j = 0; j < cost_matrix.cols(); ++j) {
        //         row_stream << std::fixed << std::setprecision(3) << cost_matrix(i, j) << " ";
        //     }
        //     ROS_INFO("Row[%d]: %s", i, row_stream.str().c_str());
        // }
        // ROS_INFO("==============================");
    }

    return cost_matrix;
}


// findUnmatchedDetections / updateTrackerLifecycles moved to
// <umap/match_utils.hpp> for reuse between coarse and detailed match nodes.

/// @brief Associates trackers with detections using the Munkres algorithm.
/// @param cost_matrix 
/// @return A vector of pairs representing the associations (tracker index, detection index)返回的是trackers_中的索引！.
std::vector<std::pair<int, int>> trackerNode::association(const Eigen::MatrixXd& cost_matrix) {

    if (cost_matrix.rows() == 0 || cost_matrix.cols() == 0) {
        return {};
    }
    if (cost_matrix.rows() == 1 && cost_matrix.cols() == 1 && cost_matrix(0, 0) > 1) {
        // No match! Too different
        return {};
    }
    
    Matrix<double> munkres_matrix(cost_matrix.rows(), cost_matrix.cols());
    
    // Convert Eigen matrix to Munkres matrix format
    for(size_t i = 0; i < cost_matrix.rows(); ++i) {
        for(size_t j = 0; j < cost_matrix.cols(); ++j) {
            munkres_matrix(i,j) = cost_matrix(i,j);
        }
    }

    Munkres<double> m;
    m.solve(munkres_matrix);

    // Convert back to Eigen matrix
    Eigen::MatrixXd result_matrix(cost_matrix.rows(), cost_matrix.cols());
    for(size_t i = 0; i < cost_matrix.rows(); ++i) {
        for(size_t j = 0; j < cost_matrix.cols(); ++j) {
            result_matrix(i,j) = munkres_matrix(i,j);
        }
    }
    // Debug output for result_matrix
    // ROS_INFO("Result Matrix after Munkres Algorithm:");
    // for (size_t i = 0; i < result_matrix.rows(); ++i) {
    //     std::stringstream row_stream;
    //     for (size_t j = 0; j < result_matrix.cols(); ++j) {
    //         row_stream << result_matrix(i, j) << " ";
    //     }
    //     ROS_INFO("%s", row_stream.str().c_str());
    // }

    // Postprocessing: Mark invalid matches
    // ROS_INFO("[Association] Invalid matches mapping:");
    for (const auto& invalid_match : invalid_match_mapping_) {
        int tracker_idx = invalid_match.first;
        for (int detection_idx : invalid_match.second) {
            // ROS_INFO("Invalid Match - Tracker %d with Detection %d", tracker_idx, detection_idx);
            result_matrix(tracker_idx, detection_idx) = -1.00; // Mark as invalid
        }
    }

    // Debug output for result_matrix
    // ROS_INFO("\033[34m[Coarse Match] Adjusted Result Matrix after Invalid check:\033[0m");
    for (size_t i = 0; i < result_matrix.rows(); ++i) {
        std::stringstream row_stream;
        for (size_t j = 0; j < result_matrix.cols(); ++j) {
            row_stream << result_matrix(i, j) << " ";
        }
        // ROS_INFO("%s", row_stream.str().c_str());
    }

    std::vector<std::pair<int, int>> assignments; // to return
    std::vector<bool> tracker_matched(cost_matrix.rows(), false);
    std::vector<bool> detection_matched(cost_matrix.cols(), false);

    // Write & print assignments
    // std::cout << "Assignment results:" << std::endl;
    for(size_t i = 0; i < result_matrix.rows(); ++i) { // row index = tracker index
        for(size_t j = 0; j < result_matrix.cols(); ++j) { // column index = detection index
            if(result_matrix(i,j) == 0) {
                // std::cout << "Tracker " << i << " matched with Detection " << j << std::endl;
                assignments.emplace_back(i, j);
                tracker_matched[i] = true;
                detection_matched[j] = true;
            }
        }
    }

    // unmatched tracker
    // for(size_t i = 0; i < tracker_matched.size(); ++i) {
        // if(!tracker_matched[i]) {
            // std::cout << "Tracker " << i << " unmatched" << std::endl;
        // }
    // }
    // unmatched detection
    // for(size_t j = 0; j < detection_matched.size(); ++j) {
    //     if(!detection_matched[j]) {
    //         std::cout << "Detection " << j << " unmatched" << std::endl;
    //     }
    // }
    return assignments;
}

/// @brief K6 coarse_tracks log: one row per tracker per coarse frame (after the match, the dynamic decision and
/// the unmatched-predict step). box_idx = original coarse_dets index of the detection that updated (or created)
/// the tracker this frame, -1 if none. matched = 1 if updated by an association match (not a birth).
void trackerNode::logCoarseTracks(double stamp, const std::set<int>& born_ids) {
    if (!log_tracks_.isOpen()) return;
    for (auto& tr : trackers_) {
        const auto st = tr.getState();
        int box_idx = -1;
        auto it = id_mapping_.find(tr.track_id);
        if (it != id_mapping_.end() && it->second >= 0 && static_cast<size_t>(it->second) < curr_kept_indices_.size()) {
            box_idx = static_cast<int>(curr_kept_indices_[it->second]);
        }
        const bool born = born_ids.count(tr.track_id) > 0;
        const int matched = (box_idx >= 0 && !born) ? 1 : 0;
        // switch B v2: appended columns (isDynamic_v1 = the v1 centroid-speed decision, latched, latch_stamp, T_trigger) only under the coarse-stage latch
        const bool v2 = umap::legacy::flags().dyntestCoarse();
        log_tracks_.row(v2 ? "%.6f,%d,%d,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%d,%d,%d,%d,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%d,%d,%.6f,%.6g\n"
                           : "%.6f,%d,%d,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%d,%d,%d,%d,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g\n", stamp, tr.track_id, box_idx,
                        st.position.x(), st.position.y(), st.position.z(),
                        st.velocity.x(), st.velocity.y(), st.velocity.z(), st.velocity.norm(),
                        tr.isDynamic ? 1 : 0, matched, tr.last_dynamic_inst ? 1 : 0, born ? 1 : 0,
                        tr.getCovariance(0, 0), tr.getCovariance(1, 1), tr.getCovariance(2, 2),
                        tr.getCovariance(3, 3), tr.getCovariance(3, 4), tr.getCovariance(3, 5),
                        tr.getCovariance(4, 4), tr.getCovariance(4, 5), tr.getCovariance(5, 5),
                        tr.isDynamic ? 1 : 0, tr.latched ? 1 : 0, tr.latch_stamp, tr.T_trigger);   // the extra arguments are ignored by the flag-off format
    }
}

/// @brief Match and update trackers with new measurements.
/// @param measurements Vector of new measurements
/// @param bbox_sizes Vector of bounding box sizes(width height thickness)
void trackerNode::matchAndUpdate(const std::vector<Eigen::Vector3d>& measurements, const std::vector<Eigen::Vector3d>& bbox_sizes) {
    // Tracker propagation must use the measurement time, never completion
    // time.  This keeps replay, live operation, and offline evaluation on the
    // same sensor time axis and avoids CPU/GPU load changing the KF delta-t.
    const double current_time = curr_boxes3D_raw_.header.stamp.toSec();

    // updateTrackerLifecycles(trackers_, current_time);

    // Clear previous mapping
    id_mapping_.clear();
    std::set<int> born_ids; // tracker ids created in this frame (K6 log)

    // Segmentation-first front end (tracker_node/EXTERNAL_IDS): the detector's persistent track id of each kept detection (BoundingBoxes3D.box_ids).
    // Detections are paired to trackers by this id (umap::extids::pairsById) and births take it as the tracker id. Flag false: nothing below changes.
    const bool ext_ids = params_.EXTERNAL_IDS;
    std::vector<int> det_ids;
    if (ext_ids) {
        for (size_t j = 0; j < measurements.size(); ++j) {
            const size_t k = (j < curr_kept_indices_.size()) ? curr_kept_indices_[j] : j;
            det_ids.push_back(k < curr_boxes3D_raw_.box_ids.size() ? static_cast<int>(curr_boxes3D_raw_.box_ids[k]) : -1 - static_cast<int>(j));  // a missing id gets a unique negative one
        }
    }

    ROS_DEBUG_NAMED("Coarse tracker", "[Tracker] Processing - Measurements: %zu, BBox sizes: %zu", measurements.size(), bbox_sizes.size());

    // If no trackers exist yet, initialize them
    if (trackers_.empty()) {
        // detections that birth a tracker: all of them, in order (flag off); with external ids the first occurrence of each id
        std::vector<int> first_births;
        if (ext_ids) first_births = umap::extids::pairsById({}, det_ids).unmatched;
        else for (size_t i = 0; i < measurements.size(); i++) first_births.push_back(static_cast<int>(i));
        for (const int i_birth : first_births) {
            const size_t i = static_cast<size_t>(i_birth);
            const int new_id = ext_ids ? det_ids[i] : nextAvailableTrackerId;   // external id, or the running counter
            onboardDetector::ObstacleTracker new_tracker(params_.KF_Q_XY, params_.KF_Q_Z, grav_.G());
            std::string uuid = umap::generate_uuid(); // TODO: to finish for uuid
            new_tracker.init(measurements[i], bbox_sizes[i], current_time, new_id, uuid, curr_R_[i]);
            ROS_INFO("[Coarse tracker] Initializing first tracker with ID: %d and UUID: %s", new_id, uuid.c_str());

            ROS_DEBUG_NAMED("Coarse tracker", "[MATCH & UPDATE DEBUG] Initializing new tracker with values:");
            ROS_DEBUG_NAMED("Coarse tracker", "Measurement: [%.3f, %.3f, %.3f]", measurements[i].x(), measurements[i].y(), measurements[i].z());
            ROS_DEBUG_NAMED("Coarse tracker", "Bounding Box Size: [%.3f, %.3f, %.3f]", bbox_sizes[i].x(), bbox_sizes[i].y(), bbox_sizes[i].z());
            ROS_DEBUG_NAMED("Coarse tracker", "Current Time: %.3f", current_time);
            ROS_DEBUG_NAMED("Coarse tracker", "Tracker ID: %d", new_id);
            trackers_.push_back(new_tracker);
            
            // Add to mapping
            id_mapping_[new_id] = i; // tracker_id vs measurement idx
            born_ids.insert(new_id);
            if (rm_on_) rm_birth_[new_id] = current_time;   // re-match interface: birth stamp (probation window)
            ROS_DEBUG_NAMED("Coarse tracker", "This tracker id is : %d ", new_id);
            if (!ext_ids) nextAvailableTrackerId++;
        }
        logCoarseTracks(current_time, born_ids);
        return;
    }

    // (tracker idx, detection idx) pairs. External ids: paired by id, no cost matrix and no Munkres. Otherwise the shipped IoU + distance association.
    std::vector<std::pair<int, int>> matched_pairs;
    std::vector<int> ext_unmatched;   // external ids: detections whose id no tracker holds (births)
    if (ext_ids) {
        std::vector<int> track_ids;
        for (const auto& tr : trackers_) track_ids.push_back(tr.track_id);
        const auto idp = umap::extids::pairsById(track_ids, det_ids);
        matched_pairs = idp.pairs;
        ext_unmatched = idp.unmatched;
    } else {
        // Calculate cost matrix
        Eigen::MatrixXd cost_matrix = getCost_matrix(trackers_, measurements, bbox_sizes, 
            params_.DYNAMIC_IOU_THRESHOLD, params_.DYNAMIC_DIST_THRESHOLD, params_.iou_weight, params_.dist_weight);

        // Perform data association
        matched_pairs = association(cost_matrix); // 这个matched_pairs是trackers_的索引与measurements的索引的对应关系
    }
    // Output matched pairs
    ROS_INFO("[Coarse tracker] Matched Pairs:");
    for (const auto& match : matched_pairs) {
        ROS_INFO("Tracker idx %d matched with Detection idx %d", match.first, match.second);
    }
    ROS_DEBUG_NAMED("Coarse tracker", "Current measurement num: %ld", measurements.size());

    // v1.1 r5 outlier gate (D1): an associated pair whose d2 exceeds the chi2 gate is an outlier of that track.
    // The track does not update on it and coasts this frame (it counts as unmatched below); the detection stays
    // "associated" (in matched_pairs), so it does not birth a new track. Inliers update as before.
    const auto gate_stats = umap::outlier::validatePairs(trackers_, matched_pairs, measurements, curr_R_, current_time, params_.KF_GATE_CHI2);
    std::vector<std::pair<int, int>> inlier_pairs;
    for (const auto& g : gate_stats) {
        // Outlier rows are logged here from the gate statistic; inlier rows are logged after the update from the
        // filter's own pre-update innovation (so the row is the filter as it runs, including legacy R / Q / dt).
        if (g.outlier && g.valid && g.track_idx >= 0) {
            log_nis_.row("%.6f,%d,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%d\n", current_time, trackers_[g.track_idx].track_id,
                         g.t_since_update, g.d2, g.logdetS, g.nu.x(), g.nu.y(), g.nu.z(), 1);
        }
        if (!g.outlier) inlier_pairs.emplace_back(g.track_idx, g.meas_idx);
        else ROS_INFO("[Coarse tracker] Outlier: tracker idx %d, detection idx %d, d2=%.2f > %.2f (no update, coast)",
                      g.track_idx, g.meas_idx, g.d2, params_.KF_GATE_CHI2);
    }

    // Update matched trackers and mapping
    for (const auto& match : inlier_pairs) {
        int tracker_idx = match.first;
        int measurement_idx = match.second;

        if (tracker_idx < trackers_.size() && measurement_idx < measurements.size()) {
            // Update tracker with new measurement
            trackers_[tracker_idx].update(measurements[measurement_idx],bbox_sizes[measurement_idx], curr_R_[measurement_idx], current_time, params_.HISTORY_SIZE);
            {
                const auto& st = trackers_[tracker_idx].getLastUpdateStat();
                if (st.valid) {
                    log_nis_.row("%.6f,%d,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%d\n", current_time, trackers_[tracker_idx].track_id,
                                 st.t_since_update, st.d2, st.logdetS, st.nu.x(), st.nu.y(), st.nu.z(), 0);
                }
            }
            trackers_[tracker_idx].was_dimension_expanded = false; // Reset flag when getting new measurements
            // Update mapping: use tracker_id (not tracker_idx) to be consistent with initialization
            int tracker_id = trackers_[tracker_idx].track_id;
            id_mapping_[tracker_id] = measurement_idx;

            // Update last observed measurement caches for this tracker
            if (measurement_idx < curr_masks_.size()) {
                last_mask_by_tracker_[tracker_id] = curr_masks_[measurement_idx];
            }
            if (measurement_idx < curr_boxes2D_raw_.x.size()) {
                last_box2d_by_tracker_[tracker_id] = {
                    curr_boxes2D_raw_.x[measurement_idx],
                    curr_boxes2D_raw_.y[measurement_idx],
                    curr_boxes2D_raw_.width[measurement_idx],
                    curr_boxes2D_raw_.height[measurement_idx]
                };
            }
            if (measurement_idx < bbox_sizes.size()) {
                last_size3d_by_tracker_[tracker_id] = bbox_sizes[measurement_idx];
            }
        }else{
            ROS_ERROR("During match & update, index out of range: tracker_idx=%d, measurement_idx=%d", tracker_idx, measurement_idx);
        }
    }

    // Handle unmatched detections
    std::vector<int> unmatched = ext_ids ? ext_unmatched : umap::match_utils::findUnmatchedDetections(matched_pairs, measurements.size());
    for (int idx : unmatched) {
        const int new_id = ext_ids ? det_ids[idx] : nextAvailableTrackerId;   // external id, or the running counter
        onboardDetector::ObstacleTracker new_tracker(params_.KF_Q_XY, params_.KF_Q_Z, grav_.G());
        std::string uuid = umap::generate_uuid();
        new_tracker.init(measurements[idx], bbox_sizes[idx], current_time, new_id, uuid, curr_R_[idx]);
        trackers_.push_back(new_tracker);
        
        // Add new mapping
        id_mapping_[new_id] = idx;
        born_ids.insert(new_id);
        if (rm_on_) rm_birth_[new_id] = current_time;   // re-match interface: birth stamp (probation window)
        ROS_INFO_STREAM("[Coarse tracker]" << "Creating new tracker for unmatched detection " << idx 
            << " with tracker id: " << new_id);

        // Initialize last observed caches for the new tracker
        if (idx < curr_masks_.size()) {
            last_mask_by_tracker_[new_id] = curr_masks_[idx];
        }
        if (idx < curr_boxes2D_raw_.x.size()) {
            last_box2d_by_tracker_[new_id] = {
                curr_boxes2D_raw_.x[idx],
                curr_boxes2D_raw_.y[idx],
                curr_boxes2D_raw_.width[idx],
                curr_boxes2D_raw_.height[idx]
            };
        }
        last_size3d_by_tracker_[new_id] = bbox_sizes[idx];
        if (!ext_ids) nextAvailableTrackerId++;
    }

    // Update dynamic status for every tracker exactly once per frame, and
    // predict unmatched dynamic trackers for dimension expansion.
    // Visualization reads `tracker.isDynamic` without calling isDynamicTracker()
    // again, to avoid corrupting isDynamicHistory with duplicate samples.
    std::vector<bool> is_tracker_matched(trackers_.size(), false);
    for (const auto& match : inlier_pairs) {
        if (match.first >= 0 && match.first < static_cast<int>(trackers_.size())) {
            is_tracker_matched[match.first] = true;
        }
    }
    for (size_t i = 0; i < trackers_.size(); ++i) {
        trackers_[i].last_dynamic_inst = isDynamicTracker(trackers_[i]);
        if (is_tracker_matched[i]) continue;
        double time_since_update = current_time - trackers_[i].getLastUpdateTime();
        // legacy/dyntest (switch B): the coarse speed rule does not gate the export; every track is published and predicted, the dynamic decision is
        // made in the fine stage (isDynamic is still computed and logged)
        if (time_since_update <= params_.UNMATCHED_PUBLISH_TIMEOUT && (trackers_[i].isDynamic || umap::legacy::flags().dyntest)) {
            trackers_[i].predictOnlyWithDimensionExpansion(current_time, params_.EXPANSION_RATE);
            trackers_[i].was_dimension_expanded = true;

            ROS_DEBUG_NAMED("Coarse tracker", "[Dimension Expansion] Tracker ID %d: time_since_update=%.3fs, dimensions=[%.3f, %.3f, %.3f]",
                           trackers_[i].track_id, time_since_update,
                           trackers_[i].box_dimensions.x(), trackers_[i].box_dimensions.y(), trackers_[i].box_dimensions.z());
        }
    }

    logCoarseTracks(current_time, born_ids);

    // Print current mapping
    ROS_DEBUG_NAMED("Coarse tracker", "[Tracker] ID Mapping Status:");
    for (const auto& mapping : id_mapping_) {
        ROS_DEBUG_NAMED("Coarse tracker", "[Tracker] Tracker ID %d -> Measurement ID %d", mapping.first, mapping.second);
    }

    // Update tracker lifecycles (also prune per-tracker auxiliary caches for
    // every tracker that gets removed).
    umap::match_utils::removeStaleTrackers(
        trackers_, current_time, params_.MAX_TRACKER_AGE,
        [this](int dead_id) {
            if (rm_on_) {
                // re-match interface: a LATCHED tracker enters the lost pool with its position at the last update; an unlatched one never does.
                // (the callback runs before the erase, so the tracker is still in trackers_)
                for (const auto& tr : trackers_) {
                    if (tr.track_id != dead_id) continue;
                    umap::rematch::poolIfLatched(rm_pool_, tr.latched, umap::rematch::LostPoint(dead_id, tr.last_post_pos.x(), tr.last_post_pos.y(), tr.last_post_pos.z()),
                                                 tr.getLastUpdateTime());
                    break;
                }
                rm_birth_.erase(dead_id);
            }
            ROS_WARN_STREAM("[Coarse tracker] Removing stale tracker ID: " << dead_id);
            last_mask_by_tracker_.erase(dead_id);
            last_box2d_by_tracker_.erase(dead_id);
            last_size3d_by_tracker_.erase(dead_id);
            tracker_paths_.erase(dead_id);
        });
    if (rm_on_) rm_pool_.expire(current_time, rm_.T_lost);

}
