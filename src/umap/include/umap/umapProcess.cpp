#include "umapProcess.h"
#include <umap/legacy_flags.h>

/// @brief Initialize ROS subscribers & publishers (Constructor func)
umapProcess::umapProcess() {

    depth_sub_.subscribe(nh_, "/camera/aligned_depth_to_color/image_raw", 1);
    rgb_sub_.subscribe(nh_, "/camera/color/image_raw", 1);

    // Synchronize time stamp of depth & RGB image
    sync_ = std::make_shared<Sync>(SyncPolicy(10), depth_sub_, rgb_sub_);
    sync_->registerCallback(boost::bind(&umapProcess::syncCallback, this, _1, _2));

    bbox_2D_pub_ = nh_.advertise<umap::BoundingBoxes2D>("/umap/2D_bounding_boxes", 10);
    u_map_pub_ = nh_.advertise<sensor_msgs::Image>("/umap/u_map", 10);
    rgb_bbox_pub_ = nh_.advertise<sensor_msgs::Image>("/umap/visualization/bbox_rgb_visualization", 10);
    bbox_3D_pub_ = nh_.advertise<umap::BoundingBoxes3D>("/umap/3D_bounding_boxes", 10);
    marker_pub_ = nh_.advertise<visualization_msgs::MarkerArray>("/umap/visualization/3D_bounding_boxes", 10);

    // Get params from params server
    nh_.param("umap_node/threshold_point", params_.threshold_point, 3.0f);
    nh_.param("umap_node/hist_size", params_.hist_size, 150);
    nh_.param("umap_node/depth_factor", params_.depth_factor, 1.0f);
    nh_.param("umap_node/min_dist", params_.min_dist, 400);
    nh_.param("umap_node/max_dist", params_.max_dist, 5000);
    nh_.param("umap_node/threshold_line", params_.threshold_line, 5.0f);
    nh_.param("umap_node/min_length_line", params_.min_length_line, 10);
    nh_.param("umap_node/inverse_depth", params_.inverse_depth, false);
    nh_.param("umap_node/enable_horizontal_merge", params_.enable_horizontal_merge, false);
    nh_.param("umap_node/merge_horizontal_gap", params_.merge_horizontal_gap, 30);
    nh_.param("umap_node/merge_max_row_gap", params_.merge_max_row_gap, 8);
    nh_.param("umap_node/merge_min_vertical_overlap_ratio", params_.merge_min_vertical_overlap_ratio, 0.3f);
    nh_.param("umap_node/enable_adaptive_horizontal_merge", params_.enable_adaptive_horizontal_merge, true);
    nh_.param("umap_node/adaptive_merge_min_gap", params_.adaptive_merge_min_gap, 20);
    nh_.param("umap_node/adaptive_merge_max_gap", params_.adaptive_merge_max_gap, 100);
    nh_.param("umap_node/adaptive_merge_near_ratio", params_.adaptive_merge_near_ratio, 0.25f);
    nh_.param("umap_node/adaptive_merge_far_ratio", params_.adaptive_merge_far_ratio, 0.85f);

    // D1 (perf, 2026-11-25): the three visualisation outputs (u_map image, RGB-with-boxes image, 3D marker array) are built and published only if
    // ~visualize (= umap_node/visualize) is true, and always AFTER the box messages. Code default true = the behaviour of every launch that does not set it
    // (RViz configs); the Arena and pilot launches set false. The published box messages are identical either way.
    nh_.param("umap_node/visualize", visualize_, true);
    ROS_INFO("[umap] visualize = %s (u_map, bbox_rgb_visualization, 3D markers %s)", visualize_ ? "true" : "false", visualize_ ? "published after the boxes" : "OFF");

    nh_.param("umap_node/camera_frame", params_.camera_frame, std::string("camera_color_optical_frame"));
    nh_.param("umap_node/camera/fx", params_.fx, 525.0f);
    nh_.param("umap_node/camera/fy", params_.fy, 525.0f);
    nh_.param("umap_node/camera/px", params_.px, 319.5f);
    nh_.param("umap_node/camera/py", params_.py, 239.5f);
    umap::legacy::readFlags(nh_);
    params_.legacy_nanbox = umap::legacy::flags().nanbox;

    if (!umap::legacy::flags().udepth_thresh) {
        // Item C: v2 far-range scheme (names and defaults of the v2 umap_node parameters; umapProcess.cpp:56-61 of the v2 source)
        nh_.param("umap_node/min_height_m", params_.min_height_m, 0.30f);
        nh_.param("umap_node/ground_removal", params_.ground_removal, true);
        nh_.param("umap_node/ground_z_max", params_.ground_z_max, 0.10f);
        nh_.param("umap_node/ground_frame", params_.ground_frame, std::string("odom"));
        nh_.param("umap_node/ground_z_offset", params_.ground_z_offset, 0.0f);
        nh_.param("umap_node/tf_timeout_s", params_.tf_timeout_s, 0.1f);
        nh_.param("umap_node/tf_fatal_after_s", params_.tf_fatal_after_s, 5.0f);
        if (params_.ground_removal) tf_listener_.reset(new tf2_ros::TransformListener(tf_buffer_));
        ROS_INFO("[umap] legacy/udepth_thresh=false (v2 far-range scheme): range %d..%d (depth units, depth_factor %.1f), %d bins, "
                 "point of interest: slab count >= fy*%.2f m/z [%.0f px at 3 m, %.0f px at 7 m], ground removal %s (z < %.2f m above %s, offset %.2f), "
                 "min_length_line %d px and threshold_line %.1f unchanged",
                 params_.min_dist, params_.max_dist, params_.depth_factor, params_.hist_size, params_.min_height_m,
                 umap::udt::poiThresholdCount(3.0f, params_.fy, params_.min_height_m), umap::udt::poiThresholdCount(7.0f, params_.fy, params_.min_height_m),
                 params_.ground_removal ? "ON" : "OFF", params_.ground_z_max, params_.ground_frame.c_str(), params_.ground_z_offset,
                 params_.min_length_line, params_.threshold_line);
    }

    ROS_INFO("Umap Process Node Initialized.");
}


/// @brief Callback function for synchronized depth and RGB images
/// @param depth_msg
/// @param rgb_msg
void umapProcess::syncCallback(const sensor_msgs::ImageConstPtr& depth_msg, const sensor_msgs::ImageConstPtr& rgb_msg) {
    try {
        cv_bridge::CvImagePtr depth_ptr = cv_bridge::toCvCopy(depth_msg, "32FC1");
        cv_bridge::CvImagePtr rgb_ptr = cv_bridge::toCvCopy(rgb_msg, "bgr8");

        // cv::Mat depth_val = depth_ptr->image / params_.depth_factor; // converted to real depth
        cv::Mat depth_val = depth_ptr->image;
        cv::Mat rgb_img = rgb_ptr->image;

        // Preprocess depth image: statistics and inversion
        cv::Mat valid_mask = depth_val > 0;
        double min_depth, max_depth;
        cv::minMaxLoc(depth_val, &min_depth, &max_depth, nullptr, nullptr, valid_mask);

        // ROS_INFO("Depth image stats - Min: %.2f, Max: %.2f, Mean: %.2f",
        //      min_depth, max_depth, cv::mean(depth_val, valid_mask)[0]);

        // Apply depth inversion if enabled
        if (params_.inverse_depth) {
            cv::Mat inverted_depth = cv::Mat::zeros(depth_val.size(), depth_val.type());
            cv::Mat flipped_values = (max_depth + min_depth) - depth_val;
            flipped_values.copyTo(inverted_depth, valid_mask);
            depth_val = inverted_depth;
            ROS_INFO("Depth image inverted");
        }

        if (depth_val.empty() || rgb_img.empty()) {
            ROS_ERROR("Empty depth or RGB image received");
            return;
        }

        current_depth_ = depth_val.clone();
        current_rgb_ = rgb_img.clone();

        // Item C (legacy/udepth_thresh = false): ground plane from TF at the image stamp; no TF = frame skipped, loudly (v2 umapProcess.cpp:133-140)
        current_ground_mask_.release();
        if (!umap::legacy::flags().udepth_thresh && params_.ground_removal) {
            umap::udt::GroundPlane ground;
            if (!lookupGroundPlane(depth_msg->header, ground)) return;  // logged, frame skipped
            setGroundPlane(depth_val, ground);
        }

        // Main Image Process
        ROS_INFO_STREAM("\033[30;43m[UMAP Module] Processing frame " << current_frame_++ << "\033[0m");
        cv::Mat hist_matrix = generateHistogramMatrix(depth_val);
        // ROS_INFO_STREAM("Histogram matrix size: " << hist_matrix.cols << hist_matrix.rows);

        applyGaussianBlur(hist_matrix);
        extract_bb(hist_matrix);
        // ROS_INFO("bb extracted: %zu", this->bounding_box_U.size());

        const ros::Time current_time_stamp = depth_msg->header.stamp; // as 2D, 3D boxes' timestamp in messageheader
        // ROS_INFO("Current time stamp: %f", current_time_stamp.toSec());
        extract_2DboxRGB(current_time_stamp, depth_val);
        // ROS_INFO("2D bounding boxes extracted: %zu", bounding_box_HW.size());

        extract_3Dbox(current_time_stamp, depth_val);

        // D1: visualisation after both box messages are out (never in front of them)
        if (visualize_) {
            publishRgbBoxVisualization(current_time_stamp);
            visualizeUmap(hist_matrix, depth_val);
            publishBoxMarkers();
        }

    } catch (cv_bridge::Exception& e) {
        ROS_ERROR("CV Bridge error: %s", e.what());
    } catch (std::exception& e) {
        ROS_ERROR("Error in sync callback: %s", e.what());
    }
}


/// @brief: Generate histogram matrix from depth image
/// @param: cv::Mat& depth_val
/// @return: cv::Mat& hist_matrix
cv::Mat umapProcess::generateHistogramMatrix(const cv::Mat& depth_val){
    if (!umap::legacy::flags().udepth_thresh) {
        // v2 scheme: cell = number of non-ground valid pixels (v2 umap_core.h:195-210)
        return umap::udt::countHistogram(depth_val, current_ground_mask_, params_.hist_size, static_cast<float>(params_.min_dist),
                                         static_cast<float>(params_.max_dist));
    }
    cv::Mat hist_matrix = cv::Mat::zeros(params_.hist_size, depth_val.cols,  CV_32F);
    for (int col_idx = 0; col_idx < depth_val.cols; col_idx++) {
        std::vector<float> valid_col;
        for (int row = 0; row < depth_val.rows; row++) {
            float depth = depth_val.at<float>(row, col_idx);
            if (std::isfinite(depth) && depth > params_.min_dist && depth < params_.max_dist) {
                valid_col.push_back(depth);
            }
        }

        if (valid_col.empty()) continue;

        std::vector<int> hist(params_.hist_size, 0);
        for (float depth : valid_col) {
            int bin_idx = static_cast<int>((depth - params_.min_dist) / (params_.max_dist - params_.min_dist) * params_.hist_size);
            if (bin_idx >= 0 && bin_idx < params_.hist_size) {
                hist[bin_idx]++;
            }
        }

        for (int bin_idx = 0; bin_idx < params_.hist_size; bin_idx++) {
            hist_matrix.at<float>(bin_idx, col_idx) = static_cast<float>(hist[bin_idx]) / valid_col.size();
        }
    }
    return hist_matrix;
}


/// @brief: Apply Gaussian blur to histogram matrix
void umapProcess::applyGaussianBlur(cv::Mat& hist_matrix){
    cv::GaussianBlur(hist_matrix, hist_matrix, cv::Size(5, 9), 10, 10);
    // v2 scheme: x kBlurRows = pixel count of the 9-bin slab (v2 umap_core.h:214-217)
    if (!umap::legacy::flags().udepth_thresh) umap::udt::scaleToSlabCount(hist_matrix);
}


/// @brief Point-of-interest threshold of histogram row `row`
float umapProcess::poiThreshold(int row) const {
    if (umap::legacy::flags().udepth_thresh) return params_.threshold_point;
    return umap::udt::poiThresholdCount(
        umap::udt::rowDepthM(row, params_.hist_size, static_cast<float>(params_.min_dist), static_cast<float>(params_.max_dist), params_.depth_factor),
        params_.fy, params_.min_height_m);
}


/// @brief Ground mask of the depth image from a ground plane (v2 umap_core.h:109-124); image units -> metres by depth_factor
void umapProcess::setGroundPlane(const cv::Mat& depth_val, const umap::udt::GroundPlane& ground) {
    current_ground_mask_ = umap::udt::groundMask(depth_val, 1.0f / params_.depth_factor, params_.fx, params_.fy, params_.px, params_.py, ground,
                                                 params_.ground_z_max);
}


/// @brief Camera -> ground-frame transform at the image stamp -> GroundPlane (v2 umapProcess.cpp:205-236, unchanged)
bool umapProcess::lookupGroundPlane(const std_msgs::Header& header, umap::udt::GroundPlane& ground) {
    std::string err;
    geometry_msgs::TransformStamped tf;
    try {
        tf = tf_buffer_.lookupTransform(params_.ground_frame, header.frame_id, header.stamp, ros::Duration(params_.tf_timeout_s));
    } catch (const tf2::TransformException& e) {
        err = e.what();
    }
    if (err.empty()) {
        const auto& q = tf.transform.rotation;
        ground = umap::udt::groundPlaneFromTf(q.x, q.y, q.z, q.w, tf.transform.translation.z, params_.ground_z_offset);
        if (!ground.valid) err = "non-finite transform";
    }
    if (!err.empty()) {
        if (!tf_failing_) { tf_failing_ = true; tf_fail_since_ = ros::WallTime::now(); }
        const double failing_s = (ros::WallTime::now() - tf_fail_since_).toSec();
        ROS_ERROR_THROTTLE(1.0, "[umap] ground removal needs TF %s <- %s at the image stamp %.3f, frame SKIPPED "
                                "(no TF for %.1f s): %s", params_.ground_frame.c_str(), header.frame_id.c_str(),
                           header.stamp.toSec(), failing_s, err.c_str());
        if (failing_s > params_.tf_fatal_after_s) {
            ROS_FATAL("[umap] no TF %s <- %s for %.1f s: ground removal cannot run. Fix the TF tree or set "
                      "umap_node/ground_removal: false explicitly. Shutting down.", params_.ground_frame.c_str(),
                      header.frame_id.c_str(), failing_s);
            ros::shutdown();
        }
        return false;
    }
    tf_failing_ = false;
    return true;
}


/**
 * @brief Extract RGB points within depth range of 3D box
 * @param depth_img Input depth image
 * @param rgb_img Input RGB image
 * @param box 3D bounding box
 * @return cv::Mat RGB points within depth range
*/
cv::Mat umapProcess::extractRGBPointsInBox(const cv::Mat& depth_img, const cv::Mat& rgb_img, const box3D& box) {
    cv::Mat mask = cv::Mat::zeros(depth_img.size(), CV_8UC1);

    // 获取3D框的深度范围
    float min_depth = box.z - box.z_width/2;
    float max_depth = box.z + box.z_width/2;
    // ROS_INFO("min depth = %f, max depth = %f", min_depth, max_depth);
    // ROS_INFO("box centroid points: %f, %f, %f, \n xyz width: %f, %f, %f \n", box.x, box.y, box.z, box.x_width, box.y_width, box.z_width);

    // 创建深度掩码
    for(int v = 0; v < depth_img.rows; v++) {
        for(int u = 0; u < depth_img.cols; u++) {
            float depth = depth_img.at<float>(v, u) / params_.depth_factor;
            // ROS_INFO("depth val = %f", depth);

            // 检查深度是否有效且在范围内
            if(depth > 0 && depth >= min_depth && depth <= max_depth) {
                // 计算3D点坐标
                float x = (u - params_.px) * depth / params_.fx;
                float y = (v - params_.py) * depth / params_.fy;
                float z = depth;
                // ROS_INFO("coordinate 3D point: %f, %f, %f", x, y, z);

                // 检查点是否在3D框内
                if(std::abs(x - box.x) <= box.x_width/2 && std::abs(y - box.y) <= box.y_width/2) {
                    mask.at<uint8_t>(v, u) = 255;
                }
            }
        }
    }

    return mask;
}
