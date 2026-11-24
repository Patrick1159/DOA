#include "umapProcess.h"
#include <sensor_msgs/PointCloud2.h>
#include <sensor_msgs/point_cloud2_iterator.h>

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
    nh_.param("umap_node/static_cloud/enable", params_.static_cloud_enable, false);
    nh_.param("umap_node/static_cloud/voxel_m", params_.static_cloud_voxel_m, 0.05f);
    nh_.param("umap_node/static_cloud/ground_voxel_m", params_.static_cloud_ground_voxel_m, 0.10f);
    nh_.param("umap_node/static_cloud/stride", params_.static_cloud_stride, 2);
    nh_.param("umap_node/static_cloud/topic", params_.static_cloud_topic, std::string("/umap/nonground_points"));
    nh_.param("umap_node/static_cloud/ground_topic", params_.static_cloud_ground_topic, std::string("/umap/ground_points"));
    if (params_.static_cloud_enable) {
        nonground_pub_ = nh_.advertise<sensor_msgs::PointCloud2>(params_.static_cloud_topic, 2);
        ground_pub_ = nh_.advertise<sensor_msgs::PointCloud2>(params_.static_cloud_ground_topic, 2);
        ROS_INFO("[umap] static-channel clouds ON: non-ground %s (voxel %.2f m), ground %s (voxel %.2f m), stride %d",
                 params_.static_cloud_topic.c_str(), params_.static_cloud_voxel_m,
                 params_.static_cloud_ground_topic.c_str(), params_.static_cloud_ground_voxel_m, params_.static_cloud_stride);
    }

    nh_.param("umap_node/min_height_m", params_.min_height_m, 0.30f);
    nh_.param("umap_node/min_thickness_m", params_.min_thickness_m, 0.40f);
    for (const char* dep : {"threshold_point", "threshold_line"}) {
        if (nh_.hasParam(std::string("umap_node/") + dep)) {
            ROS_WARN("[umap] param umap_node/%s is DEPRECATED and IGNORED; points of interest are physical now: "
                     "slab pixel count >= fy*min_height_m/z with min_height_m=%.2f m (the line-sum test is dropped)",
                     dep, params_.min_height_m);
        }
    }
    nh_.param("umap_node/hist_size", params_.hist_size, 175);
    nh_.param("umap_node/depth_factor", params_.depth_factor, 1.0f);
    nh_.param("umap_node/min_dist", params_.min_dist, 0.0f);
    nh_.param("umap_node/max_dist", params_.max_dist, 7.0f);
    nh_.param("umap_node/min_width_m", params_.min_width_m, 0.20f);
    nh_.param("umap_node/min_length_floor_px", params_.min_length_floor_px, 4);
    if (nh_.hasParam("umap_node/min_length_line")) {
        ROS_WARN("[umap] param umap_node/min_length_line (pixels) is DEPRECATED and IGNORED; the minimum line "
                 "length is metric now: max(min_length_floor_px=%d, fx*min_width_m/z) with min_width_m=%.2f m",
                 params_.min_length_floor_px, params_.min_width_m);
    }
    nh_.param("umap_node/ground_removal", params_.ground_removal, true);
    nh_.param("umap_node/ground_z_max", params_.ground_z_max, 0.10f);
    nh_.param("umap_node/ground_frame", params_.ground_frame, std::string("odom"));
    nh_.param("umap_node/ground_z_offset", params_.ground_z_offset, 0.0f);
    nh_.param("umap_node/tf_timeout_s", params_.tf_timeout_s, 0.1f);
    nh_.param("umap_node/tf_fatal_after_s", params_.tf_fatal_after_s, 5.0f);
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

    nh_.param("umap_node/camera_frame", params_.camera_frame, std::string("camera_color_optical_frame"));
    nh_.param("umap_node/camera/fx", params_.fx, 525.0f);
    nh_.param("umap_node/camera/fy", params_.fy, 525.0f);
    nh_.param("umap_node/camera/px", params_.px, 319.5f);
    nh_.param("umap_node/camera/py", params_.py, 239.5f);

    if (params_.ground_removal) {
        tf_listener_.reset(new tf2_ros::TransformListener(tf_buffer_));
    }
    ROS_INFO("[umap] range %.1f..%.1f m, %d bins (bin %.3f m), min line length max(%d px, fx*%.2f m/z) "
             "[%.0f px at 3 m, %.0f px at 7 m], point of interest: slab count >= fy*%.2f m/z [%.0f px at 3 m, %.0f px at 7 m], ground removal %s (z < %.2f m above %s)",
             params_.min_dist, params_.max_dist, params_.hist_size, umap::binWidthM(params_),
             params_.min_length_floor_px, params_.min_width_m,
             std::max<float>(params_.min_length_floor_px, params_.fx * params_.min_width_m / 3.0f),
             std::max<float>(params_.min_length_floor_px, params_.fx * params_.min_width_m / 7.0f),
             params_.min_height_m, params_.fy * params_.min_height_m / 3.0f, params_.fy * params_.min_height_m / 7.0f,
             params_.ground_removal ? "ON" : "OFF", params_.ground_z_max,
             params_.ground_frame.c_str());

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

        // Ground plane from TF at the image stamp (fail loudly: no silent fallback to "no ground removal")
        current_ground_mask_.release();
        if (params_.ground_removal) {
            umap::GroundPlane ground;
            if (!lookupGroundPlane(depth_msg->header, ground)) return;  // logged, frame skipped
            current_ground_mask_ = umap::groundMask(depth_val, params_.fx, params_.fy, params_.px, params_.py,
                                                    ground, params_.ground_z_max);
        }

        publishStaticCloud(depth_msg->header, depth_val);   // before the (slower) detection: the static channel has its own latency budget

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
        visualizeUmap(hist_matrix, depth_val);

    } catch (cv_bridge::Exception& e) {
        ROS_ERROR("CV Bridge error: %s", e.what());
    } catch (std::exception& e) {
        ROS_ERROR("Error in sync callback: %s", e.what());
    }
}


/// @brief Static channel: voxel-downsampled non-ground / ground depth points in the camera frame (umap_core.h depthVoxelPoints).
/// Without ground removal every valid pixel is non-ground and the ground cloud is empty.
void umapProcess::publishStaticCloud(const std_msgs::Header& header, const cv::Mat& depth_val) {
    if (!params_.static_cloud_enable) return;
    auto fill = [&](ros::Publisher& pub, const std::vector<cv::Point3f>& pts) {
        sensor_msgs::PointCloud2 cloud;
        cloud.header = header;
        sensor_msgs::PointCloud2Modifier mod(cloud);
        mod.setPointCloud2FieldsByString(1, "xyz");
        mod.resize(pts.size());
        sensor_msgs::PointCloud2Iterator<float> ix(cloud, "x"), iy(cloud, "y"), iz(cloud, "z");
        for (const auto& q : pts) { *ix = q.x; *iy = q.y; *iz = q.z; ++ix; ++iy; ++iz; }
        pub.publish(cloud);
    };
    fill(nonground_pub_, umap::depthVoxelPoints(depth_val, current_ground_mask_, false, params_.fx, params_.fy, params_.px,
                                                params_.py, std::max(params_.min_dist, 0.05f), params_.max_dist,
                                                params_.static_cloud_voxel_m, params_.static_cloud_stride));
    fill(ground_pub_, umap::depthVoxelPoints(depth_val, current_ground_mask_, true, params_.fx, params_.fy, params_.px,
                                             params_.py, std::max(params_.min_dist, 0.05f), params_.max_dist,
                                             params_.static_cloud_ground_voxel_m, params_.static_cloud_stride));
}


/// @brief: Generate histogram matrix from depth image (ground pixels excluded, see umap_core.h)
cv::Mat umapProcess::generateHistogramMatrix(const cv::Mat& depth_val){
    return umap::generateHistogram(depth_val, current_ground_mask_, params_);
}


/// @brief: Apply Gaussian blur to histogram matrix
void umapProcess::applyGaussianBlur(cv::Mat& hist_matrix){
    umap::blurHistogram(hist_matrix);
}


/// @brief Camera -> ground-frame transform at the image stamp -> GroundPlane
bool umapProcess::lookupGroundPlane(const std_msgs::Header& header, umap::GroundPlane& ground) {
    std::string err;
    geometry_msgs::TransformStamped tf;
    try {
        tf = tf_buffer_.lookupTransform(params_.ground_frame, header.frame_id, header.stamp,
                                        ros::Duration(params_.tf_timeout_s));
    } catch (const tf2::TransformException& e) {
        err = e.what();
    }
    if (err.empty()) {
        const auto& q = tf.transform.rotation;
        ground = umap::groundPlaneFromTf(q.x, q.y, q.z, q.w, tf.transform.translation.z, params_.ground_z_offset);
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
