#include "umapProcess.h"
#include <umap/box_geometry.h>

/// @brief Extract bounding boxes from HISTOGRAM matrix, store in class variable bounding_box_U.
///        Line length threshold is metric (umap_core.h: minLineLengthPx).
/// @param hist_matrix
void umapProcess::extract_bb(cv::Mat& hist_matrix){
    this->bounding_box_U = umap::extractUVBoxes(hist_matrix, params_);
    // V6: does the U-map surface continue past the left / right edge of each box? (published with the 2D boxes; the tracker decides
    // whether to use it, so the detections themselves are unchanged)
    this->cont_U_.clear();
    this->cont_U_.reserve(this->bounding_box_U.size());
    for (const cv::Rect& bb : this->bounding_box_U) this->cont_U_.push_back(umap::uvBoxContinuation(hist_matrix, bb, params_));
}


/// @brief  Extract 2D bounding boxes from depth/RGB image and store in bounding_box_D
/// @param depth_val
/// @param stamp
void umapProcess::extract_2DboxRGB(const ros::Time& stamp, const cv::Mat& depth_val) {
    bounding_box_HW.clear(); // bounding_box_HW 仅保存当前帧的Bbox
    std::vector<umap::UVContinuation> cont_HW;  // continuation flags of the boxes that are kept (aligned with bounding_box_HW)

    std::lock_guard<std::mutex> rgb_lock(rgb_mutex_);
    std::lock_guard<std::mutex> depth_lock(depth_mutex_);

    if (current_rgb_.empty()) {
        ROS_WARN("No RGB image available for visualization");
        return;
    }

    cv::Mat visualization = current_rgb_.clone(); // For generating rgb_bbox_visualization
    // 对每个histogram中的UVbox进行处理
    for(const auto& bb_U : bounding_box_U) {
        // Find corresponding 3D vertical range
        // 找到histogram中UVbox对应的3D垂直范围
        // Member pixels of this box (non-ground pixels of its columns inside the detected slab): vertical
        // extent and robust depth extent (umap_core.h: boxMembers; A8, replaces the blur-widened bin range).
        umap::BoxMembers mem;
        const int x_start = std::max(0, bb_U.x);
        const int x_end = std::min(depth_val.cols, bb_U.x + bb_U.width);
        const bool has_extent = umap::boxMembers(depth_val, current_ground_mask_, bb_U, params_, mem);
        const int y_up = mem.y_up, y_down = mem.y_down;
        float depth_in_near = mem.d_front, depth_in_far = mem.d_front + mem.thickness;

        if (has_extent) {
            // Keep the 2D list index-aligned with the 3D list: drop exactly
            // the boxes extract_3Dbox() drops (non-physical geometry, e.g.
            // depth_in_near == 0), since downstream indexes both by box id.
            umap::BoxGeometry geom_check;
            if (!umap::boxGeometryFromUVBox(bb_U.x, bb_U.width, y_up, y_down,
                                            depth_in_near / params_.depth_factor,
                                            depth_in_far / params_.depth_factor,
                                            params_.fx, params_.fy, params_.px, params_.py,
                                            geom_check)) {
                continue;
            }
            // Draw rectangle on RGB image
            cv::Point pt1(x_start, y_up); // top-left
            cv::Point pt2(x_end, y_down); // bottom-right

            cv::Scalar color = cv::Scalar(0, 255, 0);  // Green for static

            cv::rectangle(visualization, pt1, pt2, color, 2); // visualization size: (480, 640)
            // 将bboxes pushback to bounding_box_HW或再创建一个成员变量存储框框 2D bounding boxes
            bounding_box_HW.push_back(cv::Rect(pt1, pt2));
            cont_HW.push_back(cont_U_.size() == bounding_box_U.size() ? cont_U_[&bb_U - &bounding_box_U[0]] : umap::UVContinuation());
        }
    } // end for loop

    // Publish visualization after iterating through all bounding boxes
    sensor_msgs::ImagePtr rgb_msg = cv_bridge::CvImage(std_msgs::Header(), "bgr8", visualization).toImageMsg();
    rgb_msg->header.stamp = stamp;
    rgb_bbox_pub_.publish(rgb_msg);
    // ROS_INFO("[umap module] RGB image with bounding boxes published");

    // publish2DBoxes(bounding_box_HW, stamp, current_rgb_.cols, current_rgb_.rows);
    umap::BoundingBoxes2D HW_box_msg;
    HW_box_msg.header.stamp = stamp;
    HW_box_msg.header.frame_id = params_.camera_frame;
    HW_box_msg.image_width = current_rgb_.cols;
    HW_box_msg.image_height = current_rgb_.rows;
    for (size_t i = 0; i < bounding_box_HW.size(); ++i) {
        HW_box_msg.box_ids.push_back(i);  // 每个框的唯一ID
        HW_box_msg.x.push_back(bounding_box_HW[i].x);
        HW_box_msg.y.push_back(bounding_box_HW[i].y);
        HW_box_msg.height.push_back(bounding_box_HW[i].height);
        HW_box_msg.width.push_back(bounding_box_HW[i].width);
        HW_box_msg.cont_left.push_back(cont_HW[i].left ? 1 : 0);
        HW_box_msg.cont_right.push_back(cont_HW[i].right ? 1 : 0);
        // msg.confidence.push_back(1.0);  // default 1.0
    }

    bbox_2D_pub_.publish(HW_box_msg);
}

void umapProcess::extract_3Dbox(const ros::Time& stamp, const cv::Mat& depth_val){
    boxes3D.clear();
    std::vector<cv::Mat> box_masks;
    int skipped_nonphysical = 0;  // boxes rejected by umap::boxGeometryFromUVBox

    // current_frame_++;

    // For boost
    // cv::Mat depth_resize;
    // cv::resize(depth_val, depth_resize, cv::Size(), 1.0/row_downsample, 1.0);

    for (const auto& bb_U : bounding_box_U) {
        // Find corresponding 3D vertical range
        // Member pixels of this box (non-ground pixels of its columns inside the detected slab): vertical
        // extent and robust depth extent (umap_core.h: boxMembers; A8, replaces the blur-widened bin range).
        umap::BoxMembers mem;
        const int x_start = std::max(0, bb_U.x);
        const int x_end = std::min(depth_val.cols, bb_U.x + bb_U.width);
        const bool has_extent = umap::boxMembers(depth_val, current_ground_mask_, bb_U, params_, mem);
        const int y_up = mem.y_up, y_down = mem.y_down;
        float depth_in_near = mem.d_front, depth_in_far = mem.d_front + mem.thickness;

        if (has_extent) {
            // 1. 生成3D box
            box3D curr_box;

            depth_in_far /= params_.depth_factor; // convert mm to meter
            depth_in_near /= params_.depth_factor;

            // The pixel UV box (bb_U.x..x+width on u-axis, y_up..y_down on
            // v-axis) is the projection of the obstacle's FRONT face — the
            // back face is occluded and not visible in the depth image.
            // Reproject UV using `depth_in_near` (front-face depth) to get
            // the 3D location of the front-face center, then translate
            // half a thickness ALONG THE VIEW RAY (not along the optical
            // z-axis) to obtain the geometric centroid.
            //
            // Why along the view ray: U-map bins are slices of the optical
            // z-axis, so depth_in_far - depth_in_near is the obstacle's
            // extent measured along the optical z-axis. To physically
            // represent the obstacle's centroid we must move along the
            // line of sight from the camera origin through the front-face
            // center — that is the direction in which the back face is
            // hidden behind the front face. For on-axis pixels the view
            // ray equals +z and the two are equivalent; for off-axis
            // pixels they diverge and using +z places the centroid in the
            // wrong direction.
            //
            // We also rescale the depth-axis thickness into a view-ray
            // thickness via the secant of the off-axis angle:
            //   thickness_view = thickness_z * |front_pt| / depth_in_near
            // so the box thickness in 3D matches what would be measured
            // along the same direction along which we just translated.
            // Geometry lives in <umap/box_geometry.h> (pure, unit-tested).
            // It rejects non-physical boxes (depth_in_near ~ 0 when
            // min_dist = 0 and the U-map bin is row 0 -> 0/0 = NaN) so that
            // NaN never reaches the trackers.
            umap::BoxGeometry geom;
            if (!umap::boxGeometryFromUVBox(bb_U.x, bb_U.width, y_up, y_down,
                                            depth_in_near, depth_in_far,
                                            params_.fx, params_.fy, params_.px, params_.py,
                                            geom)) {
                ++skipped_nonphysical;
                continue;
            }
            curr_box.x = geom.x;
            curr_box.y = geom.y;
            curr_box.z = geom.z;
            // Box dimensions: width/height are reprojected at the front
            // face depth; thickness is the view-ray-aligned extent.
            curr_box.x_width = geom.x_width;
            curr_box.y_width = geom.y_width;
            curr_box.z_width = geom.z_width;
            boxes3D.push_back(curr_box);

            // 2.Create mask data
            cv::Mat mask = extractRGBPointsInBox(depth_val, current_rgb_, curr_box);
            box_masks.push_back(mask);
        }
    } // end for loop

    if (skipped_nonphysical > 0) {
        ROS_WARN_THROTTLE(1.0, "[umap] skipped %d non-physical 3D box(es) this frame "
                               "(depth_in_near <= %.0e m or non-finite geometry)",
                          skipped_nonphysical, static_cast<double>(umap::kMinBoxDepthM));
    }

    // Publish 3D bounding boxes message
    umap::BoundingBoxes3D bbox3D_msg;

    bbox3D_msg.header.stamp = stamp; // Use the same timestamp as the input images
    bbox3D_msg.header.frame_id = params_.camera_frame;
    bbox3D_msg.image_width = current_rgb_.cols;
    bbox3D_msg.image_height = current_rgb_.rows;


    for(size_t i = 0; i < boxes3D.size(); i++) {
        bbox3D_msg.box_ids.push_back(i);

        // Convert center coordinates and dimensions
        bbox3D_msg.x.push_back(boxes3D[i].x);
        bbox3D_msg.y.push_back(boxes3D[i].y);
        bbox3D_msg.z.push_back(boxes3D[i].z);

        bbox3D_msg.width.push_back(boxes3D[i].x_width);
        bbox3D_msg.height.push_back(boxes3D[i].y_width);
        bbox3D_msg.thickness.push_back(boxes3D[i].z_width);
        sensor_msgs::ImagePtr mask_msg = cv_bridge::CvImage(std_msgs::Header(), "mono8", box_masks[i]).toImageMsg();
        bbox3D_msg.mask.push_back(*mask_msg);

    }

    bbox_3D_pub_.publish(bbox3D_msg);
    // ROS_INFO("[umap module]Published 3D bounding boxes message with %zu boxes", boxes3D.size());

    // Publish 3D bounding boxes for Visualization
    visualization_msgs::MarkerArray marker_array;

    for (size_t i = 0; i<boxes3D.size(); i++) {
        visualization_msgs::Marker marker;
        marker.header.frame_id = params_.camera_frame;
        marker.header.stamp = ros::Time::now();
        marker.ns = "3D_bounding_boxes";
        marker.id = i;
        marker.type = visualization_msgs::Marker::CUBE;
        marker.action = visualization_msgs::Marker::ADD;

        // Set the position and size of the box
        marker.pose.position.x = boxes3D[i].z;
        marker.pose.position.y = -boxes3D[i].x;
        marker.pose.position.z = -boxes3D[i].y;

        // Orientation (identity quaternion)
        marker.pose.orientation.w = 1.0;
        marker.pose.orientation.x = 0.0;
        marker.pose.orientation.y = 0.0;
        marker.pose.orientation.z = 0.0;

        marker.scale.x = boxes3D[i].z_width;
        marker.scale.y = boxes3D[i].x_width;
        marker.scale.z = boxes3D[i].y_width;

        // Set color and transparency
        marker.color.r = 0.0f;
        marker.color.g = 1.0f;
        marker.color.b = 0.0f;
        marker.color.a = 0.5f; // semi-transparent

        marker.lifetime = ros::Duration(0.2);  // Exist lifetime

        // Add the marker to the array
        marker_array.markers.push_back(marker);
    }
    marker_pub_.publish(marker_array);
}
