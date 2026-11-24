#ifndef UMAP_PROCESS_H
#define UMAP_PROCESS_H
/*
@file: umapProcess.h
@brief: Header file for umapProcess.cpp
@description: Depth image processing: 
    1. Generate histogram matrix from depth image
    2. Apply Gaussian blur to histogram matrix
    3. Extract 2D bounding boxes(bb) from histogram matrix
    4. Extract 3D boxes from depth image
*/
#include "umapType.h"
#include "params.h"
#include "umap_core.h"
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>
#include <message_filters/subscriber.h>
#include <message_filters/synchronizer.h>
#include <message_filters/sync_policies/approximate_time.h>
#include <message_filters/sync_policies/exact_time.h>

class umapProcess {
private:
    ros::NodeHandle nh_;
    message_filters::Subscriber<sensor_msgs::Image> depth_sub_;
    message_filters::Subscriber<sensor_msgs::Image> rgb_sub_;

    ros::Publisher bbox_2D_pub_; // LS + BR + width + height for downflow job (框框数据，自定义信息)
    ros::Publisher rgb_bbox_pub_; // RGB + bboxes (only for visualization)

    ros::Publisher u_map_pub_;

    ros::Publisher bbox_3D_pub_;
    ros::Publisher marker_pub_;
    ros::Publisher nonground_pub_;  // static channel: non-ground depth points (marking + clearing), camera frame
    ros::Publisher ground_pub_;     // static channel: ground depth points (clearing only), camera frame


    // Define synchronization policy (ApproximateTime or ExactTime)
    typedef message_filters::sync_policies::ApproximateTime<sensor_msgs::Image, sensor_msgs::Image> SyncPolicy;
    // typedef message_filters::sync_policies::ExactTime<sensor_msgs::Image, sensor_msgs::Image> SyncPolicy;

    typedef message_filters::Synchronizer<SyncPolicy> Sync;
    std::shared_ptr<Sync> sync_;

    // Load parameters
    umapParams params_;

    // Image DATA
    cv::Mat current_rgb_;
    cv::Mat current_depth_;
    std::mutex rgb_mutex_;
    std::mutex depth_mutex_;
    
    std::map<int, std::vector<TrackedCentroid>> centroid_history_; // bbox_id -> history

    // Ground plane from TF (camera -> params_.ground_frame at the image stamp)
    tf2_ros::Buffer tf_buffer_;
    std::unique_ptr<tf2_ros::TransformListener> tf_listener_;
    ros::WallTime tf_fail_since_;
    bool tf_failing_ = false;
    cv::Mat current_ground_mask_; // CV_8UC1, 255 = ground pixel (empty if ground removal is off)

public:
    umapProcess();


    std::vector<cv::Rect> bounding_box_U; // store 2D bboxes extracted from histogram (width, depth)
    std::vector<cv::Rect> bounding_box_HW; // store 2D bboxes extracted from depth image (height, width)
    std::vector<umap::UVContinuation> cont_U_; // U-map continuation flags, aligned with bounding_box_U (V6)
    std::vector<box3D> boxes3D; // store 3D boxes extracted from depth image (x, y, z, x_width, y_width, z_width) 

    int current_frame_ = 0;

    void syncCallback(const sensor_msgs::ImageConstPtr& depth_msg, const sensor_msgs::ImageConstPtr& rgb_msg); // Synchronized callback

    cv::Mat generateHistogramMatrix(const cv::Mat& depth_val);

    void applyGaussianBlur(cv::Mat& hist_matrix);

    /// Camera -> ground TF at `header.stamp`. Returns false (and logs loudly) if unavailable;
    /// shuts the node down after params_.tf_fatal_after_s without a transform.
    bool lookupGroundPlane(const std_msgs::Header& header, umap::GroundPlane& ground);

    void extract_bb(cv::Mat& hist_matrix); // U-map boxes (umap_core.h: extractUVBoxes)
    
    void extract_2DboxRGB(const ros::Time& stamp, const cv::Mat& depth_val);
    void visualize_rgb_bboxes(const ros::Time& stamp, const cv::Mat& depth_val);

    void extract_3Dbox(const ros::Time& stamp, const cv::Mat& depth_val);
    cv::Mat visualizeUmap(const cv::Mat& hist_matrix, const cv::Mat& depth_val);

private:
    void publishStaticCloud(const std_msgs::Header& header, const cv::Mat& depth_val);
    cv::Mat extractRGBPointsInBox(const cv::Mat& depth_img, const cv::Mat& rgb_img, const box3D& box);
};

#endif // UMAP_PROCESS_H