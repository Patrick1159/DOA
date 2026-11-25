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
#include "udepth_thresh.h"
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

    // Item C (legacy/udepth_thresh = false only): ground plane from TF (camera -> params_.ground_frame at the image stamp), as v2 umapProcess
    tf2_ros::Buffer tf_buffer_;
    std::unique_ptr<tf2_ros::TransformListener> tf_listener_;
    ros::WallTime tf_fail_since_;
    bool tf_failing_ = false;
    bool visualize_ = true; // D1: publish u_map / RGB-box image / 3D markers (param umap_node/visualize); the box messages are published either way
    cv::Mat current_ground_mask_; // CV_8UC1, 255 = ground pixel (empty: nothing excluded)

public:
    umapProcess();


    std::vector<cv::Rect> bounding_box_U; // store 2D bboxes extracted from histogram (width, depth)
    std::vector<cv::Rect> bounding_box_HW; // store 2D bboxes extracted from depth image (height, width)
    std::vector<box3D> boxes3D; // store 3D boxes extracted from depth image (x, y, z, x_width, y_width, z_width) 

    int current_frame_ = 0;

    void syncCallback(const sensor_msgs::ImageConstPtr& depth_msg, const sensor_msgs::ImageConstPtr& rgb_msg); // Synchronized callback

    cv::Mat generateHistogramMatrix(const cv::Mat& depth_val);
    /// legacy/udepth_thresh = false: camera -> ground TF at header.stamp. false (and a loud log) if unavailable; shuts the node down after
    /// params_.tf_fatal_after_s without a transform (as v2).
    bool lookupGroundPlane(const std_msgs::Header& header, umap::udt::GroundPlane& ground);
    /// Ground mask of the depth image for the v2 scheme (image units -> metres by depth_factor); public for the unit test.
    void setGroundPlane(const cv::Mat& depth_val, const umap::udt::GroundPlane& ground);
    /// Point-of-interest threshold of histogram row `row`: v1.1 = threshold_point on the column fraction, legacy/udepth_thresh = false = metric slab count.
    float poiThreshold(int row) const;

    void applyGaussianBlur(cv::Mat& hist_matrix);
    UVbox merge_two_UVbox(UVbox father, UVbox son); // A part of generate 2Dbox from histogram(extract_bb)
    cv::Rect mergeRects(const cv::Rect& first, const cv::Rect& second) const;
    int computeAdaptiveMergeGap(const cv::Rect& first, const cv::Rect& second) const;
    bool shouldMergeUVBoxes(const cv::Rect& first, const cv::Rect& second) const;
    void mergeNearbyUVBoxes();

    void extract_bb(cv::Mat& hist_matrix);
    
    void extract_2DboxRGB(const ros::Time& stamp, const cv::Mat& depth_val);
    void visualize_rgb_bboxes(const ros::Time& stamp, const cv::Mat& depth_val);

    void extract_3Dbox(const ros::Time& stamp, const cv::Mat& depth_val);
    /// D1: RGB image with the current frame's 2D boxes (bounding_box_HW) drawn green; published on bbox_rgb_visualization. Call after the box messages are out.
    void publishRgbBoxVisualization(const ros::Time& stamp);
    /// D1: RViz MarkerArray of boxes3D; published on visualization/3D_bounding_boxes. Call after the box messages are out.
    void publishBoxMarkers();
    cv::Mat visualizeUmap(const cv::Mat& hist_matrix, const cv::Mat& depth_val);

private:
    cv::Mat extractRGBPointsInBox(const cv::Mat& depth_img, const cv::Mat& rgb_img, const box3D& box);
};

#endif // UMAP_PROCESS_H