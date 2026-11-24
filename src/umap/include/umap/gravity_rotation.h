/// @file gravity_rotation.h
/// @brief Per-frame rotation G = R(output frame <- gravity frame) used to define the Kalman process
///        noise Q in a gravity-aligned frame (z up) and rotate it into the filter's output frame.
///
/// One lookup per frame at the message stamp. If the frames are equal G = I (no TF needed). On a lookup
/// failure the last G is kept and a WARN is printed once; before the first success G = I (WARN once).
/// The first successful G is printed once (INFO).
#ifndef UMAP_GRAVITY_ROTATION_H
#define UMAP_GRAVITY_ROTATION_H

#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <geometry_msgs/TransformStamped.h>
#include <ros/ros.h>
#include <sstream>
#include <string>
#include <tf2_ros/buffer.h>

namespace umap {

class GravityRotation {
public:
    GravityRotation(const std::string& tag = "", const std::string& output_frame = "", const std::string& gravity_frame = "")
        : tag_(tag), output_(output_frame), gravity_(gravity_frame) {}

    /// Returns the current G (rotation taking gravity-frame vectors into the output frame).
    const Eigen::Matrix3d& update(tf2_ros::Buffer& buf, const ros::Time& stamp) {
        if (gravity_.empty() || gravity_ == output_) {
            if (!reported_) log_ok();
            return G_;
        }
        try {
            geometry_msgs::TransformStamped tf = buf.lookupTransform(output_, gravity_, stamp, ros::Duration(0.2));
            const auto& q = tf.transform.rotation;
            G_ = Eigen::Quaterniond(q.w, q.x, q.y, q.z).normalized().toRotationMatrix();
            have_ = true;
            if (!reported_) log_ok();
        } catch (const tf2::TransformException& ex) {
            if (!warned_) {
                ROS_WARN("[%s] gravity-frame TF lookup %s <- %s @ %.3f failed (%s): %s G, further failures are silent",
                         tag_.c_str(), output_.c_str(), gravity_.c_str(), stamp.toSec(), ex.what(),
                         have_ ? "keeping the last" : "using identity");
                warned_ = true;
            }
        }
        return G_;
    }
    const Eigen::Matrix3d& G() const { return G_; }

private:
    void log_ok() {
        std::ostringstream os;
        os << G_.format(Eigen::IOFormat(4, 0, ", ", "; ", "", "", "[", "]"));
        ROS_INFO("[%s] gravity frame '%s' -> output frame '%s': G = R(out <- grav) = %s", tag_.c_str(), gravity_.c_str(),
                 output_.c_str(), os.str().c_str());
        reported_ = true;
    }
    std::string tag_, output_, gravity_;
    Eigen::Matrix3d G_ = Eigen::Matrix3d::Identity();
    bool have_ = false, warned_ = false, reported_ = false;
};

}  // namespace umap
#endif
