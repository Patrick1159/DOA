// Offline replay of the U-depth detector (umap/umap_core.h) on the depth stream of a recorded bag.
// No ROS master: reads the bag with the rosbag C++ API, builds the TF buffer from /tf + /tf_static, decodes
// sensor_msgs/CompressedImage "32FC1; compressedDepth png" (compressed_depth_image_transport format) and runs
// umap::detect() with the same parameters as the live umap_extract node.
//
// Build (inside scot:noetic, ROS sourced):
//   g++ -std=c++14 -O2 -I<umap>/include -I/opt/ros/noetic/include $(pkg-config --cflags opencv4) umap_replay.cpp \
//     -o umap_replay -L/opt/ros/noetic/lib -lrosbag -lrosbag_storage -lroscpp_serialization -lrostime -lcpp_common \
//     -ltf2 -lconsole_bridge -lboost_system -lboost_filesystem $(pkg-config --libs opencv4) -Wl,-rpath,/opt/ros/noetic/lib
// Run:
//   umap_replay BAG OUT_DIR [key=value ...]
//   keys: min_height_m, min_thickness_m, min_width_m, floor_px, max_dist, hist_size, ground_removal (0/1), ground_z_max, fx, fy, px, py,
//         depth_topic, ground_frame
// Writes OUT_DIR/detections.csv (same columns as the scot_bench detections.csv: t,det_id,cx,cy,cz,x,y,z,width,height,
// thickness; x,y,z in ground_frame, plus peak = max smoothed slab count inside the U-box, d_front) and
// OUT_DIR/frames.csv (t, n_det, n_ground_px, n_valid_px).
#include <umap/umap_core.h>

#include <opencv2/imgcodecs.hpp>

#include <rosbag/bag.h>
#include <rosbag/view.h>
#include <sensor_msgs/CameraInfo.h>
#include <sensor_msgs/CompressedImage.h>
#include <tf2/buffer_core.h>
#include <tf2/exceptions.h>
#include <tf2/LinearMath/Matrix3x3.h>
#include <tf2/LinearMath/Transform.h>
#include <tf2/LinearMath/Quaternion.h>
#include <tf2_msgs/TFMessage.h>

#include <cstdio>
#include <cstdlib>
#include <limits>
#include <cstring>
#include <map>
#include <string>

static bool decodeCompressedDepth(const sensor_msgs::CompressedImage& m, cv::Mat& out) {
    // ConfigHeader { int32 format; float depthParam[2]; } followed by the PNG stream
    if (m.data.size() < 12) return false;
    int32_t fmt;
    float dp[2];
    std::memcpy(&fmt, &m.data[0], 4);
    std::memcpy(dp, &m.data[4], 8);
    (void)fmt;
    std::vector<uchar> png(m.data.begin() + 12, m.data.end());
    cv::Mat raw = cv::imdecode(png, cv::IMREAD_UNCHANGED);
    if (raw.empty() || raw.type() != CV_16UC1) return false;
    out.create(raw.size(), CV_32F);
    for (int v = 0; v < raw.rows; ++v)
        for (int u = 0; u < raw.cols; ++u) {
            const uint16_t q = raw.at<uint16_t>(v, u);
            out.at<float>(v, u) = q ? dp[0] / (static_cast<float>(q) - dp[1]) : std::numeric_limits<float>::quiet_NaN();
        }
    return true;
}

int main(int argc, char** argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: umap_replay BAG OUT_DIR [key=value ...]\n"); return 2; }
    const std::string bag_path = argv[1], out_dir = argv[2];
    std::map<std::string, std::string> kv;
    for (int i = 3; i < argc; ++i) {
        const std::string a = argv[i];
        const size_t e = a.find('=');
        if (e == std::string::npos) { std::fprintf(stderr, "bad arg %s\n", a.c_str()); return 2; }
        kv[a.substr(0, e)] = a.substr(e + 1);
    }
    auto num = [&](const char* k, double d) { auto it = kv.find(k); return it == kv.end() ? d : std::atof(it->second.c_str()); };
    auto str = [&](const char* k, const std::string& d) { auto it = kv.find(k); return it == kv.end() ? d : it->second; };

    // Parameters: Arena simulation.yaml + arena_perception.yaml (the live configuration) unless overridden.
    umapParams p;
    p.min_height_m = static_cast<float>(num("min_height_m", 0.30));
    p.min_thickness_m = static_cast<float>(num("min_thickness_m", 0.40));
    p.min_dist = 0.f;
    p.fx = static_cast<float>(num("fx", 337.2)); p.fy = static_cast<float>(num("fy", 337.2));
    p.px = static_cast<float>(num("px", 320.5)); p.py = static_cast<float>(num("py", 240.5));
    p.max_dist = static_cast<float>(num("max_dist", 7.0));
    p.hist_size = static_cast<int>(num("hist_size", 175));
    p.min_width_m = static_cast<float>(num("min_width_m", 0.20));
    p.min_length_floor_px = static_cast<int>(num("floor_px", 4));
    p.ground_removal = num("ground_removal", 1) != 0;
    p.ground_z_max = static_cast<float>(num("ground_z_max", 0.10));
    if (num("legacy", 0) != 0) {
        std::fprintf(stderr, "legacy=1 was removed: the pre-2026-11-07 detector (normalised histogram + threshold_point) is gone; "
                             "its replay output is kept in ~/SCOT/runs/umap-replay-20261107-b/*_old\n");
        return 2;
    }
    const std::string depth_topic = str("depth_topic", "/jackal/rgbd/depth/cdepth/compressedDepth");
    const std::string ground_frame = str("ground_frame", "odom");

    // pass 1: TF
    tf2::BufferCore tfb(ros::Duration(10000.0));
    rosbag::Bag bag(bag_path);
    {
        rosbag::View vw(bag, rosbag::TopicQuery(std::vector<std::string>{"/tf", "/tf_static"}));
        for (const auto& m : vw) {
            auto tm = m.instantiate<tf2_msgs::TFMessage>();
            if (!tm) continue;
            const bool st = m.getTopic() == "/tf_static";
            for (const auto& t : tm->transforms) tfb.setTransform(t, "bag", st);
        }
    }
    std::string dir = "mkdir -p " + out_dir;
    if (std::system(dir.c_str()) != 0) return 2;
    FILE* fd = std::fopen((out_dir + "/detections.csv").c_str(), "w");
    FILE* ff = std::fopen((out_dir + "/frames.csv").c_str(), "w");
    std::fprintf(fd, "t,det_id,cx,cy,cz,x,y,z,width,height,thickness,peak,row_near_m\n");
    std::fprintf(ff, "t,n_det,n_ground_px,n_valid_px\n");
    std::fprintf(stderr, "params: max_dist %.1f hist %d min_width_m %.2f floor %d ground %d min_height_m %.2f fx %.1f\n",
                 p.max_dist, p.hist_size, p.min_width_m, p.min_length_floor_px, (int)p.ground_removal, p.min_height_m, p.fx);

    int n_frames = 0, n_skipped = 0, n_det_total = 0;
    rosbag::View vw(bag, rosbag::TopicQuery(std::vector<std::string>{depth_topic}));
    for (const auto& m : vw) {
        auto im = m.instantiate<sensor_msgs::CompressedImage>();
        if (!im) continue;
        cv::Mat depth;
        if (!decodeCompressedDepth(*im, depth)) { ++n_skipped; continue; }
        umap::GroundPlane ground;
        tf2::Transform T;
        try {
            auto ts = tfb.lookupTransform(ground_frame, im->header.frame_id, im->header.stamp);
            const auto& q = ts.transform.rotation;
            const auto& t = ts.transform.translation;
            ground = umap::groundPlaneFromTf(q.x, q.y, q.z, q.w, t.z);
            T = tf2::Transform(tf2::Quaternion(q.x, q.y, q.z, q.w), tf2::Vector3(t.x, t.y, t.z));
        } catch (const tf2::TransformException& e) {
            std::fprintf(stderr, "TF missing at %.3f: %s\n", im->header.stamp.toSec(), e.what());
            ++n_skipped;
            continue;
        }
        cv::Mat hist, gm;
        std::vector<cv::Rect> boxes_U;
        // replicate detect() but keep per-box U-map info
        if (p.ground_removal) gm = umap::groundMask(depth, p.fx, p.fy, p.px, p.py, ground, p.ground_z_max);
        hist = umap::generateHistogram(depth, gm, p);
        umap::blurHistogram(hist);
        boxes_U = umap::extractUVBoxes(hist, p);
        int n_ground = gm.empty() ? 0 : cv::countNonZero(gm), n_valid = 0, n_det = 0;
        for (int v = 0; v < depth.rows; ++v)
            for (int u = 0; u < depth.cols; ++u) {
                const float z = depth.at<float>(v, u);
                if (std::isfinite(z) && z > p.min_dist && z < p.max_dist) ++n_valid;
            }
        int id = 0;
        for (const cv::Rect& bb : boxes_U) {
            umap::BoxMembers mem;
            if (!umap::boxMembers(depth, gm, bb, p, mem)) continue;
            const float dn = mem.d_front;
            umap::BoxGeometry g;
            if (!umap::boxGeometryFromUVBox(bb.x, bb.width, mem.y_up, mem.y_down, dn / p.depth_factor,
                                            (mem.d_front + mem.thickness) / p.depth_factor, p.fx, p.fy, p.px, p.py, g))
                continue;
            double peak = 0;
            cv::Rect r = bb & cv::Rect(0, 0, hist.cols, hist.rows);
            if (r.area() > 0) cv::minMaxLoc(hist(r), nullptr, &peak);
            const tf2::Vector3 w = T * tf2::Vector3(g.x, g.y, g.z);
            std::fprintf(fd, "%.3f,%d,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.4f,%.4f,%.4f,%.4f,%.3f\n", im->header.stamp.toSec(), id++,
                         g.x, g.y, g.z, w.x(), w.y(), w.z(), g.x_width, g.y_width, g.z_width, peak, dn);
            ++n_det;
        }
        std::fprintf(ff, "%.3f,%d,%d,%d\n", im->header.stamp.toSec(), n_det, n_ground, n_valid);
        n_det_total += n_det;
        ++n_frames;
    }
    std::fclose(fd);
    std::fclose(ff);
    std::fprintf(stderr, "frames %d (skipped %d), detections %d (%.2f / frame)\n", n_frames, n_skipped, n_det_total,
                 n_frames ? double(n_det_total) / n_frames : 0.0);
    return 0;
}
