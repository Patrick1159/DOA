// Unit test of legacy/udepth_thresh (item C): true = v1.1 column-normalised fraction threshold, false = v2 metric slab-count threshold + ground removal.
// Part 1 (ROS-free, udepth_thresh.h): threshold formula, row depth, ground plane of the optical frame, ground mask, count histogram.
// Part 2 (needs a ROS master, else SKIPPED like merge_test): the same synthetic scene (a person at 5.5 m in front of a tall wall at 6.95 m, floor in view,
//   camera 0.55 m above the floor, fx = fy = 337.2, 175 bins over 7 m) through umapProcess::generateHistogramMatrix / applyGaussianBlur / extract_bb:
//   the v1.1 fraction threshold loses the person (the column's valid count holds the floor and the wall), the v2 scheme finds it.
#include <gtest/gtest.h>
#include <ros/ros.h>
#include <umap/umapProcess.h>
#include <umap/legacy_flags.h>
#include <umap/udepth_thresh.h>

namespace {
const float kFx = 337.2f, kFy = 337.2f, kPx = 320.5f, kPy = 240.5f, kCamH = 0.55f;
bool g_master = false;

// ground<-camera for an optical frame (z forward, x right, y down) in a z-up frame whose x points forward: z_up = -y_cam. Quaternion (-.5,.5,-.5,.5).
umap::udt::GroundPlane opticalGround(double cam_height) {
    return umap::udt::groundPlaneFromTf(-0.5, 0.5, -0.5, 0.5, cam_height, 0.0);
}

// person columns [290, 350) at 5.5 m with heights 0..1.7 m, wall at 6.95 m up to the image top, floor elsewhere, NaN for floor beyond the wall.
cv::Mat sceneDepth() {
    cv::Mat d(480, 640, CV_32F, cv::Scalar(std::numeric_limits<float>::quiet_NaN()));
    for (int v = 0; v < 480; ++v)
        for (int u = 0; u < 640; ++u) {
            float z = std::numeric_limits<float>::quiet_NaN();
            if (v > kPy) {
                const float zf = kFy * kCamH / (v - kPy);          // floor
                z = zf < 6.95f ? zf : 6.95f;                        // beyond the wall plane the pixel sees the wall
            } else {
                z = 6.95f;                                          // wall above the horizon
            }
            if (u >= 290 && u < 350) {                              // person: height h(v) = kCamH - (v - py) * 5.5 / fy in [0, 1.7]
                const float h = kCamH - (v - kPy) * 5.5f / kFy;
                if (h >= 0.f && h <= 1.7f) z = 5.5f;
                else if (h < 0.f) {                                 // below the person's feet: the floor (nearer than the person)
                    const float zf = kFy * kCamH / (v - kPy);
                    z = zf < 6.95f ? zf : 6.95f;
                }
            }
            d.at<float>(v, u) = z;
        }
    return d;
}

int boxesAtPerson(umapProcess& u) {
    int n = 0;
    for (const cv::Rect& b : u.bounding_box_U) {
        const int row_person = static_cast<int>(5.5f / 0.04f);
        const bool rows = b.y <= row_person + 9 && b.y + b.height >= row_person - 9;
        const bool cols = b.x < 350 && b.x + b.width > 290;
        if (rows && cols) ++n;
    }
    return n;
}

void setParams() {
    ros::param::set("/umap_node/hist_size", 175);
    ros::param::set("/umap_node/min_dist", 0);
    ros::param::set("/umap_node/max_dist", 7);          // read as int, as in arena_v11.yaml
    ros::param::set("/umap_node/depth_factor", 1.0);
    ros::param::set("/umap_node/threshold_point", 0.03);
    ros::param::set("/umap_node/threshold_line", 2.0);
    ros::param::set("/umap_node/min_length_line", 18);
    ros::param::set("/umap_node/enable_horizontal_merge", false);
    ros::param::set("/umap_node/camera/fx", 337.2);
    ros::param::set("/umap_node/camera/fy", 337.2);
    ros::param::set("/umap_node/camera/px", 320.5);
    ros::param::set("/umap_node/camera/py", 240.5);
}
}  // namespace

TEST(UdepthThresh, DefaultIsTrue) { EXPECT_TRUE(umap::legacy::Flags().udepth_thresh); }

TEST(UdepthThresh, PoiThresholdIsMetric) {
    // T_POI = fy * 0.3 / z: 25.3 px at 4 m, 20.2 px at 5 m, 14.45 px at 7 m (calib_funnel item 3)
    EXPECT_NEAR(umap::udt::poiThresholdCount(4.0f, kFy, 0.3f), 25.29f, 0.01f);
    EXPECT_NEAR(umap::udt::poiThresholdCount(5.0f, kFy, 0.3f), 20.232f, 0.01f);
    EXPECT_NEAR(umap::udt::poiThresholdCount(7.0f, kFy, 0.3f), 14.451f, 0.01f);
    EXPECT_FLOAT_EQ(umap::udt::poiThresholdCount(0.f, kFy, 0.3f), kFy * 0.3f / 1e-3f);   // z floored at 1e-3 m
}

TEST(UdepthThresh, RowDepthInMetres) {
    EXPECT_NEAR(umap::udt::rowDepthM(100, 175, 0.f, 7.f, 1.f), 4.02f, 1e-4f);              // Arena: 0.04 m bins
    EXPECT_NEAR(umap::udt::rowDepthM(100, 250, 0.f, 4500.f, 1000.f), 1.809f, 1e-4f);       // dev bag: 18 mm bins in millimetres
}

TEST(UdepthThresh, GroundPlaneOfOpticalFrame) {
    const umap::udt::GroundPlane g = opticalGround(kCamH);
    ASSERT_TRUE(g.valid);
    EXPECT_NEAR(g.r[0], 0.0, 1e-12);
    EXPECT_NEAR(g.r[1], -1.0, 1e-12);
    EXPECT_NEAR(g.r[2], 0.0, 1e-12);
    EXPECT_NEAR(g.t_z, kCamH, 1e-12);
    EXPECT_FALSE(umap::udt::groundPlaneFromTf(0, 0, 0, 0, 0.5).valid);            // zero quaternion
    EXPECT_NEAR(umap::udt::groundPlaneFromTf(-0.5, 0.5, -0.5, 0.5, 0.0, -0.73).t_z, 0.73, 1e-12);   // ground_z_offset moves the plane
}

TEST(UdepthThresh, GroundMaskMarksFloorOnly) {
    const cv::Mat d = sceneDepth();
    const cv::Mat m = umap::udt::groundMask(d, 1.0f, kFx, kFy, kPx, kPy, opticalGround(kCamH), 0.10f);
    // floor pixel of row 400 (z = 337.2 * 0.55 / 159.5 = 1.163 m, height 0 above floor): ground
    EXPECT_EQ(m.at<uchar>(400, 100), 255);
    // person pixel at height 1.0 m (row = 240.5 + 337.2 * (0.55 - 1.0) / 5.5 = 212.9): not ground
    EXPECT_EQ(m.at<uchar>(213, 320), 0);
    // person pixel at height 0.05 m (row = 240.5 + 337.2 * 0.5 / 5.5 = 271.2): below ground_z_max, ground
    EXPECT_EQ(m.at<uchar>(271, 320), 255);
    // wall pixel at 1.5 m height: not ground; NaN pixel: not ground
    EXPECT_EQ(m.at<uchar>(100, 100), 0);
    // depth in millimetres with depth_scale 1/1000 gives the same mask
    cv::Mat dmm = d * 1000.f;
    const cv::Mat m2 = umap::udt::groundMask(dmm, 0.001f, kFx, kFy, kPx, kPy, opticalGround(kCamH), 0.10f);
    EXPECT_EQ(cv::countNonZero(m != m2), 0);
}

TEST(UdepthThresh, CountHistogramExcludesGroundAndKeepsCounts) {
    cv::Mat d(10, 3, CV_32F, cv::Scalar(2.01f));        // all pixels in bin 50 of a 0..7 m, 175-bin map
    d.at<float>(0, 1) = std::numeric_limits<float>::quiet_NaN();
    d.at<float>(1, 1) = 8.0f;                           // beyond max
    cv::Mat gm = cv::Mat::zeros(10, 3, CV_8UC1);
    gm.at<uchar>(2, 2) = 255; gm.at<uchar>(3, 2) = 255;
    const cv::Mat h = umap::udt::countHistogram(d, gm, 175, 0.f, 7.f);
    EXPECT_FLOAT_EQ(h.at<float>(50, 0), 10.f);
    EXPECT_FLOAT_EQ(h.at<float>(50, 1), 8.f);           // NaN and out-of-range dropped
    EXPECT_FLOAT_EQ(h.at<float>(50, 2), 8.f);           // two ground pixels dropped
    EXPECT_FLOAT_EQ(h.at<float>(51, 0), 0.f);
    const cv::Mat h0 = umap::udt::countHistogram(d, cv::Mat(), 175, 0.f, 7.f);   // empty mask: nothing excluded
    EXPECT_FLOAT_EQ(h0.at<float>(50, 2), 10.f);
}

TEST(UdepthThresh, ScaleToSlabCount) {
    cv::Mat h(2, 2, CV_32F, cv::Scalar(2.f));
    umap::udt::scaleToSlabCount(h);
    EXPECT_FLOAT_EQ(h.at<float>(1, 1), 18.f);
}

TEST(UdepthThreshSynthetic, FractionLosesPersonCountFindsIt) {
    if (!g_master) { std::printf("[udepth_thresh_test] no ROS master: SKIPPED (start roscore to run)\n"); return; }
    setParams();
    umapProcess u;
    const cv::Mat d = sceneDepth();
    // v1.1 (default): person fraction = ~105 / (105 + 205 floor + 170 wall) / 9 ~ 0.024 < 0.03
    umap::legacy::flags().udepth_thresh = true;
    {
        cv::Mat h = u.generateHistogramMatrix(d);
        u.applyGaussianBlur(h);
        u.extract_bb(h);
        EXPECT_EQ(boxesAtPerson(u), 0);
        EXPECT_FLOAT_EQ(u.poiThreshold(137), 0.03f);
    }
    // v2 scheme: ground from the TF-equivalent plane, slab count ~90 >= 337.2 * 0.3 / 5.5 = 18.4
    umap::legacy::flags().udepth_thresh = false;
    {
        u.setGroundPlane(d, opticalGround(kCamH));
        cv::Mat h = u.generateHistogramMatrix(d);
        u.applyGaussianBlur(h);
        EXPECT_GT(h.at<float>(137, 320), 80.f);
        EXPECT_LT(h.at<float>(137, 320), 105.f);
        EXPECT_NEAR(u.poiThreshold(137), kFy * 0.3f / (137.5f * 0.04f), 1e-3f);
        u.extract_bb(h);
        EXPECT_GE(boxesAtPerson(u), 1);
    }
    umap::legacy::flags().udepth_thresh = true;
}

int main(int argc, char** argv) {
    ros::init(argc, argv, "udepth_thresh_test");
    g_master = ros::master::check();
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
