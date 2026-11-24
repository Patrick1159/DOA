// Unit test of the legacy/merge switch of the U-depth extractor (umap_extract): true = mergeNearbyUVBoxes joins nearby U-map boxes (as shipped),
// false = the boxes are left as they are (no horizontal merge, as the v2 extractor). Constructing umapProcess needs a running ROS master (start
// roscore first; without one the test prints a notice and exits 0 without testing). The parameter server is empty, so the merge parameters are
// the defaults (merge_horizontal_gap 30, adaptive 20..100, vertical overlap ratio 0.3), which the boxes below satisfy.
#include <gtest/gtest.h>
#include <ros/ros.h>
#include <umap/umapProcess.h>
#include <umap/legacy_flags.h>

namespace {
void setBoxes(umapProcess& u) {
    u.bounding_box_U.clear();
    u.bounding_box_U.push_back(cv::Rect(10, 100, 20, 40));    // right edge 30
    u.bounding_box_U.push_back(cv::Rect(32, 100, 20, 40));    // gap 2 px, same rows
    u.bounding_box_U.push_back(cv::Rect(400, 10, 20, 40));    // far away, must never merge
}
}  // namespace

TEST(LegacyMerge, DefaultIsTrue) {
    EXPECT_TRUE(umap::legacy::Flags().merge);
}

TEST(LegacyMerge, TrueMergesNearbyBoxes) {
    umapProcess u;
    umap::legacy::flags().merge = true;
    setBoxes(u);
    u.mergeNearbyUVBoxes();
    ASSERT_EQ(u.bounding_box_U.size(), 2u);
    EXPECT_EQ(u.bounding_box_U[0], cv::Rect(10, 100, 42, 40));    // union of the two near boxes
    EXPECT_EQ(u.bounding_box_U[1], cv::Rect(400, 10, 20, 40));
}

TEST(LegacyMerge, FalseKeepsBoxesUntouched) {
    umapProcess u;
    umap::legacy::flags().merge = false;
    setBoxes(u);
    u.mergeNearbyUVBoxes();
    ASSERT_EQ(u.bounding_box_U.size(), 3u);
    EXPECT_EQ(u.bounding_box_U[0], cv::Rect(10, 100, 20, 40));
    EXPECT_EQ(u.bounding_box_U[1], cv::Rect(32, 100, 20, 40));
    EXPECT_EQ(u.bounding_box_U[2], cv::Rect(400, 10, 20, 40));
    umap::legacy::flags().merge = true;
}

int main(int argc, char** argv) {
    ros::init(argc, argv, "merge_test");
    if (!ros::master::check()) {
        std::printf("[merge_test] no ROS master: SKIPPED (start roscore to run)\n");
        return 0;
    }
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
