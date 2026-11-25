// Unit tests of the id association of the segmentation-first front end (external_ids.h, T12):
//  - detections are paired to the tracker holding their id, whatever the order of trackers and detections
//  - a detection whose id no tracker holds is unmatched (it births a tracker with that id)
//  - a tracker without a detection is simply not in the pairs (it coasts)
//  - a duplicate detection id in one frame is paired / born once
//  - a tracker removed by age and an id that reappears: the id is unmatched, so a NEW tracker object is born (latch and KF state are lost)
// The header is ROS-free; no roscore is needed.
#include <gtest/gtest.h>
#include <umap/external_ids.h>

#include <algorithm>
#include <vector>

using umap::extids::IdPairing;
using umap::extids::pairsById;
using Pairs = std::vector<std::pair<int, int>>;

TEST(ExternalIds, PairsById) {
    const std::vector<int> trk = {7, 3, 11};          // tracker idx 0,1,2
    const std::vector<int> det = {11, 7, 3};          // detection idx 0,1,2 in another order
    const IdPairing p = pairsById(trk, det);
    EXPECT_EQ(p.pairs, (Pairs{{2, 0}, {0, 1}, {1, 2}}));
    EXPECT_TRUE(p.unmatched.empty());
}

TEST(ExternalIds, UnmatchedIdIsABirthWithThatId) {
    const std::vector<int> trk = {1, 2};
    const std::vector<int> det = {2, 40, 1, 41};
    const IdPairing p = pairsById(trk, det);
    EXPECT_EQ(p.pairs, (Pairs{{1, 0}, {0, 2}}));
    EXPECT_EQ(p.unmatched, (std::vector<int>{1, 3}));  // detection idx 1 (id 40) and 3 (id 41) birth
}

TEST(ExternalIds, TrackerWithoutDetectionCoasts) {
    const std::vector<int> trk = {5, 6, 8};
    const std::vector<int> det = {6};
    const IdPairing p = pairsById(trk, det);
    EXPECT_EQ(p.pairs, (Pairs{{1, 0}}));               // trackers 0 and 2 are not paired
    EXPECT_TRUE(p.unmatched.empty());
}

TEST(ExternalIds, NoTrackersAllDetectionsBirth) {
    const IdPairing p = pairsById({}, {9, 4, 9, 2});
    EXPECT_TRUE(p.pairs.empty());
    EXPECT_EQ(p.unmatched, (std::vector<int>{0, 1, 3}));  // the second 9 is a duplicate and dropped
}

TEST(ExternalIds, EmptyDetections) {
    const IdPairing p = pairsById({1, 2}, {});
    EXPECT_TRUE(p.pairs.empty());
    EXPECT_TRUE(p.unmatched.empty());
}

TEST(ExternalIds, DuplicateDetectionIdPairedOnce) {
    const IdPairing p = pairsById({3}, {3, 3});
    EXPECT_EQ(p.pairs, (Pairs{{0, 0}}));
    EXPECT_TRUE(p.unmatched.empty());
}

TEST(ExternalIds, RemovedIdReappearsAsNewTracker) {
    std::vector<int> trk = {1, 2};
    // id 2 is removed by age (the coarse node erases the tracker)
    trk.erase(std::remove(trk.begin(), trk.end(), 2), trk.end());
    const IdPairing p = pairsById(trk, {1, 2});
    EXPECT_EQ(p.pairs, (Pairs{{0, 0}}));
    EXPECT_EQ(p.unmatched, (std::vector<int>{1}));     // id 2 births a new tracker object with id 2 (latch lost, by design)
}

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
