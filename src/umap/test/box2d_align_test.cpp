// Unit tests of the 2-D box alignment of the coarse node (box2d_align.h): regression of the SIGSEGV of 2026-11-25 (coarse_match, null read in
// std::vector<uint32_t>::push_back(const uint32_t&) of curr_boxes2D_raw_ x/y/width/height).
//  - well-formed 2-D message: the kept entries, in kept order (unchanged behaviour)
//  - empty 2-D message (the 3-D message was handled before its 2-D message): one zero entry per kept detection, no read of an empty array
//  - 2-D message shorter than the kept index (stale previous frame) or with only some arrays filled: padded, indices stay aligned
//  - at0 never reads out of range
#include <gtest/gtest.h>
#include <umap/box2d_align.h>

#include <vector>

using umap::box2d::at0;
using umap::box2d::pickKept;
using V = std::vector<uint32_t>;
using K = std::vector<size_t>;

TEST(Box2dAlign, WellFormedIsThePlainReindex) {
    const V x = {10, 20, 30, 40};
    EXPECT_EQ(pickKept(x, K{0, 2, 3}), (V{10, 30, 40}));
    EXPECT_EQ(pickKept(x, K{}), V{});
}

TEST(Box2dAlign, EmptyMessageGivesOneZeroPerKeptDetection) {
    const V empty;
    EXPECT_EQ(pickKept(empty, K{0}), (V{0}));
    EXPECT_EQ(pickKept(empty, K{1, 4}), (V{0, 0}));
    EXPECT_EQ(pickKept(empty, K{}).size(), 0u);
}

TEST(Box2dAlign, ShortMessageIsPaddedAndStaysAligned) {
    const V x = {5, 6};
    const V out = pickKept(x, K{0, 1, 2, 5});   // the stale message holds only two boxes
    EXPECT_EQ(out, (V{5, 6, 0, 0}));
    EXPECT_EQ(out.size(), 4u);                  // one entry per kept detection: every later index into it is valid
}

TEST(Box2dAlign, ArraysOfDifferentLengthAreEachAligned) {
    // x filled, y / width / height empty: before the fix x was guarded, the other three were read at an index of an empty array
    const V x = {1, 2, 3}, y, w, h;
    const K kept = {0, 1};
    EXPECT_EQ(pickKept(x, kept).size(), kept.size());
    EXPECT_EQ(pickKept(y, kept).size(), kept.size());
    EXPECT_EQ(pickKept(w, kept).size(), kept.size());
    EXPECT_EQ(pickKept(h, kept).size(), kept.size());
}

TEST(Box2dAlign, At0IsBoundsChecked) {
    const V v = {7, 8};
    EXPECT_EQ(at0(v, 1), 8u);
    EXPECT_EQ(at0(v, 2), 0u);
    EXPECT_EQ(at0(V{}, 0), 0u);
}

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
