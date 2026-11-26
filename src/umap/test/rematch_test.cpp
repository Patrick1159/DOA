// Unit tests of the pure logic of the re-match interface (rematch_pool.h, rematch/enable):
//  - lost-track pool: expiry at T_lost; the coarse pool takes latched trackers only
//  - reach-disk gate: boundary inside, grows with the gap
//  - thresholded assignment: cos_thresh 2.0 accepts nothing; max cos among feasible pairs; an infeasible pair is never chosen; one-to-one
//  - EMA feature: stays unit-norm, ignores non-clean boxes, placeholder (non-384-d) features are neither stored over a real one nor comparable
//  - clean-box test, link map
#include <gtest/gtest.h>
#include <umap/rematch_pool.h>

#include <cmath>
#include <vector>

using namespace umap::rematch;

namespace {
std::vector<float> unit(size_t hot, size_t dim = kFeatDim) {
    std::vector<float> f(dim, 0.0f);
    f[hot % dim] = 1.0f;
    return f;
}
double norm(const std::vector<float>& f) {
    double s = 0;
    for (float v : f) s += static_cast<double>(v) * v;
    return std::sqrt(s);
}
}  // namespace

TEST(RematchPool, ExpiryAtTLost) {
    LostPool<LostPoint> pool;
    pool.add(LostPoint{1, 0, 0, 0}, 10.0);
    pool.add(LostPoint{2, 0, 0, 0}, 12.0);
    EXPECT_EQ(pool.expire(15.0, 5.0), 0u);   // age 5.0 and 3.0: exactly T_lost is still held
    EXPECT_EQ(pool.size(), 2u);
    EXPECT_EQ(pool.expire(15.01, 5.0), 1u);  // id 1 is older than T_lost
    ASSERT_EQ(pool.size(), 1u);
    EXPECT_EQ(pool.items()[0].obj.id, 2);
    EXPECT_EQ(pool.expire(100.0, 5.0), 1u);
    EXPECT_TRUE(pool.empty());
}

TEST(RematchPool, UnlatchedIsNeverPooled) {
    LostPool<LostPoint> pool;
    EXPECT_FALSE(poolIfLatched(pool, false, LostPoint{7, 1, 2, 0}, 3.0));
    EXPECT_EQ(pool.size(), 0u);
    EXPECT_TRUE(poolIfLatched(pool, true, LostPoint{8, 1, 2, 0}, 3.0));
    ASSERT_EQ(pool.size(), 1u);
    EXPECT_EQ(pool.items()[0].obj.id, 8);
    EXPECT_DOUBLE_EQ(pool.items()[0].t_last, 3.0);
}

TEST(RematchReach, Boundary) {
    // v_max 2, margin 0.5, gap 1.0 -> radius 2.5
    EXPECT_DOUBLE_EQ(reachRadius(1.0, 2.0, 0.5), 2.5);
    EXPECT_TRUE(inReach(2.5, 0.0, 0.0, 0.0, 1.0, 2.0, 0.5));    // on the circle
    EXPECT_FALSE(inReach(2.5001, 0.0, 0.0, 0.0, 1.0, 2.0, 0.5));
    EXPECT_TRUE(inReach(0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.5));    // gap 0: only the margin
    EXPECT_FALSE(inReach(0.6, 0.0, 0.0, 0.0, 0.0, 2.0, 0.5));
    EXPECT_FALSE(inReach(2.6, 0.0, 0.0, 0.0, -3.0, 2.0, 0.5));  // a negative gap is clamped to 0
    EXPECT_TRUE(inReach(3.0, 4.0, 0.0, 0.0, 2.25, 2.0, 0.5));   // distance 5 = 2*2.25 + 0.5, 3-4-5 triangle
}

TEST(RematchReach, CoarsePoolGate) {
    LostPool<LostPoint> pool;
    pool.add(LostPoint{1, 0, 0, 1.0}, 10.0);
    EXPECT_TRUE(anyInReach(pool, 2.0, 0.0, 11.0, 2.0, 0.5));     // gap 1 -> radius 2.5
    EXPECT_FALSE(anyInReach(pool, 3.0, 0.0, 11.0, 2.0, 0.5));
    EXPECT_TRUE(anyInReach(pool, 3.0, 0.0, 12.0, 2.0, 0.5));     // the disk has grown with the gap
    LostPool<LostPoint> empty;
    EXPECT_FALSE(anyInReach(empty, 0.0, 0.0, 11.0, 2.0, 0.5));
}

TEST(RematchAssign, CosThresh2AcceptsNothing) {
    // perfect similarity everywhere, all feasible: cos <= 1 < 2.0
    const std::vector<double> cos(4, 1.0);
    const std::vector<char> feas(4, 1);
    EXPECT_TRUE(assignThreshold(2, 2, cos, feas, 2.0).empty());
}

TEST(RematchAssign, BelowThresholdIsRejected) {
    EXPECT_TRUE(assignThreshold(1, 1, {0.4}, {1}, 0.5).empty());
    const auto a = assignThreshold(1, 1, {0.5}, {1}, 0.5);   // cos == threshold is accepted
    ASSERT_EQ(a.size(), 1u);
    EXPECT_EQ(a[0].cand, 0);
    EXPECT_EQ(a[0].target, 0);
}

TEST(RematchAssign, PicksMaxCosAmongFeasible) {
    // one candidate, three targets
    const auto a = assignThreshold(1, 3, {0.6, 0.9, 0.7}, {1, 1, 1}, 0.5);
    ASSERT_EQ(a.size(), 1u);
    EXPECT_EQ(a[0].target, 1);
    EXPECT_DOUBLE_EQ(a[0].cos, 0.9);
}

TEST(RematchAssign, NeverAnInfeasiblePair) {
    // the best cos (0.99) is outside the reach disk (infeasible): the feasible 0.6 wins, or nothing
    const auto a = assignThreshold(1, 2, {0.99, 0.6}, {0, 1}, 0.5);
    ASSERT_EQ(a.size(), 1u);
    EXPECT_EQ(a[0].target, 1);
    EXPECT_TRUE(assignThreshold(1, 2, {0.99, 0.98}, {0, 0}, 0.5).empty());
}

TEST(RematchAssign, OneToOneGlobalOptimum) {
    // cands x targets: c0: {0.9, 0.8}, c1: {0.85, 0.2}. Greedy gives (c0,t0)=0.9 and leaves c1 with 0.2 (rejected); the optimum is (c0,t1)+(c1,t0).
    const auto a = assignThreshold(2, 2, {0.9, 0.8, 0.85, 0.2}, {1, 1, 1, 1}, 0.5);
    ASSERT_EQ(a.size(), 2u);
    int t_of_c[2] = {-1, -1};
    for (const auto& p : a) t_of_c[p.cand] = p.target;
    EXPECT_EQ(t_of_c[0], 1);
    EXPECT_EQ(t_of_c[1], 0);
}

TEST(RematchAssign, MoreCandidatesThanTargets) {
    const auto a = assignThreshold(3, 1, {0.6, 0.95, 0.7}, {1, 1, 1}, 0.5);
    ASSERT_EQ(a.size(), 1u);
    EXPECT_EQ(a[0].cand, 1);
}

TEST(RematchAssign, EmptyAndNaN) {
    EXPECT_TRUE(assignThreshold(0, 3, {}, {}, 0.5).empty());
    EXPECT_TRUE(assignThreshold(2, 0, {}, {}, 0.5).empty());
    const double nan = std::numeric_limits<double>::quiet_NaN();
    EXPECT_TRUE(assignThreshold(1, 1, {nan}, {1}, 0.5).empty());
}

TEST(RematchFeature, PlaceholderIsInfeasible) {
    const std::vector<float> ph = {1.0f, 1.0f, 1.0f};
    EXPECT_FALSE(is384(ph));
    EXPECT_TRUE(std::isnan(cosine(ph, unit(0))));
    EXPECT_TRUE(std::isnan(cosine(unit(0), ph)));
    EXPECT_TRUE(std::isnan(cosine(ph, ph)));
    EXPECT_TRUE(std::isnan(cosine(unit(0), std::vector<float>())));
    EXPECT_NEAR(cosine(unit(3), unit(3)), 1.0, 1e-12);
    EXPECT_NEAR(cosine(unit(3), unit(4)), 0.0, 1e-12);
    // a NaN cosine can never be assigned, even if the pair is marked feasible
    const double nan = std::numeric_limits<double>::quiet_NaN();
    EXPECT_TRUE(assignThreshold(1, 1, {nan}, {1}, -1.0).empty());
}

TEST(RematchFeature, EmaStaysUnitNorm) {
    std::vector<float> f = unit(0);
    for (int k = 0; k < 20; ++k) {
        EXPECT_TRUE(emaUpdate(f, unit(1 + k % 5), true, 0.9));
        EXPECT_NEAR(norm(f), 1.0, 1e-5);
    }
    // direction moved towards the new features but still mostly the old one after a single step
    std::vector<float> g = unit(0);
    emaUpdate(g, unit(1), true, 0.9);
    EXPECT_NEAR(g[0], 0.9 / std::hypot(0.9, 0.1), 1e-5);
    EXPECT_NEAR(g[1], 0.1 / std::hypot(0.9, 0.1), 1e-5);
}

TEST(RematchFeature, EmaIgnoresNonCleanBoxes) {
    std::vector<float> f = unit(0);
    const std::vector<float> before = f;
    EXPECT_FALSE(emaUpdate(f, unit(1), false, 0.9));
    EXPECT_EQ(f, before);
}

TEST(RematchFeature, EmaStoresFirstRealFeatureEvenIfNotClean) {
    std::vector<float> f = {1.0f, 1.0f, 1.0f};   // placeholder-born track
    EXPECT_FALSE(emaUpdate(f, {1.0f, 1.0f, 1.0f}, true, 0.9));   // a new placeholder changes nothing
    EXPECT_EQ(f.size(), 3u);
    EXPECT_TRUE(emaUpdate(f, unit(2), false, 0.9));              // no 384-d feature yet: store it
    EXPECT_EQ(f, unit(2));
    // a placeholder never overwrites a real feature
    EXPECT_FALSE(emaUpdate(f, {1.0f, 1.0f, 1.0f}, true, 0.9));
    EXPECT_EQ(f, unit(2));
}

TEST(RematchFeature, EmaOppositeVectorsKeepStored) {
    std::vector<float> f = unit(0);
    std::vector<float> g = unit(0);
    g[0] = -1.0f;
    EXPECT_FALSE(emaUpdate(f, g, true, 0.5));
    EXPECT_EQ(f, unit(0));
}

TEST(RematchClean, BorderTest) {
    EXPECT_TRUE(isCleanBox(2, 2, 100, 100, 640, 480, 2));
    EXPECT_FALSE(isCleanBox(1.9, 50, 100, 100, 640, 480, 2));      // left
    EXPECT_FALSE(isCleanBox(50, 1, 100, 100, 640, 480, 2));        // top
    EXPECT_TRUE(isCleanBox(538, 50, 100, 100, 640, 480, 2));       // right edge at 638 = W - 2
    EXPECT_FALSE(isCleanBox(539, 50, 100, 100, 640, 480, 2));      // right edge at 639
    EXPECT_FALSE(isCleanBox(50, 379, 100, 100, 640, 480, 2));      // bottom edge at 479
    EXPECT_TRUE(isCleanBox(0, 0, 640, 480, 0, 0, 2));              // image size unknown: every box is clean
}

TEST(RematchLink, SetGetErase) {
    LinkMap m;
    m.set(11, 3, 1.0);
    m.set(12, 3, 1.5);
    m.set(13, 4, 2.0);
    EXPECT_TRUE(m.has(11));
    EXPECT_EQ(m.get(12), 3);
    EXPECT_EQ(m.get(99), -1);
    EXPECT_EQ(m.eraseFine(3), 2u);   // the fine track 3 died: both coarse ids that pointed at it go
    EXPECT_FALSE(m.has(11));
    EXPECT_FALSE(m.has(12));
    EXPECT_TRUE(m.has(13));
    EXPECT_EQ(m.eraseFine(3), 0u);
    EXPECT_EQ(m.size(), 1u);
}

TEST(RematchLink, ExpiryAtTLost) {
    LinkMap m;
    m.set(1, 5, 10.0);
    EXPECT_EQ(m.expire(15.0, 5.0), 0u);
    EXPECT_EQ(m.expire(15.1, 5.0), 1u);
    EXPECT_FALSE(m.has(1));
}

// ---- LLR1 kinematic LLR
static Post2 still(double x, double y, double var) {
    Post2 t; t.px = x; t.py = y; t.Ppp[0] = t.Ppp[2] = var; return t;
}
TEST(RematchKin, ZeroGapClosedForm) {
    const double R[3] = {0.1, 0.0, 0.1};
    const Post2 t = still(1.0, 2.0, 0.05);
    const Kin k = kinematicLLR(1.0, 2.0, t, R, 0.0, 0.22, 2.0, 0.5);
    ASSERT_TRUE(k.ok);
    EXPECT_NEAR(k.d2, 0.0, 1e-12);
    const double var = 0.15;   // Ppp + R
    EXPECT_NEAR(k.llr, -std::log(2.0 * M_PI * var) + std::log(M_PI * 0.25), 1e-9);
}
TEST(RematchKin, DecreasesWithDistanceAndIsSymmetric) {
    const double R[3] = {0.1, 0.0, 0.1};
    const Post2 t = still(0.0, 0.0, 0.05);
    const double a = kinematicLLR(0.3, 0.0, t, R, 0.5, 0.22, 2.0, 0.5).llr, b = kinematicLLR(1.0, 0.0, t, R, 0.5, 0.22, 2.0, 0.5).llr;
    EXPECT_GT(a, b);
    EXPECT_NEAR(kinematicLLR(0.0, 0.7, t, R, 0.5, 0.22, 2.0, 0.5).llr, kinematicLLR(0.0, -0.7, t, R, 0.5, 0.22, 2.0, 0.5).llr, 1e-12);
}
TEST(RematchKin, PredictsAlongVelocity) {
    const double R[3] = {0.1, 0.0, 0.1};
    Post2 t = still(0.0, 0.0, 0.05); t.vx = 1.0;
    const Kin ahead = kinematicLLR(1.0, 0.0, t, R, 1.0, 0.22, 2.0, 0.5), behind = kinematicLLR(-1.0, 0.0, t, R, 1.0, 0.22, 2.0, 0.5);
    EXPECT_NEAR(ahead.d2, 0.0, 1e-12);
    EXPECT_GT(ahead.llr, behind.llr);
}
TEST(RematchKin, CovarianceGrowsWithGap) {   // a far candidate is less implausible after a long gap (Sigma grows as g^3)
    const double R[3] = {0.1, 0.0, 0.1};
    const Post2 t = still(0.0, 0.0, 0.05);
    const Kin k1 = kinematicLLR(2.0, 0.0, t, R, 1.0, 0.22, 2.0, 0.5), k4 = kinematicLLR(2.0, 0.0, t, R, 4.0, 0.22, 2.0, 0.5);
    EXPECT_GT(k4.logdet, k1.logdet);
    EXPECT_LT(k4.d2, k1.d2);
}
TEST(RematchKin, FastVelocityIsReset) {
    const double R[3] = {0.1, 0.0, 0.1};
    Post2 t = still(0.0, 0.0, 0.05); t.vx = 11.85;   // the A5 start-up transient
    const Kin k = kinematicLLR(0.0, 0.0, t, R, 1.0, 0.22, 2.0, 0.5);
    EXPECT_NEAR(k.d2, 0.0, 1e-12);   // v -> 0: predicted at the last position
    // Pvv -> I: Sigma = 0.05 + 1 + 0.22/3 + 0.1 per axis
    EXPECT_NEAR(k.logdet, 2.0 * std::log(0.05 + 1.0 + 0.22 / 3.0 + 0.1), 1e-9);
}
TEST(RematchKin, NonPositiveCovarianceNotOk) {
    const double R[3] = {0.0, 0.0, 0.0};
    const Post2 t = still(0.0, 0.0, 0.0);
    EXPECT_FALSE(kinematicLLR(0.0, 0.0, t, R, 0.0, 0.0, 2.0, 0.5).ok);
}
TEST(RematchKin, ScoreThresholdZeroAssignment) {   // assignThreshold with LLR scores and threshold 0: a negative-score pair is never taken
    std::vector<double> sc = {1.5, -0.2, -3.0, 0.4};
    std::vector<char> fe = {1, 1, 1, 1};
    const auto acc = assignThreshold(2, 2, sc, fe, 0.0);
    ASSERT_EQ(acc.size(), 2u);
    for (const auto& p : acc) EXPECT_GE(sc[static_cast<size_t>(p.cand) * 2 + p.target], 0.0);
}

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
