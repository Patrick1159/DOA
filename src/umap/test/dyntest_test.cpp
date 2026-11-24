// Unit tests of the velocity significance test and its "most recent test" state machine (switch B, legacy/dyntest, dyntest.h).
// Hand-computed numbers:
//   Sigma = diag(0.01, 0.04, 0.09), v = (0.3, 0.4, 0.3):  T = 9 + 4 + 1 = 14        > 11.3449  -> dynamic
//   Sigma = diag(0.01, 0.04, 0.09), v = (0.3, 0.2, 0.1):  T = 9 + 1 + 1/9 = 10.1111 <= 11.3449 -> undecided
//   Sigma = [[2,1,0],[1,2,0],[0,0,1]] (block inverse 1/3 [[2,-1],[-1,2]]):
//     v = (1, 1, 2):  T = 2/3 + 4 = 4.66667;   v = (3, -3, 0): T = (1/3)(2*9 + 2*9 + 2*9) = 18;   v = (1, -1, 0): T = (1/3)(2 + 2 + 2) = 2
#include <gtest/gtest.h>
#include <umap/dyntest.h>
#include <Eigen/Dense>
#include <cmath>

using onboardDetector::ObstacleTracker;
using Eigen::Matrix3d;
using Eigen::Vector3d;
namespace dt = umap::dyntest;

namespace {
Matrix3d diagS() { return Vector3d(0.01, 0.04, 0.09).asDiagonal(); }
Matrix3d corrS() {
    Matrix3d S = Matrix3d::Zero();
    S << 2, 1, 0, 1, 2, 0, 0, 0, 1;
    return S;
}
}  // namespace

TEST(Dyntest, ThresholdIsChi2_3_99) {
    // chi2_3 0.99 quantile = 11.3449 (tables)
    EXPECT_NEAR(dt::kChi2_3_99, 11.3449, 5e-5);
}

TEST(Dyntest, SignificanceValues) {
    double T = 0;
    ASSERT_TRUE(dt::significance(Vector3d(0.3, 0.4, 0.3), diagS(), T));
    EXPECT_NEAR(T, 14.0, 1e-9);
    ASSERT_TRUE(dt::significance(Vector3d(0.3, 0.2, 0.1), diagS(), T));
    EXPECT_NEAR(T, 9.0 + 1.0 + 1.0 / 9.0, 1e-9);
    ASSERT_TRUE(dt::significance(Vector3d(1, 1, 2), corrS(), T));
    EXPECT_NEAR(T, 2.0 / 3.0 + 4.0, 1e-9);
    ASSERT_TRUE(dt::significance(Vector3d(3, -3, 0), corrS(), T));
    EXPECT_NEAR(T, 18.0, 1e-9);
    ASSERT_TRUE(dt::significance(Vector3d(1, -1, 0), corrS(), T));
    EXPECT_NEAR(T, 2.0, 1e-9);
}

TEST(Dyntest, NotPositiveDefiniteOrNonFiniteIsRefused) {
    double T = -1;
    Matrix3d bad = Matrix3d::Zero();   // singular
    EXPECT_FALSE(dt::significance(Vector3d(1, 1, 1), bad, T));
    Matrix3d neg = -Matrix3d::Identity();
    EXPECT_FALSE(dt::significance(Vector3d(1, 1, 1), neg, T));
    EXPECT_FALSE(dt::significance(Vector3d(NAN, 0, 0), Matrix3d::Identity(), T));
    EXPECT_EQ(T, -1);   // untouched
}

TEST(Dyntest, StateMachineMostRecentTest) {
    ObstacleTracker tr;
    EXPECT_EQ(tr.dyn_state, dt::Undecided);   // a new track starts undecided
    EXPECT_TRUE(std::isnan(tr.dyn_T_last));
    const Vector3d vhi(0.3, 0.4, 0.3), vlo(0.3, 0.2, 0.1), z(0, 0, 0);

    // no measurement: state kept (undecided stays undecided), nothing tested
    auto o = dt::applyTest(tr, false, vhi, diagS());
    EXPECT_FALSE(o.tested);
    EXPECT_EQ(tr.dyn_state, dt::Undecided);
    EXPECT_TRUE(std::isnan(tr.dyn_T_last));

    // pass (T = 14 > 11.34): dynamic
    o = dt::applyTest(tr, true, vhi, diagS());
    EXPECT_TRUE(o.tested);
    EXPECT_EQ(o.before, dt::Undecided);
    EXPECT_EQ(o.after, dt::Dynamic);
    EXPECT_NEAR(o.T, 14.0, 1e-9);
    EXPECT_EQ(tr.dyn_state, dt::Dynamic);
    EXPECT_NEAR(tr.dyn_T_last, 14.0, 1e-9);

    // no measurement: dynamic is kept, T_last unchanged
    o = dt::applyTest(tr, false, z, diagS());
    EXPECT_FALSE(o.tested);
    EXPECT_EQ(tr.dyn_state, dt::Dynamic);
    EXPECT_NEAR(tr.dyn_T_last, 14.0, 1e-9);

    // an invalid covariance counts as no measurement: dynamic is kept
    o = dt::applyTest(tr, true, vlo, Matrix3d::Zero());
    EXPECT_FALSE(o.tested);
    EXPECT_EQ(tr.dyn_state, dt::Dynamic);

    // fail (T = 10.11 <= 11.34): back to undecided
    o = dt::applyTest(tr, true, vlo, diagS());
    EXPECT_TRUE(o.tested);
    EXPECT_EQ(o.before, dt::Dynamic);
    EXPECT_EQ(o.after, dt::Undecided);
    EXPECT_EQ(tr.dyn_state, dt::Undecided);
    EXPECT_NEAR(tr.dyn_T_last, 9.0 + 1.0 + 1.0 / 9.0, 1e-9);

    // undecided stays undecided on a second failing test and on a missing measurement
    dt::applyTest(tr, true, z, diagS());
    EXPECT_EQ(tr.dyn_state, dt::Undecided);
    dt::applyTest(tr, false, vhi, diagS());
    EXPECT_EQ(tr.dyn_state, dt::Undecided);

    // pass again: dynamic (correlated covariance, T = 18)
    o = dt::applyTest(tr, true, Vector3d(3, -3, 0), corrS());
    EXPECT_EQ(tr.dyn_state, dt::Dynamic);
    EXPECT_NEAR(o.T, 18.0, 1e-9);
}

TEST(Dyntest, StateMachineLatch) {
    // rule "latch": undecided until the first test with T above the threshold, then dynamic for good (same test and threshold as "recent").
    ObstacleTracker tr;
    const Vector3d vhi(0.3, 0.4, 0.3);   // T = 14   (passes)
    const Vector3d vlo(0.3, 0.2, 0.1);   // T = 10.11 (fails)
    const Vector3d z(0, 0, 0);           // T = 0
    auto L = [&](bool has, const Vector3d& v, const Matrix3d& S) { return dt::applyTest(tr, has, v, S, dt::kChi2_3_99, dt::Latch); };
    EXPECT_EQ(tr.dyn_state, dt::Undecided);        // a new track starts undecided
    auto o = L(false, vhi, diagS());               // no measurement: kept
    EXPECT_FALSE(o.tested);
    EXPECT_EQ(tr.dyn_state, dt::Undecided);
    o = L(true, vlo, diagS());                     // failing test while undecided: stays undecided
    EXPECT_TRUE(o.tested);
    EXPECT_NEAR(o.T, 9.0 + 1.0 + 1.0 / 9.0, 1e-9);
    EXPECT_EQ(tr.dyn_state, dt::Undecided);
    o = L(true, z, diagS());
    EXPECT_EQ(tr.dyn_state, dt::Undecided);
    o = L(true, vhi, diagS());                     // first passing test: dynamic
    EXPECT_EQ(o.before, dt::Undecided);
    EXPECT_EQ(o.after, dt::Dynamic);
    EXPECT_EQ(tr.dyn_state, dt::Dynamic);
    o = L(true, z, diagS());                       // a failing test does NOT revert
    EXPECT_TRUE(o.tested);
    EXPECT_NEAR(o.T, 0.0, 1e-12);
    EXPECT_EQ(o.before, dt::Dynamic);
    EXPECT_EQ(o.after, dt::Dynamic);
    EXPECT_NEAR(tr.dyn_T_last, 0.0, 1e-12);        // T_last still records the latest test
    o = L(false, z, diagS());                      // no measurement: kept
    EXPECT_EQ(tr.dyn_state, dt::Dynamic);
    o = L(true, vlo, Matrix3d::Zero());            // invalid covariance: refused, kept
    EXPECT_FALSE(o.tested);
    EXPECT_EQ(tr.dyn_state, dt::Dynamic);
    o = L(true, Vector3d(3, -3, 0), corrS());      // correlated Sigma, T = 18: dynamic
    EXPECT_EQ(tr.dyn_state, dt::Dynamic);
    EXPECT_NEAR(o.T, 18.0, 1e-9);
}

TEST(Dyntest, RulesAgreeUntilFirstFailureAfterPass) {
    // the same measurement sequence under both rules: identical until the first failing test after a pass
    ObstacleTracker a, b;
    const Vector3d vhi(0.3, 0.4, 0.3), vlo(0.3, 0.2, 0.1);
    const bool seq_pass[] = {false, false, true, true, false, false, true, false};
    int first_diff = -1, k = 0;
    for (bool pass : seq_pass) {
        dt::applyTest(a, true, pass ? vhi : vlo, diagS());
        dt::applyTest(b, true, pass ? vhi : vlo, diagS(), dt::kChi2_3_99, dt::Latch);
        if (a.dyn_state != b.dyn_state && first_diff < 0) first_diff = k;
        ++k;
    }
    EXPECT_EQ(first_diff, 4);                       // index of the first failing test after the first pass
    EXPECT_EQ(b.dyn_state, dt::Dynamic);            // latch: still dynamic
    EXPECT_EQ(a.dyn_state, dt::Undecided);          // recent: last test failed
}

TEST(Dyntest, ExportRule) {
    ObstacleTracker tr;
    EXPECT_TRUE(dt::exported(tr, false));    // flag off: every track is exported, as today
    EXPECT_FALSE(dt::exported(tr, true));    // flag on, undecided: not exported (stays in the static channel)
    tr.dyn_state = dt::Dynamic;
    EXPECT_TRUE(dt::exported(tr, true));
}

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
