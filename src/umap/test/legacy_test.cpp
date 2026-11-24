// Unit tests of the legacy switches (work package V): with a flag true the tracker reproduces the v1 filter
// (archive 2774b7f ObstacleTracker.cpp / KalmanFilter.cpp). Every expectation is an independent hand computation.
#include <gtest/gtest.h>
#include <umap/ObstacleTracker.h>
#include <umap/legacy_flags.h>
#include <Eigen/Dense>

using onboardDetector::ObstacleTracker;
using Eigen::MatrixXd;
using Eigen::Matrix3d;
using Eigen::Vector3d;

namespace {

MatrixXd A(double dt) {
    MatrixXd M = MatrixXd::Identity(6, 6);
    for (int a = 0; a < 3; ++a) M(a, a + 3) = dt;
    return M;
}

MatrixXd H() {
    MatrixXd M = MatrixXd::Zero(3, 6);
    M.block(0, 0, 3, 3) = Matrix3d::Identity();
    return M;
}

struct Hand {   // hand-written v1 filter: state x, covariance P
    MatrixXd x = MatrixXd::Zero(6, 1);
    MatrixXd P = MatrixXd::Identity(6, 6);
    void predict(double dt, const MatrixXd& Q) {
        x = A(dt) * x;
        P = A(dt) * P * A(dt).transpose() + Q;
    }
    void update(const Vector3d& z, const Matrix3d& R, bool joseph) {
        MatrixXd S = R + H() * P * H().transpose();
        MatrixXd K = P * H().transpose() * S.inverse();
        x = x + K * (z - H() * x);
        MatrixXd IKH = MatrixXd::Identity(6, 6) - K * H();
        P = joseph ? MatrixXd(IKH * P * IKH.transpose() + K * R * K.transpose()) : MatrixXd(IKH * P);
    }
};

MatrixXd covOf(const ObstacleTracker& t) {
    MatrixXd P(6, 6);
    for (int i = 0; i < 6; ++i)
        for (int j = 0; j < 6; ++j) P(i, j) = t.getCovariance(i, j);
    return P;
}

MatrixXd stateOf(const ObstacleTracker& t) {
    MatrixXd x(6, 1);
    auto s = t.getState();
    x << s.position, s.velocity;
    return x;
}

Matrix3d anisoR() {
    Matrix3d R = Matrix3d::Zero();
    R(0, 0) = 0.002; R(1, 1) = 0.003; R(2, 2) = 0.04; R(0, 2) = R(2, 0) = 0.001;
    return R;
}

const Vector3d kP0(1.0, 2.0, 0.9);
const Vector3d kBox(0.5, 1.7, 0.5);
const MatrixXd kQ01 = MatrixXd::Identity(6, 6) * 0.01;
const Matrix3d kR01 = Matrix3d::Identity() * 0.1;

class Legacy : public ::testing::Test {
protected:
    umap::legacy::Flags saved_;
    void SetUp() override { saved_ = umap::legacy::flags(); umap::legacy::flags() = umap::legacy::Flags(); }
    void TearDown() override { umap::legacy::flags() = saved_; }
    static void allV1() {
        auto& f = umap::legacy::flags();
        f.dt = f.Q = f.R = f.update = f.placeholder = true;
    }
    static ObstacleTracker make(double t0, const Matrix3d& R0 = anisoR()) {
        ObstacleTracker tr(1.3, 0.07);
        tr.init(kP0, kBox, t0, 1, "u", R0);
        return tr;
    }
};

}  // namespace

// ---- legacy/R: R = 0.1 I whatever the caller passes, P0 = 1.0 I ----
TEST_F(Legacy, RAndP0AreV1) {
    umap::legacy::flags().R = true;
    ObstacleTracker tr = make(10.0, anisoR());
    EXPECT_LT((covOf(tr) - MatrixXd::Identity(6, 6)).cwiseAbs().maxCoeff(), 1e-15);   // P0 = I, not R0 in the position block

    // with the v1.1 Q(dt) and dt (only R legacy): the update uses 0.1 I, ignoring the 4x anisoR passed in
    tr.update(Vector3d(1.1, 2.0, 0.9), kBox, anisoR() * 4.0, 10.1);
    Hand h; h.x << kP0, 0, 0, 0;
    // v1.1 dt: state time 10.0 -> 10.1; v1.1 Q(dt) with G = I
    MatrixXd Q = ObstacleTracker::makeQ(0.1, 1.3, 0.07);
    h.x.block(3, 0, 3, 1) = (Vector3d(1.1, 2.0, 0.9) - kP0) / 0.1;   // warm start
    h.predict(0.1, Q);
    h.update(Vector3d(1.1, 2.0, 0.9), kR01, true);
    EXPECT_LT((covOf(tr) - h.P).cwiseAbs().maxCoeff(), 1e-12);
    EXPECT_LT((stateOf(tr) - h.x).cwiseAbs().maxCoeff(), 1e-12);
}

// ---- legacy/Q: Q = 0.01 I, independent of dt ----
TEST_F(Legacy, QIsConstant) {
    umap::legacy::flags().Q = true;
    for (double gap : {0.033, 0.5}) {
        ObstacleTracker tr = make(10.0);
        tr.predictOnly(10.0 + gap);   // v1.1 dt = gap
        Hand h; h.P.block(0, 0, 3, 3) = anisoR();
        h.predict(gap, kQ01);
        EXPECT_LT((covOf(tr) - h.P).cwiseAbs().maxCoeff(), 1e-12) << "gap=" << gap;
    }
    // and without the flag Q does depend on dt (sanity: the test above is not vacuous)
    umap::legacy::flags().Q = false;
    ObstacleTracker tr = make(10.0);
    tr.predictOnly(10.5);
    Hand h; h.P.block(0, 0, 3, 3) = anisoR();
    h.predict(0.5, kQ01);
    EXPECT_GT((covOf(tr) - h.P).cwiseAbs().maxCoeff(), 1e-3);
}

// ---- legacy/update: P = (I - KH) P ----
TEST_F(Legacy, CovarianceUpdateIsIminusKH) {
    umap::legacy::flags().update = true;
    ObstacleTracker tr = make(10.0);
    const Matrix3d R = anisoR() * 3.0;
    tr.update(Vector3d(1.2, 2.1, 0.9), kBox, R, 10.1);
    Hand h; h.P.block(0, 0, 3, 3) = anisoR(); h.x << kP0, 0, 0, 0;
    h.x.block(3, 0, 3, 1) = (Vector3d(1.2, 2.1, 0.9) - kP0) / 0.1;
    h.predict(0.1, ObstacleTracker::makeQ(0.1, 1.3, 0.07));
    h.update(Vector3d(1.2, 2.1, 0.9), R, false);
    EXPECT_LT((covOf(tr) - h.P).cwiseAbs().maxCoeff(), 1e-12);
    EXPECT_LT((stateOf(tr) - h.x).cwiseAbs().maxCoeff(), 1e-12);
}

// ---- legacy/dt: v1 dt rules and the stale-dt predict path ----
TEST_F(Legacy, DtFromLastUpdateTimeAndClamps) {
    allV1();
    // 1) normal gap: dt = t - lastUpdateTime
    {
        ObstacleTracker tr = make(10.0);
        Hand h;
        h.x << kP0, 0, 0, 0;
        const Vector3d z(1.2, 2.1, 0.9);
        h.x.block(3, 0, 3, 1) = (z - kP0) / 0.05;   // warm start with dt = 0.05
        h.predict(0.05, kQ01);
        h.update(z, kR01, false);
        tr.update(z, kBox, anisoR(), 10.05);
        EXPECT_LT((covOf(tr) - h.P).cwiseAbs().maxCoeff(), 1e-12);
        EXPECT_LT((stateOf(tr) - h.x).cwiseAbs().maxCoeff(), 1e-12);
    }
    // 2) dt <= 0 -> 0.033 (warm start included)
    {
        ObstacleTracker tr = make(10.0);
        Hand h;
        h.x << kP0, 0, 0, 0;
        const Vector3d z(1.1, 2.04, 0.9);   // |z - p0| / 0.033 < 5 m/s: the warm-start clamp is not active
        h.x.block(3, 0, 3, 1) = (z - kP0) / 0.033;
        h.predict(0.033, kQ01);
        h.update(z, kR01, false);
        tr.update(z, kBox, anisoR(), 10.0);   // same stamp as the init
        EXPECT_LT((covOf(tr) - h.P).cwiseAbs().maxCoeff(), 1e-12);
        EXPECT_LT((stateOf(tr) - h.x).cwiseAbs().maxCoeff(), 1e-12);
    }
    // 3) gap >= 1 s -> the real gap
    {
        ObstacleTracker tr = make(10.0);
        Hand h;
        h.x << kP0, 0, 0, 0;
        const Vector3d z(1.2, 2.1, 0.9);
        Vector3d v = (z - kP0) / 2.0;
        if (v.norm() > 5.0) v = v.normalized() * 5.0;
        h.x.block(3, 0, 3, 1) = v;
        h.predict(2.0, kQ01);
        h.update(z, kR01, false);
        tr.update(z, kBox, anisoR(), 12.0);
        EXPECT_LT((covOf(tr) - h.P).cwiseAbs().maxCoeff(), 1e-12);
        EXPECT_LT((stateOf(tr) - h.x).cwiseAbs().maxCoeff(), 1e-12);
    }
}

TEST_F(Legacy, PredictWithExpansionReusesStaleDtAndPredictOnlyRecomputes) {
    allV1();
    ObstacleTracker tr = make(10.0);
    Hand h; h.x << kP0, 0, 0, 0;

    // fresh tracker: v1 member dt = 0.1, whatever the time asked for
    tr.predictOnlyWithDimensionExpansion(10.3, 0.3);
    h.predict(0.1, kQ01);
    EXPECT_LT((covOf(tr) - h.P).cwiseAbs().maxCoeff(), 1e-12);
    // calling it again at the same time propagates again (v1 has no state time)
    tr.predictOnlyWithDimensionExpansion(10.3, 0.3);
    h.predict(0.1, kQ01);
    EXPECT_LT((covOf(tr) - h.P).cwiseAbs().maxCoeff(), 1e-12);

    // update at 10.5: dt = 10.5 - lastUpdateTime(10.0) = 0.5 although the state was already advanced (double propagation)
    const Vector3d z(1.1, 2.0, 0.9);
    tr.update(z, kBox, anisoR(), 10.5);
    h.x.block(3, 0, 3, 1) = (z - kP0) / 0.5;   // warm start: history_pos.back() is the init position
    h.predict(0.5, kQ01);
    h.update(z, kR01, false);
    EXPECT_LT((covOf(tr) - h.P).cwiseAbs().maxCoeff(), 1e-12);
    EXPECT_LT((stateOf(tr) - h.x).cwiseAbs().maxCoeff(), 1e-12);

    // stale dt is now 0.5
    tr.predictOnlyWithDimensionExpansion(10.6, 0.3);
    h.predict(0.5, kQ01);
    EXPECT_LT((covOf(tr) - h.P).cwiseAbs().maxCoeff(), 1e-12);
    EXPECT_LT((stateOf(tr) - h.x).cwiseAbs().maxCoeff(), 1e-12);

    // predictOnly recomputes dt from lastUpdateTime: 10.9 - 10.5 = 0.4
    tr.predictOnly(10.9);
    h.predict(0.4, kQ01);
    EXPECT_LT((covOf(tr) - h.P).cwiseAbs().maxCoeff(), 1e-12);
    EXPECT_LT((stateOf(tr) - h.x).cwiseAbs().maxCoeff(), 1e-12);
    // and sets the member dt for the next expansion call
    tr.predictOnlyWithDimensionExpansion(11.0, 0.3);
    h.predict(0.4, kQ01);
    EXPECT_LT((covOf(tr) - h.P).cwiseAbs().maxCoeff(), 1e-12);
}

TEST_F(Legacy, WarmStartUsesLastObservedPosition) {
    allV1();
    ObstacleTracker tr = make(10.0);
    // coast first (state position stays kP0 since v = 0), then the first update: v1 seeds from history_pos.back() = init position
    tr.predictOnlyWithDimensionExpansion(10.1, 0.3);
    const Vector3d z(1.6, 2.0, 0.9);
    tr.update(z, kBox, anisoR(), 10.2);
    Hand h; h.x << kP0, 0, 0, 0;
    h.predict(0.1, kQ01);
    h.x.block(3, 0, 3, 1) = (z - kP0) / 0.2;   // seeded after the coast, dt = 0.2 from lastUpdateTime
    // v1 order: seed, then estimate = predict + update
    Hand h2; h2.x << kP0, 0, 0, 0;
    h2.predict(0.1, kQ01);                       // coast
    h2.x.block(3, 0, 3, 1) = (z - kP0) / 0.2;
    h2.predict(0.2, kQ01);
    h2.update(z, kR01, false);
    EXPECT_LT((stateOf(tr) - h2.x).cwiseAbs().maxCoeff(), 1e-12);
    EXPECT_LT((covOf(tr) - h2.P).cwiseAbs().maxCoeff(), 1e-12);
}

// ---- legacy/placeholder: v1 early return after the filter update ----
TEST_F(Legacy, PlaceholderFeatureReturnsAfterFilterUpdate) {
    allV1();
    ObstacleTracker tr(1.3, 0.07);
    std::vector<float> f512(512, 0.1f);
    tr.initWithFeature(kP0, kBox, f512, 10.0, 1, anisoR());
    const Vector3d z(1.2, 2.1, 0.9);
    tr.updateWithFeature(z, kBox * 2.0, anisoR(), std::vector<float>{1, 1, 1}, 10.1);
    // filter updated (v1 estimate ran before the check) ...
    Hand h; h.x << kP0, 0, 0, 0;
    h.x.block(3, 0, 3, 1) = (z - kP0) / 0.1;
    h.predict(0.1, kQ01);
    h.update(z, kR01, false);
    EXPECT_LT((stateOf(tr) - h.x).cwiseAbs().maxCoeff(), 1e-12);
    // ... but no bookkeeping: lastUpdateTime, counters, box and descriptor unchanged
    EXPECT_NEAR(tr.getLastUpdateTime(), 10.0, 1e-12);
    EXPECT_EQ(tr.update_count, 1);
    EXPECT_NEAR(tr.box_dimensions.x(), 0.5, 1e-12);
    EXPECT_EQ(tr.obcstacleClipFeatures.size(), 512u);
    EXPECT_TRUE(tr.history_vel.empty());

    // a normal-length feature goes through the whole v1 path
    tr.updateWithFeature(Vector3d(1.3, 2.2, 0.9), kBox * 2.0, anisoR(), std::vector<float>(512, 0.2f), 10.2);
    EXPECT_NEAR(tr.getLastUpdateTime(), 10.2, 1e-12);
    EXPECT_EQ(tr.update_count, 2);
    EXPECT_NEAR(tr.obcstacleClipFeatures[0], 0.2f, 1e-7);
}

TEST_F(Legacy, PlaceholderOffKeepsV11Behaviour) {
    ObstacleTracker tr(1.3, 0.07);
    tr.initWithFeature(kP0, kBox, std::vector<float>(512, 0.1f), 10.0, 1, anisoR());
    tr.updateWithFeature(Vector3d(1.2, 2.1, 0.9), kBox, anisoR(), std::vector<float>{1, 1, 1}, 10.1);
    EXPECT_NEAR(tr.getLastUpdateTime(), 10.1, 1e-12);   // v1.1: a real detection always counts
    EXPECT_EQ(tr.update_count, 2);
    EXPECT_EQ(tr.obcstacleClipFeatures.size(), 512u);   // descriptor kept
}

// ---- all flags false: the existing v1.1 behaviour (spot check; kf_test covers the rest) ----
TEST_F(Legacy, DefaultsAreV11) {
    ObstacleTracker tr = make(10.0);
    tr.predictOnlyWithDimensionExpansion(10.3, 0.3);
    Hand h; h.P.block(0, 0, 3, 3) = anisoR();
    h.predict(0.3, ObstacleTracker::makeQ(0.3, 1.3, 0.07));
    EXPECT_LT((covOf(tr) - h.P).cwiseAbs().maxCoeff(), 1e-12);
}

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
