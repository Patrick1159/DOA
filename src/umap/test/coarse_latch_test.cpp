// Unit tests of the coarse-stage latch of switch B v2 (legacy/dyntest, stage coarse; coarse_latch.h):
//  - latch state machine L1 on a coarse track: undecided start, failing reading keeps it undecided, first passing reading latches and stores the reading,
//    a later failing reading never reverts, a later passing reading never overwrites the stored triggering reading, invalid readings are no test
//  - (stamp, box id) -> coarse track map: lookup, unknown stamp / box, lateness, pruning
//  - birth of a fine track from init_vel: velocity state and P_vv set, the first-update finite-difference warm start suppressed; the result of the first
//    update equals an independent hand-written KF (predict with makeQRot, position update), and a track without init_vel still warm-starts
// Hand-computed numbers (T of dyntest_test): Sigma = diag(0.01, 0.04, 0.09), v = (0.3, 0.4, 0.3) -> T = 14 > 11.3449; v = (0.3, 0.2, 0.1) -> 10.1111.
#include <gtest/gtest.h>
#include <umap/coarse_latch.h>
#include <umap/legacy_flags.h>
#include <Eigen/Dense>
#include <cmath>

using onboardDetector::ObstacleTracker;
using Eigen::MatrixXd;
using Eigen::Matrix3d;
using Eigen::Vector3d;
namespace lt = umap::latch;

namespace {
Matrix3d diagS() { return Vector3d(0.01, 0.04, 0.09).asDiagonal(); }

class CoarseLatch : public ::testing::Test {
protected:
    umap::legacy::Flags saved_;
    void SetUp() override { saved_ = umap::legacy::flags(); umap::legacy::flags() = umap::legacy::Flags(); }
    void TearDown() override { umap::legacy::flags() = saved_; }
};
}  // namespace

TEST_F(CoarseLatch, StateMachineL1) {
    ObstacleTracker tr;
    EXPECT_FALSE(tr.latched);
    EXPECT_TRUE(std::isnan(tr.latch_stamp));
    // failing reading: tested, no pass, still undecided
    auto o = lt::applyReading(tr, Vector3d(0.3, 0.2, 0.1), diagS(), 1.0);
    EXPECT_TRUE(o.tested);
    EXPECT_FALSE(o.pass);
    EXPECT_NEAR(o.T, 9.0 + 1.0 + 1.0 / 9.0, 1e-9);
    EXPECT_FALSE(o.newly_latched);
    EXPECT_FALSE(tr.latched);
    // first passing reading latches and is stored
    o = lt::applyReading(tr, Vector3d(0.3, 0.4, 0.3), diagS(), 2.0);
    EXPECT_TRUE(o.pass);
    EXPECT_TRUE(o.newly_latched);
    EXPECT_NEAR(o.T, 14.0, 1e-9);
    EXPECT_TRUE(tr.latched);
    EXPECT_DOUBLE_EQ(tr.latch_stamp, 2.0);
    EXPECT_NEAR(tr.T_trigger, 14.0, 1e-9);
    EXPECT_NEAR((tr.trig_v - Vector3d(0.3, 0.4, 0.3)).norm(), 0.0, 1e-12);
    EXPECT_NEAR((tr.trig_cov - diagS()).norm(), 0.0, 1e-12);
    EXPECT_TRUE(tr.trig_init_ok);
    // a later failing reading never reverts; a later passing reading never replaces the triggering reading
    o = lt::applyReading(tr, Vector3d(0.0, 0.0, 0.0), diagS(), 3.0);
    EXPECT_TRUE(o.tested);
    EXPECT_FALSE(o.pass);
    EXPECT_TRUE(tr.latched);
    o = lt::applyReading(tr, Vector3d(1.0, 1.0, 1.0), diagS(), 4.0);
    EXPECT_TRUE(o.pass);
    EXPECT_FALSE(o.newly_latched);
    EXPECT_DOUBLE_EQ(tr.latch_stamp, 2.0);
    EXPECT_NEAR(tr.trig_v.x(), 0.3, 1e-12);
}

TEST_F(CoarseLatch, InvalidReadingIsNoTest) {
    ObstacleTracker tr;
    auto o = lt::applyReading(tr, Vector3d(5, 5, 5), Matrix3d::Zero(), 1.0);   // singular covariance
    EXPECT_FALSE(o.tested);
    EXPECT_FALSE(tr.latched);
    o = lt::applyReading(tr, Vector3d(NAN, 0, 0), diagS(), 1.0);
    EXPECT_FALSE(o.tested);
    EXPECT_FALSE(tr.latched);
    // frame not usable for init_vel: latches, but the reading is not marked as sendable
    o = lt::applyReading(tr, Vector3d(0.3, 0.4, 0.3), diagS(), 1.0, false);
    EXPECT_TRUE(tr.latched);
    EXPECT_FALSE(tr.trig_init_ok);
}

TEST_F(CoarseLatch, CorrelatedSigmaT18) {
    ObstacleTracker tr;
    Matrix3d S;
    S << 2, 1, 0, 1, 2, 0, 0, 0, 1;
    auto o = lt::applyReading(tr, Vector3d(3, -3, 0), S, 1.0);   // T = 18 (dyntest_test)
    EXPECT_NEAR(o.T, 18.0, 1e-9);
    EXPECT_TRUE(tr.latched);
}

TEST(StampTrackMapTest, LookupLatenessAndPruning) {
    lt::StampTrackMap m(3);
    m.record(10.000, {7, 8}, {7, 8});
    m.record(10.067, {7, 9}, {7, 9});
    EXPECT_EQ(m.lookup(10.000, 8), 8);
    EXPECT_EQ(m.lookup(10.067, 9), 9);
    EXPECT_EQ(m.lookup(10.067, 8), -1);        // box 8 was not published at that stamp
    EXPECT_EQ(m.lookup(10.5, 7), -1);          // unknown stamp
    EXPECT_FALSE(m.isLate(10.067));            // newest frame: a reading for it is on time
    EXPECT_TRUE(m.isLate(10.000));             // a newer frame has been published: late
    m.record(10.133, {7}, {7});
    m.record(10.200, {7}, {7});                // capacity 3: the 10.000 frame is dropped
    EXPECT_EQ(m.size(), 3u);
    EXPECT_FALSE(m.hasStamp(10.000));
    EXPECT_EQ(m.lookup(10.000, 8), -1);
    EXPECT_EQ(m.lookup(10.2, 7), 7);
    EXPECT_EQ(lt::StampTrackMap::key(10.0000004), lt::StampTrackMap::key(10.0));   // stamps compare at microsecond resolution
}

namespace {
// independent hand KF: state [p; v], CV model, position measurement
void handPredict(Eigen::VectorXd& x, MatrixXd& P, double dt, double q_xy, double q_z) {
    const MatrixXd A = ObstacleTracker::makeA(dt);
    const MatrixXd Q = ObstacleTracker::makeQ(dt, q_xy, q_z);
    x = A * x;
    P = A * P * A.transpose() + Q;
}
void handPosUpdate(Eigen::VectorXd& x, MatrixXd& P, const Vector3d& z, const Matrix3d& R) {
    MatrixXd H = MatrixXd::Zero(3, 6);
    H(0, 0) = H(1, 1) = H(2, 2) = 1.0;
    const Matrix3d S = H * P * H.transpose() + R;
    const MatrixXd K = P * H.transpose() * S.inverse();
    x = x + K * (z - H * x);
    const MatrixXd IKH = MatrixXd::Identity(6, 6) - K * H;
    P = IKH * P * IKH.transpose() + K * R * K.transpose();
}
Eigen::VectorXd stateOf(const ObstacleTracker& t) {
    const auto o = t.getState();
    Eigen::VectorXd x(6);
    x << o.position, o.velocity;
    return x;
}
MatrixXd covOf(const ObstacleTracker& t) {
    MatrixXd P(6, 6);
    for (int i = 0; i < 6; ++i)
        for (int j = 0; j < 6; ++j) P(i, j) = t.getCovariance(i, j);
    return P;
}
}  // namespace

TEST_F(CoarseLatch, BirthFromInitVelMatchesHandKF) {
    const Matrix3d R0 = Matrix3d::Identity() * 0.01;
    const Vector3d p0(1, 2, 0.9), vinit(0.8, -0.4, 0.0);
    Matrix3d Pvv = Matrix3d::Zero();
    Pvv << 0.02, 0.005, 0, 0.005, 0.03, 0, 0, 0, 0.01;
    ObstacleTracker tr(1.0, 0.05);
    tr.initWithFeature(p0, Vector3d(0.5, 1.7, 0.5), {}, 10.0, 1, R0);
    // default birth (cited: ObstacleTracker.cpp initializeKalmanFilter): velocity 0, P_vv = 1.0 I
    EXPECT_EQ(stateOf(tr)(3), 0.0);
    EXPECT_EQ(tr.getCovariance(3, 3), 1.0);
    EXPECT_FALSE(tr.velInitExternal());
    ASSERT_TRUE(tr.initVelocity(vinit, Pvv));
    EXPECT_TRUE(tr.velInitExternal());
    EXPECT_NEAR((stateOf(tr).tail<3>() - vinit).norm(), 0.0, 1e-12);
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) EXPECT_NEAR(tr.getCovariance(3 + r, 3 + c), Pvv(r, c), 1e-12);
    EXPECT_NEAR(tr.getCovariance(0, 0), 0.01, 1e-12);   // position block (R0) untouched
    EXPECT_NEAR(tr.getCovariance(0, 3), 0.0, 1e-12);

    // first update 0.1 s later with a measurement that implies 5 m/s by finite difference: the warm start must NOT run
    Eigen::VectorXd x(6);
    x << p0, vinit;
    MatrixXd P = covOf(tr);
    const Vector3d z = p0 + Vector3d(0.5, 0.0, 0.0);
    const Matrix3d R = Matrix3d::Identity() * 0.0025;
    handPredict(x, P, 0.1, 1.0, 0.05);
    handPosUpdate(x, P, z, R);
    tr.updateWithFeature(z, Vector3d(0.5, 1.7, 0.5), R, {}, 10.1);
    EXPECT_LT((stateOf(tr) - x).cwiseAbs().maxCoeff(), 1e-9);
    EXPECT_LT((covOf(tr) - P).cwiseAbs().maxCoeff(), 1e-9);

    // control: the same birth without init_vel does warm-start (velocity seeded by finite difference, 5 m/s clamp)
    ObstacleTracker ctl(1.0, 0.05);
    ctl.initWithFeature(p0, Vector3d(0.5, 1.7, 0.5), {}, 10.0, 2, R0);
    ctl.updateWithFeature(z, Vector3d(0.5, 1.7, 0.5), R, {}, 10.1);
    EXPECT_GT(stateOf(ctl)(3), 3.0);
    EXPECT_LT(stateOf(tr)(3), 1.5);
}

TEST_F(CoarseLatch, InitVelRefusesNonFinite) {
    ObstacleTracker tr(1.0, 0.05);
    ObstacleTracker unit;
    EXPECT_FALSE(unit.initVelocity(Vector3d(1, 0, 0), Matrix3d::Identity()));   // uninitialised
    tr.initWithFeature(Vector3d(0, 0, 1), Vector3d(1, 1, 1), {}, 1.0, 1, Matrix3d::Identity() * 0.01);
    EXPECT_FALSE(tr.initVelocity(Vector3d(NAN, 0, 0), Matrix3d::Identity()));
    EXPECT_FALSE(tr.velInitExternal());
    EXPECT_EQ(tr.getCovariance(3, 3), 1.0);
}

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
