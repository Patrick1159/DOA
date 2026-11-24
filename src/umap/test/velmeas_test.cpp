// Unit tests of the velocity measurement update (switch 1, legacy/velmeas): z = v, H_v = [0 I], R = Sigma_v.
//  - closed-form numbers for a diagonal prior (hand-computed, see comments)
//  - correlated prior after a predict, compared with an independent matrix implementation (Joseph and legacy form)
//  - innovation statistics (d2, ln|S|) are those of the prior, and an uninitialised tracker is refused
#include <gtest/gtest.h>
#include <umap/ObstacleTracker.h>
#include <umap/legacy_flags.h>
#include <Eigen/Dense>
#include <cmath>

using onboardDetector::ObstacleTracker;
using Eigen::MatrixXd;
using Eigen::Matrix3d;
using Eigen::Vector3d;

namespace {

MatrixXd covOf(const ObstacleTracker& t) {
    MatrixXd P(6, 6);
    for (int i = 0; i < 6; ++i)
        for (int j = 0; j < 6; ++j) P(i, j) = t.getCovariance(i, j);
    return P;
}

}  // namespace

namespace {
Eigen::VectorXd stateOf(const ObstacleTracker& t) {
    const auto o = t.getState();
    Eigen::VectorXd x(6);
    x << o.position, o.velocity;
    return x;
}

// Independent hand-written update with H = [0 I]: returns the posterior and the innovation statistics.
void handVelUpdate(Eigen::VectorXd& x, MatrixXd& P, const Vector3d& v, const Matrix3d& R, bool joseph, double& d2, double& logdet) {
    MatrixXd H = MatrixXd::Zero(3, 6);
    H(0, 3) = H(1, 4) = H(2, 5) = 1.0;
    const Vector3d nu = v - H * x;
    const Matrix3d S = H * P * H.transpose() + R;
    d2 = nu.dot(S.inverse() * nu);
    logdet = std::log(S.determinant());
    const MatrixXd K = P * H.transpose() * S.inverse();
    x = x + K * nu;
    const MatrixXd IKH = MatrixXd::Identity(6, 6) - K * H;
    P = joseph ? MatrixXd(IKH * P * IKH.transpose() + K * R * K.transpose()) : MatrixXd(IKH * P);
}

class VelMeas : public ::testing::Test {
protected:
    umap::legacy::Flags saved_;
    void SetUp() override { saved_ = umap::legacy::flags(); umap::legacy::flags() = umap::legacy::Flags(); }
    void TearDown() override { umap::legacy::flags() = saved_; }
};
}  // namespace

// Prior after init: x = (1, 2, 0.9, 0, 0, 0), P = diag(0.1, 0.1, 0.1, 1, 1, 1) (position block = R0, velocity 1.0, no cross terms).
// Measurement v = (0.5, -0.2, 0.1), Sigma = diag(0.04, 0.09, 0.01). By hand, per axis (position and velocity decouple):
//   S_a = 1 + r_a = 1.04, 1.09, 1.01;  K_a = 1 / S_a = 0.961538, 0.917431, 0.990099
//   v_post = K_a * v_a = 0.480769, -0.183486, 0.099010;  P_vv,a = r_a / (1 + r_a) = 0.038462, 0.082569, 0.009901
//   position and P_pp unchanged; d2 = 0.25/1.04 + 0.04/1.09 + 0.01/1.01 = 0.286983;  ln|S| = ln(1.04 * 1.09 * 1.01) = 0.135.
TEST_F(VelMeas, ClosedFormDiagonalPrior) {
    Matrix3d R0 = Matrix3d::Identity() * 0.1;
    ObstacleTracker tr(1.0, 0.05);
    tr.init(Vector3d(1, 2, 0.9), Vector3d(0.5, 1.7, 0.5), 10.0, 1, "u", R0);
    Matrix3d Sig = Matrix3d::Zero();
    Sig(0, 0) = 0.04; Sig(1, 1) = 0.09; Sig(2, 2) = 0.01;
    double d2 = -1, logdet = 0;
    ASSERT_TRUE(tr.velocityUpdate(Vector3d(0.5, -0.2, 0.1), Sig, d2, logdet));
    const Eigen::VectorXd x = stateOf(tr);
    EXPECT_NEAR(x(0), 1.0, 1e-12);
    EXPECT_NEAR(x(1), 2.0, 1e-12);
    EXPECT_NEAR(x(2), 0.9, 1e-12);
    EXPECT_NEAR(x(3), 0.480769, 1e-6);
    EXPECT_NEAR(x(4), -0.183486, 1e-6);
    EXPECT_NEAR(x(5), 0.099010, 1e-6);
    EXPECT_NEAR(tr.getCovariance(3, 3), 0.038462, 1e-6);
    EXPECT_NEAR(tr.getCovariance(4, 4), 0.082569, 1e-6);
    EXPECT_NEAR(tr.getCovariance(5, 5), 0.009901, 1e-6);
    EXPECT_NEAR(tr.getCovariance(0, 0), 0.1, 1e-12);
    EXPECT_NEAR(d2, 0.286983, 1e-6);
    EXPECT_NEAR(logdet, std::log(1.04 * 1.09 * 1.01), 1e-12);
}

// After a predict of 0.1 s the position and velocity blocks are correlated (P_pv = 0.1 q_a-term + P_vv dt), so a velocity
// measurement also moves the position. Compare with the independent matrix implementation, Joseph and v1 (I-KH)P form.
TEST_F(VelMeas, CorrelatedPriorMatchesIndependentUpdate) {
    for (bool legacy_update : {false, true}) {
        umap::legacy::flags().update = legacy_update;
        Matrix3d R0 = Matrix3d::Identity() * 0.1;
        ObstacleTracker tr(1.0, 0.05);
        tr.init(Vector3d(1, 2, 0.9), Vector3d(0.5, 1.7, 0.5), 10.0, 1, "u", R0);
        tr.predictOnly(10.1);
        Eigen::VectorXd x = stateOf(tr);
        MatrixXd P = covOf(tr);
        ASSERT_GT(std::abs(P(0, 3)), 0.05);   // dt * P_vv = 0.1: the blocks are correlated
        Matrix3d Sig = Matrix3d::Zero();
        Sig(0, 0) = 0.05; Sig(1, 1) = 0.02; Sig(2, 2) = 0.08; Sig(0, 2) = Sig(2, 0) = 0.01;
        const Vector3d v(0.7, -0.3, 0.2);
        double d2 = 0, logdet = 0, d2h = 0, logdeth = 0;
        handVelUpdate(x, P, v, Sig, !legacy_update, d2h, logdeth);
        ASSERT_TRUE(tr.velocityUpdate(v, Sig, d2, logdet));
        EXPECT_LT((stateOf(tr) - x).cwiseAbs().maxCoeff(), 1e-12) << "legacy_update=" << legacy_update;
        EXPECT_LT((covOf(tr) - P).cwiseAbs().maxCoeff(), 1e-12) << "legacy_update=" << legacy_update;
        EXPECT_NEAR(d2, d2h, 1e-12);
        EXPECT_NEAR(logdet, logdeth, 1e-12);
        EXPECT_GT(std::abs(stateOf(tr)(0) - 1.0), 1e-3);   // the position moved through the cross terms
    }
}

TEST_F(VelMeas, UninitialisedTrackerIsRefused) {
    ObstacleTracker tr(1.0, 0.05);
    double d2 = 0, logdet = 0;
    EXPECT_FALSE(tr.velocityUpdate(Vector3d(0, 0, 0), Matrix3d::Identity() * 0.01, d2, logdet));
}

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
