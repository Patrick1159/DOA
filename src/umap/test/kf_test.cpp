// Unit tests of the v1.1 constant-velocity Kalman tracker (spec K1-K2, D1-D3):
//  - Q(dt) is the discretised continuous white-noise-acceleration matrix
//  - every predict path (predictOnly, predictOnlyWithDimensionExpansion, the predict inside
//    update) propagates by the time since the KF state, recomputed on each call
//  - the update uses the per-measurement R in Joseph form
#include <gtest/gtest.h>
#include <umap/ObstacleTracker.h>
#include <Eigen/Dense>
#include <Eigen/Geometry>

using onboardDetector::ObstacleTracker;
using Eigen::MatrixXd;
using Eigen::Matrix3d;
using Eigen::Vector3d;

namespace {

const double kQxy = 1.3, kQz = 0.07;

// Independent hand-written model, state [x y z vx vy vz].
MatrixXd handA(double dt) {
    MatrixXd A = MatrixXd::Identity(6, 6);
    for (int a = 0; a < 3; ++a) A(a, a + 3) = dt;
    return A;
}

MatrixXd handQ(double dt, double qxy, double qz) {
    MatrixXd Q = MatrixXd::Zero(6, 6);
    const double q[3] = {qxy, qxy, qz};
    for (int a = 0; a < 3; ++a) {
        Q(a, a) = q[a] * dt * dt * dt / 3.0;
        Q(a, a + 3) = Q(a + 3, a) = q[a] * dt * dt / 2.0;
        Q(a + 3, a + 3) = q[a] * dt;
    }
    return Q;
}

MatrixXd propagate(const MatrixXd& P, double dt) {
    return handA(dt) * P * handA(dt).transpose() + handQ(dt, kQxy, kQz);
}

MatrixXd handUpdate(const MatrixXd& P, const Matrix3d& R) {
    MatrixXd H = MatrixXd::Zero(3, 6);
    H.block(0, 0, 3, 3) = Matrix3d::Identity();
    MatrixXd S = H * P * H.transpose() + R;
    MatrixXd K = P * H.transpose() * S.inverse();
    MatrixXd IKH = MatrixXd::Identity(6, 6) - K * H;
    return IKH * P * IKH.transpose() + K * R * K.transpose();
}

MatrixXd covOf(const ObstacleTracker& t) {
    MatrixXd P(6, 6);
    for (int i = 0; i < 6; ++i)
        for (int j = 0; j < 6; ++j) P(i, j) = t.getCovariance(i, j);
    return P;
}

Matrix3d anisoR() {
    Matrix3d R = Matrix3d::Zero();
    R(0, 0) = 0.002; R(1, 1) = 0.003; R(2, 2) = 0.04; R(0, 2) = R(2, 0) = 0.001;
    return R;
}

ObstacleTracker makeTracker(double t0, const Matrix3d& R0) {
    ObstacleTracker tr(kQxy, kQz);
    tr.init(Vector3d(1, 2, 0.9), Vector3d(0.5, 1.7, 0.5), t0, 7, "uuid", R0);
    return tr;
}

MatrixXd P0(const Matrix3d& R0) {
    MatrixXd P = MatrixXd::Identity(6, 6);
    P.block(0, 0, 3, 3) = R0;
    return P;
}

}  // namespace

TEST(ProcessNoise, MatchesFormula) {
    for (double dt : {0.033, 0.1, 0.5}) {
        MatrixXd Q = ObstacleTracker::makeQ(dt, kQxy, kQz);
        MatrixXd E = handQ(dt, kQxy, kQz);
        EXPECT_LT((Q - E).cwiseAbs().maxCoeff(), 1e-15) << "dt=" << dt;
        // explicit x-axis entries
        EXPECT_NEAR(Q(0, 0), kQxy * dt * dt * dt / 3.0, 1e-15);
        EXPECT_NEAR(Q(0, 3), kQxy * dt * dt / 2.0, 1e-15);
        EXPECT_NEAR(Q(3, 3), kQxy * dt, 1e-15);
        EXPECT_NEAR(Q(2, 2), kQz * dt * dt * dt / 3.0, 1e-15);   // z axis uses q_z
        EXPECT_NEAR(Q(5, 5), kQz * dt, 1e-15);
        EXPECT_NEAR(Q(0, 1), 0.0, 0.0);                          // axes are independent
    }
}

TEST(Init, PositionBlockIsFirstR) {
    Matrix3d R0 = anisoR();
    ObstacleTracker tr = makeTracker(10.0, R0);
    EXPECT_LT((covOf(tr) - P0(R0)).cwiseAbs().maxCoeff(), 1e-15);
}

TEST(PredictPaths, PredictOnlyPropagatesByTimeSinceState) {
    Matrix3d R0 = anisoR();
    ObstacleTracker tr = makeTracker(10.0, R0);
    tr.predictOnly(10.1);
    MatrixXd P1 = propagate(P0(R0), 0.1);
    EXPECT_LT((covOf(tr) - P1).cwiseAbs().maxCoeff(), 1e-12);
    EXPECT_NEAR(tr.getStateTime(), 10.1, 1e-12);
    EXPECT_NEAR(tr.getLastUpdateTime(), 10.0, 1e-12); // last real observation unchanged

    // a second call to the same time must not propagate again
    tr.predictOnly(10.1);
    EXPECT_LT((covOf(tr) - P1).cwiseAbs().maxCoeff(), 1e-12);

    // a later call propagates by the new gap only (0.25), not by 0.35 since the observation
    tr.predictOnly(10.35);
    EXPECT_LT((covOf(tr) - propagate(P1, 0.25)).cwiseAbs().maxCoeff(), 1e-12);
}

TEST(PredictPaths, DimensionExpansionRecomputesDt) {
    Matrix3d R0 = anisoR();
    ObstacleTracker tr = makeTracker(10.0, R0);
    tr.predictOnlyWithDimensionExpansion(10.1, 0.3);
    MatrixXd P1 = propagate(P0(R0), 0.1);
    EXPECT_LT((covOf(tr) - P1).cwiseAbs().maxCoeff(), 1e-12);
    tr.predictOnlyWithDimensionExpansion(10.1, 0.3);   // same time: no second propagation
    EXPECT_LT((covOf(tr) - P1).cwiseAbs().maxCoeff(), 1e-12);
    tr.predictOnlyWithDimensionExpansion(10.4, 0.3);   // new gap 0.3, not the stale 0.1
    EXPECT_LT((covOf(tr) - propagate(P1, 0.3)).cwiseAbs().maxCoeff(), 1e-12);
    // dimension expansion itself: original * rate * time since observation (0.4 s)
    EXPECT_NEAR(tr.box_dimensions.x(), 0.5 * (1.0 + 0.3 * 0.4), 1e-12);
}

TEST(PredictPaths, UpdateUsesTimeSinceStateAndPerMeasurementR) {
    Matrix3d R0 = anisoR();
    Matrix3d R = anisoR() * 4.0;
    ObstacleTracker tr = makeTracker(10.0, R0);
    tr.predictOnlyWithDimensionExpansion(10.1, 0.3);   // state moves to 10.1, lastUpdate stays 10.0
    MatrixXd P1 = propagate(P0(R0), 0.1);

    tr.update(Vector3d(1.1, 2.0, 0.9), Vector3d(0.5, 1.7, 0.5), R, 10.35);
    // predict over t2 - t1 = 0.25 (not 0.35 since the last observation), then Joseph update with R
    MatrixXd expected = handUpdate(propagate(P1, 0.25), R);
    EXPECT_LT((covOf(tr) - expected).cwiseAbs().maxCoeff(), 1e-12);
    EXPECT_NEAR(tr.getStateTime(), 10.35, 1e-12);
    EXPECT_NEAR(tr.getLastUpdateTime(), 10.35, 1e-12);
    EXPECT_LT((covOf(tr) - covOf(tr).transpose()).cwiseAbs().maxCoeff(), 1e-14); // symmetric (Joseph)

    // the update's own innovation statistics were computed before the update
    const auto& st = tr.getLastUpdateStat();
    ASSERT_TRUE(st.valid);
    MatrixXd Pm = propagate(P1, 0.25);
    Matrix3d S = Pm.block(0, 0, 3, 3) + R;
    EXPECT_NEAR(st.logdetS, std::log(S.determinant()), 1e-10);
    EXPECT_NEAR(st.d2, st.nu.dot(S.inverse() * st.nu), 1e-10);
    EXPECT_NEAR(st.t_since_update, 0.35, 1e-12);
}

TEST(PredictPaths, UpdateAtStateTimeDoesNotPropagate) {
    Matrix3d R0 = anisoR();
    ObstacleTracker tr = makeTracker(10.0, R0);
    tr.predictOnly(10.2);
    MatrixXd P1 = propagate(P0(R0), 0.2);
    tr.update(Vector3d(1, 2, 0.9), Vector3d(0.5, 1.7, 0.5), R0, 10.2);
    EXPECT_LT((covOf(tr) - handUpdate(P1, R0)).cwiseAbs().maxCoeff(), 1e-12);
}

TEST(Innovation, ConstCopyPredictsToCandidateTime) {
    Matrix3d R0 = anisoR();
    Matrix3d R = anisoR() * 2.0;
    ObstacleTracker tr = makeTracker(10.0, R0);
    tr.predictOnly(10.1);
    MatrixXd Pbefore = covOf(tr);
    Vector3d before = tr.getState().position;

    Vector3d z(1.3, 2.1, 0.9), nu;
    Matrix3d S;
    ASSERT_TRUE(tr.innovationAt(z, R, 10.5, nu, S));
    MatrixXd Pm = propagate(Pbefore, 0.4);
    EXPECT_LT((S - (Pm.block(0, 0, 3, 3) + R)).cwiseAbs().maxCoeff(), 1e-12);
    EXPECT_LT((nu - (z - Vector3d(1, 2, 0.9))).cwiseAbs().maxCoeff(), 1e-12); // v = 0 so no drift

    // tracker untouched
    EXPECT_LT((covOf(tr) - Pbefore).cwiseAbs().maxCoeff(), 0.0 + 1e-300);
    EXPECT_NEAR(tr.getStateTime(), 10.1, 1e-12);
    EXPECT_LT((tr.getState().position - before).norm(), 1e-300);

    double d2, logdet;
    ASSERT_TRUE(ObstacleTracker::nis(nu, S, d2, logdet));
    EXPECT_NEAR(d2, nu.dot(S.inverse() * nu), 1e-10);
    EXPECT_NEAR(logdet, std::log(S.determinant()), 1e-10);
}

// ---- Q in a gravity frame, rotated into the filter's frame (makeQRot) ----

namespace {
// optical <- legacy camera frame (x fwd, y left, z up): transpose of R_leg_opt = [[0,0,1],[-1,0,0],[0,-1,0]]
Matrix3d opticalFromLegacy() {
    Matrix3d G;
    G << 0, -1, 0,
         0, 0, -1,
         1, 0, 0;
    return G;
}
}  // namespace

TEST(GravityQ, IdentityReproducesMakeQ) {
    for (double dt : {0.033, 0.1, 0.5}) {
        MatrixXd Q = ObstacleTracker::makeQRot(dt, kQxy, kQz, Matrix3d::Identity());
        EXPECT_LT((Q - ObstacleTracker::makeQ(dt, kQxy, kQz)).cwiseAbs().maxCoeff(), 1e-15) << "dt=" << dt;
    }
}

TEST(GravityQ, OpticalFrameVerticalVarianceLandsOnOpticalY) {
    const Matrix3d G = opticalFromLegacy();
    ASSERT_NEAR(G.determinant(), 1.0, 1e-12);                                   // a proper rotation
    ASSERT_LT((G * Vector3d(0, 0, 1) - Vector3d(0, -1, 0)).norm(), 1e-15);      // legacy up = optical -y
    for (double dt : {0.033, 0.1, 0.5}) {
        MatrixXd Q = ObstacleTracker::makeQRot(dt, kQxy, kQz, G);
        const double p = dt * dt * dt / 3.0, c = dt * dt / 2.0, v = dt;
        // optical y (vertical): q_z; optical x (lateral) and z (depth, forward): q_xy
        EXPECT_NEAR(Q(1, 1), kQz * p, 1e-15);
        EXPECT_NEAR(Q(4, 4), kQz * v, 1e-15);
        EXPECT_NEAR(Q(1, 4), kQz * c, 1e-15);
        EXPECT_NEAR(Q(0, 0), kQxy * p, 1e-15);
        EXPECT_NEAR(Q(2, 2), kQxy * p, 1e-15);
        EXPECT_NEAR(Q(3, 3), kQxy * v, 1e-15);
        EXPECT_NEAR(Q(5, 5), kQxy * v, 1e-15);
        EXPECT_NEAR(Q(0, 3), kQxy * c, 1e-15);
        EXPECT_NEAR(Q(2, 5), kQxy * c, 1e-15);
        // the optical axes stay independent (the rotation is a signed permutation)
        EXPECT_NEAR(Q(0, 1), 0.0, 1e-15);
        EXPECT_NEAR(Q(1, 2), 0.0, 1e-15);
        EXPECT_NEAR(Q(0, 2), 0.0, 1e-15);
        EXPECT_NEAR(Q(0, 4), 0.0, 1e-15);
        EXPECT_LT((Q - Q.transpose()).cwiseAbs().maxCoeff(), 1e-15);
    }
}

TEST(GravityQ, GeneralRotationMatchesGbQGbT) {
    // a non-trivial rotation (tilted camera): independent hand computation per 3x3 block
    const double a = 0.3;
    Matrix3d G = Eigen::AngleAxisd(a, Vector3d(1, 2, 3).normalized()).toRotationMatrix() * opticalFromLegacy();
    const double dt = 0.1;
    MatrixXd Q = ObstacleTracker::makeQRot(dt, kQxy, kQz, G);
    Matrix3d Dq = Vector3d(kQxy, kQxy, kQz).asDiagonal();
    EXPECT_LT((Q.block(0, 0, 3, 3) - G * Dq * G.transpose() * (dt * dt * dt / 3.0)).cwiseAbs().maxCoeff(), 1e-15);
    EXPECT_LT((Q.block(0, 3, 3, 3) - G * Dq * G.transpose() * (dt * dt / 2.0)).cwiseAbs().maxCoeff(), 1e-15);
    EXPECT_LT((Q.block(3, 3, 3, 3) - G * Dq * G.transpose() * dt).cwiseAbs().maxCoeff(), 1e-15);
    // total variance rate is rotation invariant
    EXPECT_NEAR(Q.block(3, 3, 3, 3).trace(), (2 * kQxy + kQz) * dt, 1e-14);
}

TEST(GravityQ, TrackerPredictUsesRotatedQ) {
    const Matrix3d G = opticalFromLegacy();
    Matrix3d R0 = anisoR();
    ObstacleTracker tr(kQxy, kQz, G);
    tr.init(Vector3d(1, 2, 0.9), Vector3d(0.5, 1.7, 0.5), 10.0, 7, "uuid", R0);
    tr.predictOnly(10.1);
    MatrixXd Q = ObstacleTracker::makeQRot(0.1, kQxy, kQz, G);
    MatrixXd expected = handA(0.1) * P0(R0) * handA(0.1).transpose() + Q;
    EXPECT_LT((covOf(tr) - expected).cwiseAbs().maxCoeff(), 1e-12);
    // changing G afterwards changes the next predict (the nodes set it once per frame)
    tr.setGravityRotation(Matrix3d::Identity());
    MatrixXd Pb = covOf(tr);
    tr.predictOnly(10.2);
    MatrixXd expected2 = handA(0.1) * Pb * handA(0.1).transpose() + ObstacleTracker::makeQ(0.1, kQxy, kQz);
    EXPECT_LT((covOf(tr) - expected2).cwiseAbs().maxCoeff(), 1e-12);
    // innovationAt uses the same Q
    tr.setGravityRotation(G);
    Vector3d nu; Matrix3d S;
    MatrixXd Pc = covOf(tr);
    ASSERT_TRUE(tr.innovationAt(Vector3d(1, 2, 0.9), R0, 10.3, nu, S));
    MatrixXd Pm = handA(0.1) * Pc * handA(0.1).transpose() + ObstacleTracker::makeQRot(0.1, kQxy, kQz, G);
    EXPECT_LT((S - (Pm.block(0, 0, 3, 3) + R0)).cwiseAbs().maxCoeff(), 1e-12);
}

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
