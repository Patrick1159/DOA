// Unit tests of the v1.1 round-5 additions (outlier_gate.h):
//  - a measurement outside the chi2 gate is an outlier: the pair is flagged, the track is not updated
//    and coasts (prediction only, lastUpdateTime and update_count unchanged)
//  - M-of-N confirmation: confirmed at the M-th hit, deleted after N frames with fewer than M hits,
//    tracks born in the current message are not advanced
//  - tentative tracks are not published
#include <gtest/gtest.h>
#include <umap/ObstacleTracker.h>
#include <umap/outlier_gate.h>
#include <Eigen/Dense>

using onboardDetector::ObstacleTracker;
using Eigen::Matrix3d;
using Eigen::Vector3d;
using namespace umap::outlier;

namespace {

const double kQxy = 1.0, kQz = 0.05, kGate = 11.34, kDt = 0.033;

Matrix3d R0() { return Matrix3d::Identity() * 0.0016; }  // sigma = 4 cm

/// Track born at t0 at (1, 2, 0.9) moving at 1 m/s along x, warmed up with 6 consistent updates.
ObstacleTracker warmTrack(double& t) {
    ObstacleTracker tr(kQxy, kQz);
    t = 100.0;
    tr.init(Vector3d(1, 2, 0.9), Vector3d(0.5, 1.7, 0.5), t, 3, "u", R0());
    for (int k = 1; k <= 6; ++k) {
        t += kDt;
        tr.update(Vector3d(1 + 1.0 * kDt * k, 2, 0.9), Vector3d(0.5, 1.7, 0.5), R0(), t);
    }
    return tr;
}

}  // namespace

TEST(OutlierGate, InsideGateIsInlierOutsideIsOutlier) {
    double t;
    std::vector<ObstacleTracker> trs{warmTrack(t)};
    const double tn = t + kDt;
    const Vector3d pred = trs[0].getState().position + trs[0].getState().velocity * kDt;
    std::vector<Vector3d> z{pred + Vector3d(0.01, 0, 0), pred + Vector3d(0.8, 0, 0)};  // 1 cm vs 80 cm off
    std::vector<Matrix3d> R{R0(), R0()};
    auto st = validatePairs(trs, {{0, 0}, {0, 1}}, z, R, tn, kGate);
    ASSERT_EQ(st.size(), 2u);
    EXPECT_TRUE(st[0].valid);
    EXPECT_FALSE(st[0].outlier);
    EXPECT_LT(st[0].d2, kGate);
    EXPECT_TRUE(st[1].valid);
    EXPECT_TRUE(st[1].outlier);
    EXPECT_GT(st[1].d2, kGate);
    // d2 agrees with the direct innovation
    Vector3d nu; Matrix3d S; double d2, ld;
    ASSERT_TRUE(trs[0].innovationAt(z[1], R[1], tn, nu, S));
    ASSERT_TRUE(ObstacleTracker::nis(nu, S, d2, ld));
    EXPECT_NEAR(st[1].d2, d2, 1e-9);
    // validation does not touch the tracker
    EXPECT_DOUBLE_EQ(trs[0].getStateTime(), t);
}

TEST(OutlierGate, OutlierSkipsUpdateAndTrackCoasts) {
    double t;
    ObstacleTracker coast = warmTrack(t);
    ObstacleTracker ref = coast;  // same history, will really update on the inlier
    const int n_updates = coast.update_count;
    const double last_upd = coast.getLastUpdateTime();
    const Vector3d p0 = coast.getState().position, v0 = coast.getState().velocity;
    const double tn = t + kDt;

    const Vector3d far = p0 + v0 * kDt + Vector3d(0.9, -0.5, 0.0);  // a 1 m jump of the detection centroid
    std::vector<ObstacleTracker> trs{coast};
    auto st = validatePairs(trs, {{0, 0}}, {far}, {R0()}, tn, kGate);
    ASSERT_TRUE(st[0].outlier);

    // node behaviour: an outlier pair is not updated; the unmatched track predicts
    coast.predictOnlyWithDimensionExpansion(tn, 0.5);
    EXPECT_EQ(coast.update_count, n_updates);                // no update
    EXPECT_DOUBLE_EQ(coast.getLastUpdateTime(), last_upd);   // still the last REAL observation
    EXPECT_DOUBLE_EQ(coast.getStateTime(), tn);              // but the state coasted to tn
    const Vector3d p1 = coast.getState().position;
    EXPECT_NEAR((p1 - (p0 + v0 * kDt)).norm(), 0.0, 1e-9);   // constant-velocity coast, the outlier had no effect
    EXPECT_LT((p1 - far).norm() - 1.0, 0.2);                 // (sanity: the outlier really was ~1 m away)
    EXPECT_GT((p1 - far).norm(), 0.9);

    // the covariance grew (no information was added), unlike an update on an inlier
    ref.predictTo(tn);
    EXPECT_NEAR(coast.getCovariance(0, 0), ref.getCovariance(0, 0), 1e-12);
    ObstacleTracker upd = warmTrack(t);
    upd.update(p0 + v0 * kDt, Vector3d(0.5, 1.7, 0.5), R0(), tn);
    EXPECT_LT(upd.getCovariance(0, 0), coast.getCovariance(0, 0));
    EXPECT_EQ(upd.update_count, n_updates + 1);
}

TEST(Confirmation, ConfirmedAtMthHitAndNotPublishedBefore) {
    const int M = 3, N = 5;
    std::vector<ObstacleTracker> trs;
    ObstacleTracker a(kQxy, kQz);
    a.init(Vector3d(0, 0, 1), Vector3d(0.5, 1.7, 0.5), 10.0, 1, "a", R0());
    EXPECT_EQ(beginConfirmation(a, M), ConfirmEvent::None);
    EXPECT_TRUE(a.tentative);
    trs.push_back(a);
    ObstacleTracker c(kQxy, kQz);  // a confirmed track next to it
    c.init(Vector3d(5, 0, 1), Vector3d(0.5, 1.7, 0.5), 10.0, 2, "c", R0());
    beginConfirmation(c, 1);       // M = 1 -> confirmed at birth
    EXPECT_FALSE(c.tentative);
    trs.push_back(c);

    auto pub = publishedIndices(trs);
    ASSERT_EQ(pub.size(), 1u);
    EXPECT_EQ(trs[pub[0]].track_id, 2);  // the tentative track is not published

    std::vector<std::pair<int, ConfirmEvent>> events;
    auto on = [&](const ObstacleTracker& tr, ConfirmEvent ev, int, int) { events.emplace_back(tr.track_id, ev); };
    // message 2: hit (2 hits of 3), message 3: miss, message 4: hit -> 3 hits at frame 4 <= N: confirmed
    advanceTentative(trs, {true, true}, 2, M, N, on);
    EXPECT_TRUE(trs[0].tentative);
    EXPECT_EQ(publishedIndices(trs).size(), 1u);
    advanceTentative(trs, {false, true}, 2, M, N, on);
    EXPECT_TRUE(trs[0].tentative);
    EXPECT_EQ(publishedIndices(trs).size(), 1u);
    advanceTentative(trs, {true, true}, 2, M, N, on);
    EXPECT_FALSE(trs[0].tentative);
    EXPECT_EQ(trs[0].conf_hits, 3);
    EXPECT_EQ(trs[0].conf_frames, 4);
    ASSERT_EQ(events.size(), 1u);
    EXPECT_EQ(events[0].second, ConfirmEvent::Confirmed);
    EXPECT_EQ(publishedIndices(trs).size(), 2u);  // now published
}

TEST(Confirmation, DeletedAfterNFramesWithoutMHits) {
    const int M = 3, N = 5;
    std::vector<ObstacleTracker> trs;
    ObstacleTracker a(kQxy, kQz);
    a.init(Vector3d(0, 0, 1), Vector3d(0.5, 1.7, 0.5), 10.0, 1, "a", R0());
    beginConfirmation(a, M);
    trs.push_back(a);
    int deleted = 0, confirmed = 0, last_frames = 0, last_hits = 0;
    auto on = [&](const ObstacleTracker&, ConfirmEvent ev, int fr, int h) {
        if (ev == ConfirmEvent::Deleted) { ++deleted; last_frames = fr; last_hits = h; }
        if (ev == ConfirmEvent::Confirmed) ++confirmed;
    };
    // frames 2..5: one hit at frame 3 -> 2 hits < M at frame N = 5 -> deleted exactly at frame 5
    for (int f = 2; f <= 4; ++f) {
        EXPECT_EQ(advanceTentative(trs, {f == 3}, 1, M, N, on), 0) << "frame " << f;
        ASSERT_EQ(trs.size(), 1u);
        EXPECT_TRUE(trs[0].tentative);
    }
    EXPECT_EQ(advanceTentative(trs, {false}, 1, M, N, on), 1);
    EXPECT_TRUE(trs.empty());
    EXPECT_EQ(deleted, 1);
    EXPECT_EQ(confirmed, 0);
    EXPECT_EQ(last_frames, N);
    EXPECT_EQ(last_hits, 2);
}

TEST(Confirmation, TrackBornThisMessageIsNotAdvanced) {
    const int M = 3, N = 5;
    std::vector<ObstacleTracker> trs;
    ObstacleTracker a(kQxy, kQz);
    a.init(Vector3d(0, 0, 1), Vector3d(0.5, 1.7, 0.5), 10.0, 1, "a", R0());
    beginConfirmation(a, M);
    trs.push_back(a);                         // born in this message: index >= n_old = 0
    advanceTentative(trs, {false}, 0, M, N, [](const ObstacleTracker&, ConfirmEvent, int, int) { FAIL(); });
    EXPECT_EQ(trs[0].conf_frames, 1);
    EXPECT_EQ(trs[0].conf_hits, 1);
}

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
