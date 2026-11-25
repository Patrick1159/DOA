// Unit tests of the stage-2 M-of-N confirmation of the coarse latch (coarse_latch.h, dyntest/confirm_m, dyntest/confirm_n):
//  - M = N = 1 equals the single-reading latch L1 (a verbatim copy of the previous applyReading is the reference) on a random sequence, in outcome and
//    in every stored field
//  - 3-of-5: latches on the 3rd pass inside a window of 5; no latch when the passes are spread so that no 5-window holds 3
//  - invalid readings are not tests and are not stored in the window
//  - a latched track never reverts and never overwrites the stored reading
//  - trig_v / trig_cov / T_trigger / latch_stamp come from the reading that completes the M-th pass
//  - v1 fusion (dyntest/fuse_v1, applyReading's v1_ok): off = old behaviour; v1 false = no latch even on a pass; v1 true + pass = latch; with 3-of-5
// Numbers (Sigma = diag(0.01, 0.04, 0.09), see coarse_latch_test): v = (0.3, 0.4, 0.3) -> T = 14 (pass); v = (0.3, 0.2, 0.1) -> T = 10.11 (fail).
#include <gtest/gtest.h>
#include <umap/coarse_latch.h>
#include <Eigen/Dense>
#include <cmath>
#include <cstdlib>
#include <string>
#include <vector>

using onboardDetector::ObstacleTracker;
using Eigen::Matrix3d;
using Eigen::Vector3d;
namespace lt = umap::latch;

namespace {
Matrix3d diagS() { return Vector3d(0.01, 0.04, 0.09).asDiagonal(); }

// Reference: applyReading before the M-of-N confirmation (latch L1), verbatim.
lt::Outcome applyReadingOld(ObstacleTracker& tr, const Vector3d& v, const Matrix3d& Sigma, double stamp, bool init_ok = true,
                            double threshold = umap::dyntest::kChi2_3_99) {
    lt::Outcome o;
    double T = 0.0;
    if (!umap::dyntest::significance(v, Sigma, T)) return o;
    o.tested = true;
    o.T = T;
    o.pass = T > threshold;
    if (o.pass && !tr.latched) {
        tr.latched = true;
        tr.latch_stamp = stamp;
        tr.T_trigger = T;
        tr.trig_v = v;
        tr.trig_cov = 0.5 * (Sigma + Sigma.transpose());
        tr.trig_init_ok = init_ok;
        o.newly_latched = true;
    }
    return o;
}

// i-th passing / failing reading: distinct velocities so that the stored reading identifies which reading it came from.
Vector3d passV(int i) { return Vector3d(0.3 + 0.01 * i, 0.4, 0.3); }   // T > 14 > 11.3449
Vector3d failV(int i) { return Vector3d(0.3, 0.2 - 0.001 * i, 0.1); }  // T < 10.2
Matrix3d invalidS() { Matrix3d S = diagS(); S(1, 1) = -1.0; return S; }   // not positive definite -> not a test

lt::Outcome feed(ObstacleTracker& tr, bool pass, int i, int m, int n) {
    return lt::applyReading(tr, pass ? passV(i) : failV(i), diagS(), 100.0 + i, true, umap::dyntest::kChi2_3_99, m, n);
}
// Feeds a pass/fail pattern ('1' / '0'); returns the index of the reading that latched, -1 if none.
int run(ObstacleTracker& tr, const std::string& pat, int m, int n) {
    int at = -1;
    for (size_t i = 0; i < pat.size(); ++i) {
        const auto o = feed(tr, pat[i] == '1', static_cast<int>(i), m, n);
        if (o.newly_latched) {
            EXPECT_EQ(at, -1);
            at = static_cast<int>(i);
        }
    }
    return at;
}

bool sameBits(double a, double b) { return (std::isnan(a) && std::isnan(b)) || a == b; }

void expectSameTracker(const ObstacleTracker& a, const ObstacleTracker& b) {
    EXPECT_EQ(a.latched, b.latched);
    EXPECT_TRUE(sameBits(a.latch_stamp, b.latch_stamp));
    EXPECT_TRUE(sameBits(a.T_trigger, b.T_trigger));
    EXPECT_TRUE(a.trig_v == b.trig_v);
    EXPECT_TRUE(a.trig_cov == b.trig_cov);
    EXPECT_EQ(a.trig_init_ok, b.trig_init_ok);
}
}  // namespace

TEST(CoarseConfirm, OneOfOneEqualsOldLatchOnRandomSequence) {
    std::srand(12345);
    for (int trial = 0; trial < 300; ++trial) {
        ObstacleTracker ref, def, one;   // old function / new function with default params / new function with explicit 1 of 1
        for (int i = 0; i < 40; ++i) {
            const int kind = std::rand() % 4;   // 0 pass, 1 fail, 2 random velocity, 3 invalid covariance
            const Vector3d rnd((std::rand() % 100) / 100.0 - 0.5, (std::rand() % 100) / 100.0 - 0.5, (std::rand() % 100) / 100.0 - 0.5);
            const Vector3d v = kind == 0 ? passV(i) : kind == 1 ? failV(i) : rnd;
            const Matrix3d S = kind == 3 ? invalidS() : diagS();
            const bool ok = (std::rand() % 2) == 0;
            const double stamp = 10.0 + i;
            const auto r = applyReadingOld(ref, v, S, stamp, ok);
            const auto d = lt::applyReading(def, v, S, stamp, ok);
            const auto e = lt::applyReading(one, v, S, stamp, ok, umap::dyntest::kChi2_3_99, 1, 1);
            for (const auto* o : {&d, &e}) {
                EXPECT_EQ(o->tested, r.tested);
                EXPECT_TRUE(sameBits(o->T, r.T));
                EXPECT_EQ(o->pass, r.pass);
                EXPECT_EQ(o->newly_latched, r.newly_latched);
            }
            expectSameTracker(ref, def);
            expectSameTracker(ref, one);
        }
    }
}

TEST(CoarseConfirm, ThreeOfFiveLatchesOnThirdPassInWindow) {
    { ObstacleTracker tr; EXPECT_EQ(run(tr, "1011", 3, 5), 3); }          // passes at 0, 2, 3: the third pass (index 3) is inside the window
    { ObstacleTracker tr; EXPECT_EQ(run(tr, "10001", 3, 5), -1); }        // 2 passes only
    { ObstacleTracker tr; EXPECT_EQ(run(tr, "1100001", 3, 5), -1); }      // the 2 early passes have left the 5-window when the third arrives
    { ObstacleTracker tr; EXPECT_EQ(run(tr, "1000110", 3, 5), -1); }      // idx 5 window 0,0,0,1,1 -> 2; idx 6 window 0,0,1,1,0 -> 2
    { ObstacleTracker tr; EXPECT_EQ(run(tr, "101001", 3, 5), -1); }       // idx 5 window 0,1,0,0,1 -> 2
    { ObstacleTracker tr; EXPECT_EQ(run(tr, "10001101", 3, 5), 7); }      // idx 7 window 0,1,1,0,1 -> 3 passes
}

TEST(CoarseConfirm, NoLatchWhenPassesSpreadSoNoWindowHoldsThree) {
    // period 3 with N = 5: any 5 consecutive readings hold at most 2 passes
    std::string pat;
    for (int i = 0; i < 60; ++i) pat += (i % 3 == 0) ? '1' : '0';
    ObstacleTracker tr;
    EXPECT_EQ(run(tr, pat, 3, 5), -1);
    EXPECT_TRUE(!tr.latched);
    // the same readings latch under 2 of 5 at index 3 (window 0..3 holds the passes at 0 and 3)
    ObstacleTracker t2;
    EXPECT_EQ(run(t2, pat, 2, 5), 3);
}

TEST(CoarseConfirm, PassCountIsPassesInLastNValid) {
    ObstacleTracker tr;
    const std::string pat = "1101001";
    const int expect[] = {1, 2, 2, 3, 3, 2, 2};   // N = 5 -> windows 1 / 11 / 110 / 1101 / 11010 / 10100 / 01001
    for (size_t i = 0; i < pat.size(); ++i) EXPECT_EQ(feed(tr, pat[i] == '1', static_cast<int>(i), 5, 5).pass_count, expect[i]);
}

TEST(CoarseConfirm, InvalidReadingsAreSkipped) {
    ObstacleTracker tr;
    auto tick = [&](bool pass, int i) { return feed(tr, pass, i, 3, 5); };
    auto bad = [&](int i) { return lt::applyReading(tr, passV(i), invalidS(), 100.0 + i, true, umap::dyntest::kChi2_3_99, 3, 5); };
    EXPECT_TRUE(!tick(true, 0).newly_latched);
    // five invalid readings (would push the first pass out of a 5-window if they were stored)
    for (int k = 1; k <= 5; ++k) {
        const auto o = bad(k);
        EXPECT_TRUE(!o.tested);
        EXPECT_TRUE(!o.newly_latched);
        EXPECT_EQ(o.pass_count, 0);
    }
    EXPECT_EQ(tr.conf_hist.size(), 1u);
    EXPECT_TRUE(!tick(true, 6).newly_latched);   // 2 passes, the invalid readings did not age the first one
    EXPECT_TRUE(!tr.latched);
    const auto o = tick(true, 7);
    EXPECT_TRUE(o.newly_latched);                // third valid pass
    EXPECT_EQ(o.pass_count, 3);
    EXPECT_TRUE(tr.latched);
}

TEST(CoarseConfirm, NoRevertAfterLatch) {
    ObstacleTracker tr;
    EXPECT_EQ(run(tr, "111", 3, 5), 2);
    EXPECT_TRUE(tr.latched);
    const Vector3d v = tr.trig_v;
    const double stamp = tr.latch_stamp, T = tr.T_trigger;
    for (int i = 10; i < 30; ++i) {   // 20 failing readings: window empties of passes, the latch stays
        const auto o = feed(tr, false, i, 3, 5);
        EXPECT_TRUE(!o.newly_latched);
        EXPECT_TRUE(tr.latched);
    }
    for (int i = 30; i < 40; ++i) {   // later passing readings do not overwrite the stored reading
        const auto o = feed(tr, true, i, 3, 5);
        EXPECT_TRUE(!o.newly_latched);
        EXPECT_TRUE(tr.latched);
    }
    EXPECT_TRUE(tr.trig_v == v);
    EXPECT_TRUE(tr.latch_stamp == stamp);
    EXPECT_TRUE(tr.T_trigger == T);
}

TEST(CoarseConfirm, TriggerFieldsComeFromCompletingReading) {
    ObstacleTracker tr;
    // pattern 1 0 1 0 1: passes at index 0, 2, 4; the third pass (index 4) completes 3 of 5
    const std::string pat = "10101";
    for (size_t i = 0; i < pat.size(); ++i) feed(tr, pat[i] == '1', static_cast<int>(i), 3, 5);
    EXPECT_TRUE(tr.latched);
    EXPECT_TRUE(tr.trig_v == passV(4));
    EXPECT_TRUE(tr.latch_stamp == 104.0);
    double T = 0.0;
    EXPECT_TRUE(umap::dyntest::significance(passV(4), diagS(), T));
    EXPECT_TRUE(tr.T_trigger == T);
    EXPECT_TRUE(tr.trig_cov == diagS());
    EXPECT_TRUE(tr.trig_init_ok);
    // init_ok = false of the completing reading is what is stored
    ObstacleTracker t2;
    lt::applyReading(t2, passV(0), diagS(), 1.0, true, umap::dyntest::kChi2_3_99, 2, 3);
    lt::applyReading(t2, passV(1), diagS(), 2.0, false, umap::dyntest::kChi2_3_99, 2, 3);
    EXPECT_TRUE(t2.latched);
    EXPECT_TRUE(!t2.trig_init_ok);
    EXPECT_TRUE(t2.trig_v == passV(1));
}

TEST(CoarseConfirm, OutOfRangeParamsAreClamped) {
    ObstacleTracker a, b;
    // m > n is clamped to m = n; m, n < 1 to 1
    EXPECT_EQ(run(a, "1011", 9, 2), 3);    // 2 of 2: needs two consecutive passes (indices 2, 3)
    EXPECT_EQ(run(b, "0101", 0, 0), 1);    // 1 of 1
    ObstacleTracker c;
    EXPECT_EQ(run(c, "0110", 9, 2), 2);
}

// ---- v1 fusion (dyntest/fuse_v1): applyReading(..., v1_ok) ----
namespace {
// Feeds readings pattern[i] ('1' pass / '0' fail) with the v1 status v1pat[i] ('1' / '0') of the same index; returns the latch index, -1 if none.
int runFused(ObstacleTracker& tr, const std::string& pat, const std::string& v1pat, int m, int n, bool fuse) {
    int at = -1;
    for (size_t i = 0; i < pat.size(); ++i) {
        const bool v1 = v1pat[i] == '1';
        const auto o = lt::applyReading(tr, pat[i] == '1' ? passV(static_cast<int>(i)) : failV(static_cast<int>(i)), diagS(), 100.0 + i, true,
                                        umap::dyntest::kChi2_3_99, m, n, !fuse || v1);
        if (o.newly_latched) {
            EXPECT_EQ(at, -1);
            at = static_cast<int>(i);
        }
    }
    return at;
}
}  // namespace

TEST(CoarseFuseV1, OffEqualsOldBehaviourWhateverV1Says) {
    std::srand(777);
    for (int trial = 0; trial < 200; ++trial) {
        const int n = 1 + std::rand() % 5, m = 1 + std::rand() % n;
        ObstacleTracker ref, fused_off;
        for (int i = 0; i < 30; ++i) {
            const bool pass = std::rand() % 2 == 0, v1 = std::rand() % 2 == 0;
            const double st = 10.0 + i;
            const auto a = lt::applyReading(ref, pass ? passV(i) : failV(i), diagS(), st, true, umap::dyntest::kChi2_3_99, m, n);
            // fuse_v1 off: the call site passes v1_ok = !fuse_v1 || v1 = true, so the status never reaches the latch
            const bool fuse_v1 = false;
            const auto b = lt::applyReading(fused_off, pass ? passV(i) : failV(i), diagS(), st, true, umap::dyntest::kChi2_3_99, m, n, !fuse_v1 || v1);
            EXPECT_EQ(a.newly_latched, b.newly_latched);
            EXPECT_EQ(a.pass_count, b.pass_count);
            EXPECT_TRUE(!b.v1_blocked);
            expectSameTracker(ref, fused_off);
        }
    }
    // and 1 of 1 with the default argument equals the verbatim old function
    ObstacleTracker r, d;
    const auto o1 = applyReadingOld(r, passV(0), diagS(), 5.0);
    const auto o2 = lt::applyReading(d, passV(0), diagS(), 5.0);
    EXPECT_EQ(o1.newly_latched, o2.newly_latched);
    expectSameTracker(r, d);
}

TEST(CoarseFuseV1, V1FalseBlocksLatchEvenOnPass) {
    ObstacleTracker tr;
    EXPECT_EQ(runFused(tr, "111111", "000000", 1, 1, true), -1);
    EXPECT_TRUE(!tr.latched);
    // the blocked outcome is reported
    ObstacleTracker t2;
    const auto o = lt::applyReading(t2, passV(0), diagS(), 1.0, true, umap::dyntest::kChi2_3_99, 1, 1, false);
    EXPECT_TRUE(o.pass);
    EXPECT_TRUE(!o.newly_latched);
    EXPECT_TRUE(o.v1_blocked);
    EXPECT_TRUE(!t2.latched);
    // a failing reading is not "blocked by v1": v1 is irrelevant when stage 1 fails
    ObstacleTracker t3;
    EXPECT_TRUE(!lt::applyReading(t3, failV(0), diagS(), 1.0, true, umap::dyntest::kChi2_3_99, 1, 1, false).v1_blocked);
}

TEST(CoarseFuseV1, V1TrueAndPassLatches) {
    ObstacleTracker tr;
    EXPECT_EQ(runFused(tr, "0010", "1111", 1, 1, true), 2);   // v1 agrees throughout: latches at the first pass, as without fusion
    EXPECT_TRUE(tr.latched);
    EXPECT_TRUE(tr.trig_v == passV(2));
    // v1 true but the reading fails: no latch
    ObstacleTracker t2;
    EXPECT_EQ(runFused(t2, "000", "111", 1, 1, true), -1);
    // v1 turns true only later: the first passing reading with v1 true latches (stored reading = that one)
    ObstacleTracker t3;
    EXPECT_EQ(runFused(t3, "1111", "0011", 1, 1, true), 2);
    EXPECT_TRUE(t3.trig_v == passV(2));
    EXPECT_TRUE(t3.latch_stamp == 102.0);
}

TEST(CoarseFuseV1, CombinedWithThreeOfFive) {
    // 3 passes in the window at index 3 ("1011"); v1 true at the completing reading -> latch there
    { ObstacleTracker tr; EXPECT_EQ(runFused(tr, "1011", "0001", 3, 5, true), 3); }
    // v1 false at the completing reading (index 3), true at the next passing one -> latch at index 4 (window 0,1,1,1 holds 3 passes)
    { ObstacleTracker tr; EXPECT_EQ(runFused(tr, "10111", "00001", 3, 5, true), 4); }
    // v1 true all along but only 2 passes in the window: v1 cannot create a latch
    { ObstacleTracker tr; EXPECT_EQ(runFused(tr, "10001", "11111", 3, 5, true), -1); }
    // M-of-N complete, v1 never true: no latch
    { ObstacleTracker tr; EXPECT_EQ(runFused(tr, "1111111", "0000000", 3, 5, true), -1); }
    // a failing reading with v1 true after a v1-blocked completion does not latch (the latch needs a passing reading)
    { ObstacleTracker tr; EXPECT_EQ(runFused(tr, "1110", "0001", 3, 5, true), -1); }
    // the same readings without fusion latch at index 2
    { ObstacleTracker tr; EXPECT_EQ(runFused(tr, "1110", "0001", 3, 5, false), 2); }
    // the window records stage-1 outcomes only: pass_count is unaffected by v1
    ObstacleTracker t;
    const std::string pat = "1101001";
    const int expect[] = {1, 2, 2, 3, 3, 2, 2};
    for (size_t i = 0; i < pat.size(); ++i)
        EXPECT_EQ(lt::applyReading(t, pat[i] == '1' ? passV(static_cast<int>(i)) : failV(static_cast<int>(i)), diagS(), 1.0 * i, true, umap::dyntest::kChi2_3_99, 5, 5,
                                   false).pass_count, expect[i]);
}

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
