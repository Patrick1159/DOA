/// @file dyntest.h
/// @brief Switch B (legacy/dyntest): velocity significance test for the dynamic decision of a fine track.
///
/// The test runs on the switch-1 velocity measurement of a matched detection (tracked-point velocity v with its covariance Sigma, same frame):
///   T = v' Sigma^-1 v,  dynamic iff T > chi2_3(0.99) = 11.3449.
/// "Most recent test" persistence: a track starts undecided; a measurement with T above the threshold makes it dynamic, a measurement with T at or
/// below the threshold makes it undecided again; a detection without a velocity measurement (or with a covariance that is not positive definite)
/// keeps the previous state. There are no further thresholds. Only dynamic tracks are exported (publishedByDyntest).
/// Persistence rule (param dyntest/rule, default "recent"): "recent" is the rule just described; "latch" makes a track dynamic at its first test with
/// T above the threshold and never lets it revert (undecided before, a failing test leaves the state unchanged). Same test, same threshold.
#pragma once

#include <umap/ObstacleTracker.h>
#include <Eigen/Dense>
#include <cmath>
#include <limits>

namespace umap {
namespace dyntest {

/// chi-square quantile, 3 degrees of freedom, probability 0.99.
constexpr double kChi2_3_99 = 11.344866730144373;

enum State { Undecided = 0, Dynamic = 1 };

/// Persistence rule of the dynamic state (param dyntest/rule).
enum Rule { Recent = 0, Latch = 1 };

/// T = v' Sigma^-1 v by Cholesky. Returns false (T untouched) if Sigma is not symmetric positive definite or v is not finite.
inline bool significance(const Eigen::Vector3d& v, const Eigen::Matrix3d& Sigma, double& T) {
    if (!v.allFinite() || !Sigma.allFinite()) return false;
    Eigen::LLT<Eigen::Matrix3d> llt(0.5 * (Sigma + Sigma.transpose()));
    if (llt.info() != Eigen::Success) return false;
    const Eigen::Vector3d y = llt.matrixL().solve(v);   // v' Sigma^-1 v = |L^-1 v|^2
    T = y.squaredNorm();
    return std::isfinite(T);
}

/// Outcome of one call of applyTest.
struct Outcome {
    bool tested = false;   // a test was made (measurement present and valid)
    double T = std::numeric_limits<double>::quiet_NaN();
    int before = Undecided;
    int after = Undecided;
};

/// State machine of one track. has_meas = the matched detection carries a switch-1 velocity (vel_n > 0). Updates tr.dyn_state and, when a test
/// was made, tr.dyn_T_last.
inline Outcome applyTest(onboardDetector::ObstacleTracker& tr, bool has_meas, const Eigen::Vector3d& v, const Eigen::Matrix3d& Sigma,
                         double threshold = kChi2_3_99, Rule rule = Recent) {
    Outcome o;
    o.before = tr.dyn_state;
    o.after = tr.dyn_state;
    double T = 0.0;
    if (has_meas && significance(v, Sigma, T)) {
        o.tested = true;
        o.T = T;
        tr.dyn_T_last = T;
        if (rule == Latch)
            tr.dyn_state = (tr.dyn_state == Dynamic || T > threshold) ? Dynamic : Undecided;
        else
            tr.dyn_state = (T > threshold) ? Dynamic : Undecided;
        o.after = tr.dyn_state;
    }
    return o;
}

/// Export rule under legacy/dyntest: only dynamic tracks leave the fine stage.
inline bool exported(const onboardDetector::ObstacleTracker& tr, bool dyntest_on) {
    return !dyntest_on || tr.dyn_state == Dynamic;
}

}  // namespace dyntest
}  // namespace umap
