/// @file outlier_gate.h
/// @brief v1.1 round 5: outlier component of the measurement model, and M-of-N track confirmation.
///
/// Measurement model: Gaussian core + outlier component, likelihood (1-eps) N(nu; 0, S) + eps beta.
/// Node behaviour (both stages): a measurement whose squared Mahalanobis distance d2 exceeds the chi2
/// gate is an outlier; the track does NOT update on it and coasts this frame.
///
/// Track confirmation (fine stage): a new track is tentative and not published until it has M hits in
/// its first N frames (frames = fine-stage messages since birth, the birth frame is frame 1 and a hit).
/// A tentative track with fewer than M hits after N frames is deleted.
///
/// Header-only and free of ROS so the logic is unit-tested (test/outlier_test.cpp).
#pragma once

#include <umap/ObstacleTracker.h>
#include <Eigen/Dense>
#include <cmath>
#include <utility>
#include <vector>

namespace umap {
namespace outlier {

/// Innovation statistics of one associated (track, measurement) pair against the track's prediction.
struct GateStat {
    int track_idx = -1, meas_idx = -1;
    bool valid = false;      // S positive definite and d2 finite
    bool outlier = false;    // !valid or d2 > gate
    double t_since_update = 0.0;
    double d2 = 0.0, logdetS = 0.0;
    Eigen::Vector3d nu = Eigen::Vector3d::Zero();
};

/// Validation gate for associated pairs (tracker idx, measurement idx). Trackers are not modified (the state
/// is predicted to t on a copy). Returns one GateStat per pair, in the order of `pairs`.
inline std::vector<GateStat> validatePairs(const std::vector<onboardDetector::ObstacleTracker>& trackers,
                                           const std::vector<std::pair<int, int>>& pairs,
                                           const std::vector<Eigen::Vector3d>& z,
                                           const std::vector<Eigen::Matrix3d>& R, double t, double gate_chi2) {
    std::vector<GateStat> out;
    out.reserve(pairs.size());
    for (const auto& p : pairs) {
        GateStat g;
        g.track_idx = p.first;
        g.meas_idx = p.second;
        if (p.first >= 0 && p.first < static_cast<int>(trackers.size()) && p.second >= 0 &&
            p.second < static_cast<int>(z.size()) && p.second < static_cast<int>(R.size())) {
            const auto& tr = trackers[p.first];
            Eigen::Matrix3d S;
            g.t_since_update = t - tr.getLastUpdateTime();
            g.valid = tr.innovationAt(z[p.second], R[p.second], t, g.nu, S) &&
                      onboardDetector::ObstacleTracker::nis(g.nu, S, g.d2, g.logdetS) && std::isfinite(g.d2);
        }
        // gate_chi2 <= 0 disables the coarse validation gate (round-4 behaviour; method change on hold 2026-11-24).
        g.outlier = gate_chi2 > 0.0 && (!g.valid || g.d2 > gate_chi2);
        out.push_back(g);
    }
    return out;
}

// ───────────────────────────── M-of-N confirmation ─────────────────────────────

enum class ConfirmEvent { None, Confirmed, Deleted };

/// Put a freshly born track into the tentative state: frame 1 of N, one hit (the birth detection).
/// M <= 1 means confirmed at birth (no tentative phase).
inline ConfirmEvent beginConfirmation(onboardDetector::ObstacleTracker& tr, int M) {
    tr.conf_frames = 1;
    tr.conf_hits = 1;
    tr.tentative = M > 1;
    return tr.tentative ? ConfirmEvent::None : ConfirmEvent::Confirmed;
}

/// Advance one tentative track by one fine-stage message. `hit` = the track was assigned a measurement in it.
/// Confirmed when hits >= M (at once, not at frame N); deleted when frames >= N and hits < M.
inline ConfirmEvent advanceConfirmation(onboardDetector::ObstacleTracker& tr, bool hit, int M, int N) {
    if (!tr.tentative) return ConfirmEvent::None;
    tr.conf_frames += 1;
    if (hit) tr.conf_hits += 1;
    if (tr.conf_hits >= M) {
        tr.tentative = false;
        return ConfirmEvent::Confirmed;
    }
    if (tr.conf_frames >= N) return ConfirmEvent::Deleted;
    return ConfirmEvent::None;
}

/// One fine-stage message: advance every tentative track among trackers[0 .. n_old) (tracks born in this
/// message are not advanced), erase the deleted ones. hit[i] = trackers[i] was assigned a measurement.
/// on_event(track, event, frames, hits) is called for each confirmation and deletion before erasing.
/// Returns the number of deleted tracks.
template <class OnEvent>
inline int advanceTentative(std::vector<onboardDetector::ObstacleTracker>& trackers, const std::vector<bool>& hit,
                            size_t n_old, int M, int N, OnEvent&& on_event) {
    std::vector<bool> kill(trackers.size(), false);
    int n_deleted = 0;
    for (size_t i = 0; i < n_old && i < trackers.size(); ++i) {
        auto& tr = trackers[i];
        if (!tr.tentative) continue;
        const ConfirmEvent ev = advanceConfirmation(tr, i < hit.size() && hit[i], M, N);
        if (ev != ConfirmEvent::None) on_event(tr, ev, tr.conf_frames, tr.conf_hits);
        if (ev == ConfirmEvent::Deleted) { kill[i] = true; ++n_deleted; }
    }
    if (n_deleted > 0) {
        std::vector<onboardDetector::ObstacleTracker> keep;
        keep.reserve(trackers.size());
        for (size_t i = 0; i < trackers.size(); ++i)
            if (!kill[i]) keep.push_back(std::move(trackers[i]));
        trackers = std::move(keep);
    }
    return n_deleted;
}

/// Indices of the trackers the planner may see (confirmed ones).
inline std::vector<size_t> publishedIndices(const std::vector<onboardDetector::ObstacleTracker>& trackers) {
    std::vector<size_t> idx;
    for (size_t i = 0; i < trackers.size(); ++i)
        if (!trackers[i].tentative) idx.push_back(i);
    return idx;
}

}  // namespace outlier
}  // namespace umap
