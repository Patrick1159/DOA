/// @file coarse_latch.h
/// @brief Switch B v2 (legacy/dyntest, stage coarse): latch L1 of the coarse dynamic decision, and the (stamp, box id) -> coarse track map.
///
/// The decision: a coarse track is dynamic, for good, once a switch-1 reading (tracked-point velocity v, covariance Sigma) associated with it has
///   T = v' Sigma^-1 v > chi2_3(0.99) = 11.3449.
/// Readings arrive from masktrack_node on /model_output/velmeas_all after the coarse node has published the frame they belong to, so the latch takes
/// effect one coarse frame later; a passing reading that arrives later still latches (the latch is monotone). The first passing reading is stored on
/// the track (velocity, covariance, stamp, T) and carried into the fine stage as init_vel.
///
/// Mapping: the coarse node writes the coarse track id into Obstacles.box_ids, so a reading's (stamp, box id) identifies the track directly; the map
/// below records, per published coarse frame, which (box id -> track id) pairs were sent, so a reading is only applied to a track that was published
/// at that stamp (and its lateness can be told).
#pragma once

#include <umap/ObstacleTracker.h>
#include <umap/dyntest.h>
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
#include <limits>
#include <map>
#include <vector>

namespace umap {
namespace latch {

/// Per-stamp record of the (box id -> coarse track id) pairs of the last `capacity` published coarse frames.
class StampTrackMap {
public:
    explicit StampTrackMap(size_t capacity = 64) : capacity_(capacity) {}
    static int64_t key(double stamp) { return static_cast<int64_t>(std::llround(stamp * 1e6)); }   // microseconds

    void record(double stamp, const std::vector<uint32_t>& box_ids, const std::vector<int>& track_ids) {
        auto& m = frames_[key(stamp)];
        m.clear();
        for (size_t i = 0; i < box_ids.size() && i < track_ids.size(); ++i) m[box_ids[i]] = track_ids[i];
        while (frames_.size() > capacity_) frames_.erase(frames_.begin());
        latest_ = std::max(latest_, key(stamp));
    }
    /// Track id of box `box_id` published at `stamp`; -1 if that stamp is not (or no longer) held or the box was not published then.
    int lookup(double stamp, uint32_t box_id) const {
        auto f = frames_.find(key(stamp));
        if (f == frames_.end()) return -1;
        auto b = f->second.find(box_id);
        return b == f->second.end() ? -1 : b->second;
    }
    bool hasStamp(double stamp) const { return frames_.count(key(stamp)) > 0; }
    /// True if a coarse frame newer than `stamp` has been recorded: a reading for `stamp` arriving now can only act from a later frame than t+1.
    bool isLate(double stamp) const { return latest_ > key(stamp); }
    size_t size() const { return frames_.size(); }

private:
    size_t capacity_;
    std::map<int64_t, std::map<uint32_t, int>> frames_;
    int64_t latest_ = INT64_MIN;
};

struct Outcome {
    bool tested = false;         // a valid reading (finite v, positive definite Sigma)
    double T = std::numeric_limits<double>::quiet_NaN();
    bool pass = false;           // T > threshold
    bool newly_latched = false;  // this reading switched the track from undecided to latched
    int pass_count = 0;          // passes among the last N valid readings of the track, this reading included (M-of-N confirmation; 0 if not tested)
    bool v1_blocked = false;     // the reading passed stage 1 and completed the M-of-N window, but the v1 fusion (v1_ok = false) withheld the latch
};

/// One reading applied to a coarse track. Stage 1 is the test itself (pass = T > threshold). Stage 2 (M-of-N confirmation, Blackman & Popoli 1999 track
/// confirmation): the pass / fail outcomes of the track's last `confirm_n` valid readings are kept in tr.conf_hist, and the track latches (tr.latched,
/// stores the reading) on the reading that brings the number of passes in that window to at least `confirm_m`; that reading is by construction the
/// M-th pass of the window, a passing one, and is the one stored as trig_v / trig_cov / T_trigger (init_vel semantics unchanged). A latched track
/// never reverts and its stored reading is never overwritten. An invalid reading is not a test and is not stored. With confirm_m = confirm_n = 1 this
/// is the single-reading latch L1: the first passing reading latches. `init_ok` = the reading is expressed in the frame the fine stage uses (it may
/// then be sent as init_vel). confirm_m / confirm_n are clamped to 1 <= m <= n.
/// v1 fusion (dyntest/fuse_v1): `v1_ok` is the track's v1 motion-cue status (ObstacleTracker::isDynamic, computed by isDynamicTracker at the last coarse frame,
/// i.e. before this reading is applied). The latch needs it in addition to the pass and the M-of-N condition: AND semantics. The conf_hist window still
/// records the stage-1 outcome only, so a track whose window is complete latches on the first later passing reading at which v1_ok is true. The default
/// v1_ok = true leaves every result unchanged.
inline Outcome applyReading(onboardDetector::ObstacleTracker& tr, const Eigen::Vector3d& v, const Eigen::Matrix3d& Sigma, double stamp, bool init_ok = true,
                            double threshold = dyntest::kChi2_3_99, int confirm_m = 1, int confirm_n = 1, bool v1_ok = true) {
    Outcome o;
    double T = 0.0;
    if (!dyntest::significance(v, Sigma, T)) return o;
    o.tested = true;
    o.T = T;
    o.pass = T > threshold;
    const size_t n = static_cast<size_t>(std::max(1, confirm_n));
    const int m = std::min(std::max(1, confirm_m), static_cast<int>(n));
    tr.conf_hist.push_back(o.pass ? 1 : 0);
    while (tr.conf_hist.size() > n) tr.conf_hist.pop_front();
    o.pass_count = static_cast<int>(std::count(tr.conf_hist.begin(), tr.conf_hist.end(), static_cast<char>(1)));
    if (o.pass && !tr.latched && o.pass_count >= m && !v1_ok) o.v1_blocked = true;
    if (o.pass && !tr.latched && o.pass_count >= m && v1_ok) {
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

}  // namespace latch
}  // namespace umap
