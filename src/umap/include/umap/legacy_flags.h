/// @file legacy_flags.h
/// @brief Switches that restore exact v1 (archive 2774b7f) behaviour, one per v1.1 change (work package V,
///        controlled KF iteration). Read from the global ROS namespace `legacy/` by every node; all false = v1.1.
///
///   legacy/dt          v1 time step: dt = t - lastUpdateTime (clamps 0<dt<1 -> dt, dt<=0 -> 0.033, dt>=1 -> dt),
///                      predictOnlyWithDimensionExpansion reuses the stale member dt, predictOnly recomputes it,
///                      velocity warm-start from history_pos.back()
///   legacy/Q           Q = 0.01 I(6), independent of dt, no gravity rotation
///   legacy/R           R = 0.1 I(3) (unrotated) in both stages; P0 = 1.0 I(6)
///   legacy/update      covariance update P = (I - KH) P instead of Joseph form
///   legacy/dataflow    fine stage uses the coarse posterior position (centroid_*) of every Obstacles entry
///                      and ignores `observed` (coarse predictions are treated as detections)
///   legacy/cost        v1 fine-stage cost (w_a(1-cos)+w_o(1-IoU)+w_r*dist on the tracker posterior, no predict),
///                      v1 gates and v1 Munkres post-processing; the LLR cost is not used
///   legacy/placeholder v1 early return in updateWithFeature when the feature is shorter than the stored one
///   legacy/nanbox      disable the NaN-box filter (umap_bbox_extraction.cpp)
///
/// Exception to the "true = v1" convention: legacy/velmeas is a new switch (v1.1 switch 1, tracked-point velocity
/// measurement), false = base (off), true = on. Default false.
///   legacy/velmeas     the fine stage fuses the velocity measurement meas_vel* of a matched detection (H_v = [0 I]),
///                      applied after the position update
/// Same convention for legacy/instsel (v1.1 switch 2, track-guided instance selection): false = off (default), true = on. The fine
/// stage publishes /rematch/track_feedback (TrackFeedbackArray) after each fine update; masktrack_node picks the FastSAM instance by
/// kinematic gate + appearance gallery instead of box max-IoU. Nothing is published and nothing changes when false.
///   legacy/instsel     publish /rematch/track_feedback (needs legacy/velmeas for the consumer, masktrack_node)
/// Same convention for legacy/dyntest (v1.1 switch B, velocity significance test for the dynamic decision): false = today's rule (the coarse
/// stage calls a track dynamic when its KF speed exceeds tau_v, every published row counts as dynamic), true = ON. With the flag on, the coarse
/// stage publishes every coarse track (isDynamic is still computed and logged); each fine track carries dyn_state (undecided / dynamic), set by
/// the "most recent test" rule on the switch-1 velocity measurement (T = v' Sigma^-1 v > chi2_3(0.99) -> dynamic, else undecided, no measurement
/// -> state kept), and /rematch/tracker_details carries only dynamic tracks. Needs legacy/velmeas (the test uses meas_vel*). See dyntest.h.
///   legacy/dyntest     decide "dynamic" by the significance test on the switch-1 velocity measurement (fine stage)
/// Persistence rule of the dynamic state under legacy/dyntest: param dyntest/rule = "recent" (default, the rule above) or "latch" (a track becomes
/// dynamic at its first test with T above the threshold and stays dynamic). Any other value is an error (the node throws at start-up).
/// SWITCH B v2 (2026-11-24, supersedes the fine-stage design above): param dyntest/stage = "coarse" (default) or "fine". With legacy/dyntest on and stage
/// "coarse" the significance test replaces v1's centroid-speed isDynamic at the COARSE stage, with latch L1 (never reverts): the coarse node publishes
/// tracker/observed_obstacles (every observed track) and tracker/dynamic_obstacles (latched tracks only, with the triggering velocity as init_vel), and
/// latches a track when /model_output/velmeas_all carries a reading with T > chi2_3(0.99) for it. The fine stage then receives only dynamic objects and
/// its dyn_state / export filter is inactive. stage "fine" reproduces the superseded fine-stage build (dyntest/rule recent|latch) for old runs.
/// legacy/merge (U-depth extractor, 2026-11-24 experiment) follows the "true = v1.1 as shipped" convention and DEFAULTS TO TRUE: true = the horizontal
/// box merge of umap_extract (mergeNearbyUVBoxes, merge_horizontal_gap / adaptive gap, still gated by the yaml enable_horizontal_merge) runs exactly as
/// before; false = no horizontal merge (as the v2 extractor), nothing else changes.
///   legacy/merge       horizontal merge of nearby U-map boxes in umap_extract (umap_bbox_extraction.cpp, mergeNearbyUVBoxes)
/// legacy/udepth_thresh (U-depth extractor, item C 2026-11-25) follows the same "true = v1.1 as shipped" convention and DEFAULTS TO TRUE: true = histogram cell
/// = pixel count / valid pixels of the column (floor included), point of interest = threshold_point (0.03); false = the v2 far-range scheme: ground pixels removed
/// (camera -> ground TF), cell = pixel count of the non-ground pixels (smoothed x 9 = 9-bin slab count), point of interest = slab count >= fy * min_height_m / z_bin.
/// Everything else of the extractor (min run length, line-sum test, merge, 3D box extent) is unchanged. See udepth_thresh.h.
///   legacy/udepth_thresh  U-depth histogram normalisation + point-of-interest threshold + ground removal (umap_bbox_extraction.cpp, umapProcess.cpp)
#pragma once

#include <ros/ros.h>
#include <stdexcept>
#include <string>

namespace umap {
namespace legacy {

struct Flags {
    bool dt = false;
    bool Q = false;
    bool R = false;
    bool update = false;
    bool dataflow = false;
    bool cost = false;
    bool placeholder = false;
    bool nanbox = false;
    bool velmeas = false;   // ON = true (see above)
    bool instsel = false;   // ON = true (see above)
    bool dyntest = false;   // ON = true (see above)
    bool merge = true;      // horizontal U-box merge; DEFAULT TRUE (see above)
    bool udepth_thresh = true;    // v1.1 column-normalised fraction threshold; DEFAULT TRUE, false = v2 metric count threshold + ground removal (see above)
    bool dyntest_latch = false;   // dyntest/rule == "latch" (false = "recent", default); fine-stage build only
    bool dyntest_fine = false;    // dyntest/stage == "fine": the superseded fine-stage build (default false = coarse-stage latch)

    /// v2: significance test and latch at the coarse stage (dyntest on, stage coarse)
    bool dyntestCoarse() const { return dyntest && !dyntest_fine; }
    /// superseded build: test and export filter in the fine stage (dyntest on, stage fine)
    bool dyntestFine() const { return dyntest && dyntest_fine; }

    std::string str() const {
        char b[256];
        snprintf(b, sizeof(b), "dt=%d Q=%d R=%d update=%d dataflow=%d cost=%d placeholder=%d nanbox=%d velmeas=%d instsel=%d dyntest=%d merge=%d udepth_thresh=%d", dt, Q, R, update,
                 dataflow, cost, placeholder, nanbox, velmeas, instsel, dyntest, merge, udepth_thresh);
        return b;
    }
};

/// Process-wide flag set (each node is its own process). Tests may modify it and restore it.
inline Flags& flags() {
    static Flags f;
    return f;
}

/// Read legacy/* from the parameter server (global namespace) into flags().
inline void readFlags(ros::NodeHandle& nh) {
    Flags& f = flags();
    nh.param("legacy/dt", f.dt, false);
    nh.param("legacy/Q", f.Q, false);
    nh.param("legacy/R", f.R, false);
    nh.param("legacy/update", f.update, false);
    nh.param("legacy/dataflow", f.dataflow, false);
    nh.param("legacy/cost", f.cost, false);
    nh.param("legacy/placeholder", f.placeholder, false);
    nh.param("legacy/nanbox", f.nanbox, false);
    nh.param("legacy/velmeas", f.velmeas, false);
    nh.param("legacy/instsel", f.instsel, false);
    nh.param("legacy/dyntest", f.dyntest, false);
    nh.param("legacy/merge", f.merge, true);
    nh.param("legacy/udepth_thresh", f.udepth_thresh, true);
    std::string rule = "recent";
    nh.param<std::string>("dyntest/rule", rule, "recent");
    if (rule == "recent") f.dyntest_latch = false;
    else if (rule == "latch") f.dyntest_latch = true;
    else throw std::runtime_error("[legacy] dyntest/rule must be 'recent' or 'latch', got '" + rule + "'");
    std::string stage = "coarse";
    nh.param<std::string>("dyntest/stage", stage, "coarse");
    if (stage == "coarse") f.dyntest_fine = false;
    else if (stage == "fine") f.dyntest_fine = true;
    else throw std::runtime_error("[legacy] dyntest/stage must be 'coarse' or 'fine', got '" + stage + "'");
    if (f.dyntest) ROS_INFO("[legacy] dyntest/stage=%s dyntest/rule=%s (rule applies to the fine stage only)", stage.c_str(), rule.c_str());
    if (f.dyntest && !f.velmeas)
        ROS_WARN("[legacy] dyntest is on but velmeas is off: no track ever gets a velocity test, so none will be dynamic");
    ROS_INFO("[legacy] %s", f.str().c_str());
}

}  // namespace legacy
}  // namespace umap
