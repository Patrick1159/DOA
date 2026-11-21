// track_store.h -- ROS-free multi-target track store for the SCOT v2 tracker (D1 + D2).
//
// Per sensor frame, process(stamp, detections, fov, pd_fn) does:
//   1. reject non-finite detections (they never reach the KF),
//   2. predictTo(stamp) on every track and every branch copy (the ONLY place time advances);
//      existence is predicted with the survival probability p_survive^dt (IPDA Markov step),
//   3. per (track | branch copy): visibility-aware P_D, chi^2 gate, NLL-ratio cost
//      c = -(log N + log P_D - log lambda_fa [+ appearance LLR]), miss cost -log(1 - P_D P_G),
//   4. gating groups (connected components; the members of one open episode are always one group),
//      Murty K-best per group,
//        * no episode and a_C = 1 - w_best <= beta*eps  -> commit the best hypothesis (level 0),
//        * a_C > beta*eps -> open / extend an AMBIGUITY EPISODE: up to K_max branches, each with its
//          own KF copies and assignment log; every frame each branch is expanded with its own top-k,
//          children get logw = parent + hypothesis log-likelihood, the best K_max are kept
//          (weights < eps_w dropped, dropped mass recorded); close -> commit the top branch,
//   5. KF updates, IPDA existence update, deletion (deferred for episode members), births,
//   6. mover test = GLRT on the raw detections of the top branch (glrt.h),
//   7. status, low-pass size / height / z, appearance requests, delayed appearance evidence.
//
// IPDA existence update (hard-assignment form of Musicki, Evans, Stankovic, "Integrated
// Probabilistic Data Association", IEEE TAC 39(6), 1994, with one candidate measurement;
// equivalently the Bernoulli-filter update): for a track with prior existence r (after the
// survival step), P_D and the chosen detection with Lambda = P_D * N(z; Hx, S) / lambda_fa:
//     r_hit  = r (1 - P_D + Lambda) / (1 - r P_D + r Lambda)
//     r_miss = r (1 - P_D)          / (1 - r P_D)
// (derivation: the detection is target-generated (r P_D N), or clutter while the target was missed
// (r (1-P_D) lambda) or clutter without a target ((1-r) lambda); existence = first two / all three).
// 1 - r_hit = (1 - r) / (1 - r P_D + r Lambda), so r stays < 1 for r < 1; the survival step keeps
// the prior below 1 in floating point, hence no cap is needed.
//
// Header-only; depends on Eigen, the STL and the umap/scot headers.
#pragma once

#include <umap/scot/appearance.h>
#include <umap/scot/cv_filter.h>
#include <umap/scot/dodt_vote.h>
#include <umap/scot/freespace.h>
#include <umap/scot/glrt.h>
#include <umap/scot/kbest_assignment.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <deque>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace scot {

/// All tunables of the store. Units in comments; defaults documented in config/scot_tracker.yaml.
struct TrackStoreParams {
  // --- motion model ---
  double sigma_a = 1.0;         ///< [m/s^2/sqrt(Hz)] process noise of the KF (shared with adapter)
  double sigma_v0 = 1.0;        ///< [m/s] velocity prior std of a new track
  // --- association ---
  double p_d = 0.9;             ///< detection probability inside the FOV when no pd_fn is given
  double p_d_floor = 0.01;      ///< P_D used in the hit cost / hit update even where P_D = 0 (model error)
  double lambda_fa = 0.01;      ///< [1/m^2] clutter / new-target density per frame
  double gate_gamma = 11.83;    ///< chi^2_2 0.997 gate on the squared Mahalanobis distance
  int k_best = 4;               ///< hypotheses per cluster outside episodes (Murty)
  // --- existence (IPDA) ---
  double p_survive = 0.98;      ///< [1/s] survival probability per second (prediction step, all tracks)
  double r_birth = 0.3;         ///< existence of a new (tentative) track
  double birth_suppress_gamma = 18.4;  ///< no birth if the detection is inside this chi^2 gate of an
                                       ///< unmatched confirmed track (chi^2_2 0.9999; 0 disables)
  double r_confirm = 0.8;       ///< confirmation needs r >= r_confirm ...
  int min_hits = 3;             ///< ... and this many associated detections
  double r_min = 0.05;          ///< delete when r < r_min
  double sigma_pos_max = 3.0;   ///< [m] delete when the larger position std exceeds this
  // --- mover test (GLRT on raw detections) ---
  double t_glrt = 1.5;          ///< [s] window of raw detections
  int glrt_min_samples = 3;     ///< samples needed in the window
  double glrt_min_span = 0.5;   ///< [s] time span the window samples must cover
  double motion_chi2 = 13.82;   ///< chi^2_2 0.999 threshold on T = chi2_static - chi2_cv (spec: 9.21, see yaml)
  double v_floor = 0.10;        ///< [m/s] minimum CV-fit speed for a mover
  int n_on = 3;                 ///< consecutive significant updates to switch the mover flag on ...
  double t_on = 0.3;            ///< [s] ... and the run of significant updates must last this long
  int n_off = 10;               ///< consecutive non-significant updates to switch it off
  // --- attributes ---
  double size_alpha = 0.2;      ///< EMA weight of a new size / z / height sample
  double radius_min = 0.20;     ///< [m]
  double radius_max = 0.80;     ///< [m]
  // --- ambiguity episodes ---
  double risk_epsilon = 0.05;   ///< eps, shared with the adapter
  double beta = 0.5;            ///< share of eps reserved for association errors; trigger = beta*eps
  int K_max = 4;                ///< branches per episode
  double eps_w = 1e-3;          ///< branches below this normalised weight are dropped
  int n_sep = 15;               ///< frames without shared gated detections between members -> close (0 = never)
  double t_episode_max = 5.0;   ///< [s] episode duration limit -> close
  std::string episode_log_path; ///< CSV of branches per frame (empty = off)
  // --- appearance ---
  AppearanceParams app;         ///< gallery EMA and LLR model
  double t_app_refresh = 0.5;   ///< [s] refresh crop request period of confirmed tracks
  int app_max_per_frame = 6;    ///< crop requests per frame
  double app_depth_margin = 0.3;///< [m] added around the detection depth for the crop mask
  double app_horizon = 1.0;     ///< [s] per-frame assignment records / embeddings are kept this long
  double margin_hold = 1.0;     ///< [s] appearance_margin is published this long after it was computed
  // --- mover test selection (default: GLRT, unchanged) ---
  int mover_test = 0;           ///< 0 glrt (GLRT + hysteresis above), 1 dodt_vote (DODT point-level voting, dodt_vote.h; GLRT and its hysteresis unused)
  DodtVoteParams dv;            ///< parameters of mover_test = dodt_vote
  /// V5 (free-space follow-up, brief_v5v6.md): mover flag of a track that has no associated detection in the current frame.
  /// 0 keep (default, today): the flag of the last associated frame is published while the track coasts.
  /// 1 drop: the track is published with mover = false while it coasts (Track::mover_out). The decision itself (Track::mover,
  ///   GLRT hysteresis counters / DODT history) is untouched and is re-made on the next associated frame.
  int coast_mover = 0;
  // --- free-space evidence (freespace.h; see .planning/2026-11-21-freespace-evidence/plan.md) ---
  int fs_mode = 0;              ///< 0 off (today's code path), 1 shadow (compute + log, decide with T), 2 on (decide with T')
  double fs_eps = 0.05;         ///< [-] probability that a frame's free-space label is wrong; L = ln((1-eps)/eps)
  double fs_voxel = 0.20;       ///< [m] footprint quantisation (= freespace voxel)
  double fs_fp_k = 2.4477;      ///< [-] sqrt(chi^2_2 0.95): footprint uncertainty radius factor
  double fs_grid_xy = 24.0;     ///< [m] side of the freespace grid (footprint eviction distance)
};

/// One detection, already in the odom frame.
struct Detection {
  int id = -1;                                       ///< detection id, unique within the stamp
  Eigen::Vector2d z = Eigen::Vector2d::Zero();       ///< [m] odom x, y
  Eigen::Matrix2d R = Eigen::Matrix2d::Identity();   ///< [m^2] from measurementCovariance
  double width = 0.0;                                ///< [m]
  double height = 0.0;                               ///< [m] vertical extent
  double thickness = 0.0;                            ///< [m] depth extent
  double z_height = 0.0;                             ///< [m] centroid height in odom
  double depth = std::numeric_limits<double>::quiet_NaN();  ///< [m] camera-frame depth (appearance mask)
  bool has_box = false;                              ///< 2D image box available
  int box_x = 0, box_y = 0, box_w = 0, box_h = 0;    ///< [px]
  /// The 2D box touches the left / right image border (set by the caller). R already carries the
  /// inflated lateral variance (measurementCovariance); the detection is used for the position
  /// update but left out of the mover test, and its width only counts as a lower bound.
  bool truncated_lr = false;
  bool truncated_tb = false;                         ///< top / bottom border: reported only
  /// The far extent reaches the detector's depth cutoff (range-edge censoring, set by the caller; off by
  /// default). Handled like truncated_lr on the depth axis: R carries the inflated depth variance, the
  /// sample is left out of the mover test, and the detection's thickness only counts as a lower bound.
  bool truncated_range = false;
  /// V6 (umap_continuation_censor): the U-map surface continues past the left or right edge of the detection's U-map box
  /// (umap_core.h uvBoxContinuation), i.e. the box edge is a segmentation border, not an end of the object. Same case as
  /// truncated_lr: R carries the inflated lateral variance (set by the caller), the sample is left out of the mover test
  /// (censored()), and the width only counts as a lower bound.
  bool truncated_um = false;
  /// Frame carries no mover evidence: cut by the image border, the depth cutoff or the U-map continuation.
  bool censored() const { return truncated_lr || truncated_um || truncated_range; }
  FsDetEvidence fs;                                  ///< free-space evidence (valid = false: none)
  /// Member points of the detection in odom (mover_test = dodt_vote only; the node fills them from the depth image,
  /// dodt_vote.h dodtBoxPoints). Empty: the detection cannot vote.
  std::vector<Eigen::Vector3d> pts;
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
};

/// The part of a track that differs between association hypotheses (copied per branch).
struct TrackCore {
  CVState kf;               ///< exported state, sigma_a
  double r = 0.0;           ///< Bernoulli existence probability
  int hits = 0;
  int consecutive_misses = 0;
  bool updated = false;     ///< associated with a detection in the latest frame
  double last_update = 0.0; ///< [s] sensor time of the last associated detection
  int last_det_id = -1;
  History hist;             ///< raw detections of the last t_glrt seconds (GLRT input)
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
};

/// One exported Gaussian mode of a track.
struct TrackMode {
  double weight = 1.0;
  CVState kf;
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
};

/// True if position p [m, odom] is inside the camera FOV (horizontal half-angle, range limits).
using FovPredicate = std::function<bool(const Eigen::Vector2d&)>;

struct Track : public TrackCore {
  enum Status { TENTATIVE = 0, CONFIRMED = 1, COASTING = 2 };  // same values as ScotTrack.msg
  int id = -1;
  bool confirmed = false;
  Status status = TENTATIVE;
  double dt_frame = 0.0;    ///< [s] time advanced by the latest predictTo
  // mover test
  bool mover = false;       ///< decision of the latest associated frame (GLRT hysteresis state / DODT dynamic)
  bool mover_out = false;   ///< published flag = mover, except coast_mover = drop and the track has no detection this frame (syncOutputs)
  int on_count = 0, off_count = 0;
  double on_since = 0.0;    ///< [s] start of the current run of significant updates
  double motion_m = 0.0;    ///< last GLRT statistic T
  // free-space evidence bookkeeping (plan section 3.2); Track-only so episode branches do not copy it
  double t_birth = 0.0;
  std::unordered_map<int64_t, double> visited;  ///< column key -> earliest time this track could have been there
  // debug fields of the latest mover test (exported by the node)
  int fs_label_last = -1, fs_n_vox = 0, fs_n_free = 0, fs_n_prior = 0, fs_n_self = 0, fs_n_unknown = 0;
  double fs_lambda = 0.0, motion_comb = 0.0, glrt_speed = 0.0;
  bool glrt_valid = false, sig_used = false, sig_alt = false, censored_last = false;
  bool um_trunc_last = false;  ///< the latest associated detection was U-map-continuation truncated (V6; debug column um_trunc)
  int glrt_n = 0;
  // DODT point-level voting (mover_test = dodt_vote): history and diagnostics of the latest associated frame
  DvHistory dv_hist;        ///< front = newest; one entry per associated frame (Track-only: episode branches do not copy it)
  DvResult dv;              ///< latest evaluation
  // low-pass attributes
  double width = 0.0, height = 0.0, thickness = 0.0, z = 0.0;
  bool has_box = false;
  int box_x = 0, box_y = 0, box_w = 0, box_h = 0;
  // ambiguity signals of the latest frame
  int episode_id = -1;      ///< open episode this track belongs to (-1 = none)
  double ambiguity_mass = 0.0;
  int n_candidates = 0;
  std::vector<TrackMode, Eigen::aligned_allocator<TrackMode> > modes;  ///< 1 mode, or 1 per branch
  // appearance
  Eigen::VectorXf gallery;  ///< EMA of L2-normalised embeddings (empty until the first valid one)
  double last_app_request = -1e18;
  double appearance_margin = std::numeric_limits<double>::quiet_NaN();
  double appearance_margin_t = -1e18;

  double radius(const TrackStoreParams& p) const {
    const double r0 = 0.5 * std::max(width, thickness);
    return std::min(std::max(r0, p.radius_min), p.radius_max);
  }
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
};

/// Predicted detection probability of a track at a predicted position (e.g. from the depth image).
/// Called after the FOV predicate said "inside"; outside the FOV P_D is 0 without calling it.
using PdFunction = std::function<double(const Track&, const Eigen::Vector2d&)>;

struct FrameStats {
  bool accepted = false;     ///< false if the frame was ignored (NaN or out-of-order stamp)
  int n_dets_in = 0;
  int n_rejected = 0;        ///< non-finite / non-physical detections
  int n_clusters = 0;        ///< groups with at least one gated detection
  int n_ambiguous = 0;       ///< of those, groups with ambiguity_mass > 0.05
  int n_births = 0;
  int n_deleted = 0;
  int n_episodes_opened = 0;
  int n_episodes_closed = 0;
  int n_episodes_merged = 0;  ///< episodes merged into another this frame (counted in closed as well)
  int n_episodes_open = 0;   ///< open after this frame
  int n_branches = 0;        ///< branches over all open episodes after this frame
  int n_requests = 0;        ///< appearance queries produced
};

/// Assignment of one member to a detection in one frame (detection id, -1 = missed).
struct LogEntry {
  double t = 0.0;
  int track_id = -1;
  int det_id = -1;
};

/// Per-track gate result for one state: costs per valid detection, miss cost, P_D.
struct GateRow {
  std::vector<double> cost;  ///< kForbidden outside the gate
  double miss = 0.0;
  double pd = 0.0;
  int n_cand = 0;
};

/// One joint association hypothesis of an episode: KF copies of the members + assignment log.
struct Branch {
  typedef std::vector<TrackCore, Eigen::aligned_allocator<TrackCore> > CoreVec;
  CoreVec tracks;               ///< aligned with Episode::members
  std::vector<LogEntry> log;    ///< (stamp, track id, detection id) of every frame since the episode opened
  double logw = 0.0;            ///< normalised log weight
  double w = 1.0;               ///< normalised weight
  std::vector<GateRow> rows;    ///< scratch of the current frame
  std::vector<int> last_j;      ///< scratch: detection (local index) taken by each member this frame
};

/// An open ambiguity episode: one gating group whose association is not settled.
struct Episode {
  int id = -1;
  double t_open = 0.0;
  std::vector<int> members;     ///< track ids
  std::vector<Branch> branches; ///< 1..K_max, sorted by weight (best first) after every frame
  int sep_frames = 0;
  int frames = 0;
  double dropped_mass = 0.0;    ///< total weight discarded by pruning since the episode opened
  bool dead = false;            ///< merged into another episode (cleared at the end of the frame)
  double top_w() const { return branches.empty() ? 1.0 : branches[0].w; }
};

class TrackStore {
 public:
  typedef std::vector<Track, Eigen::aligned_allocator<Track> > TrackVec;
  typedef std::vector<Detection, Eigen::aligned_allocator<Detection> > DetVec;

  explicit TrackStore(const TrackStoreParams& p = TrackStoreParams()) : p_(p) {}

  const TrackStoreParams& params() const { return p_; }
  const TrackVec& tracks() const { return tracks_; }
  const std::vector<Episode>& episodes() const { return episodes_; }
  const FrameStats& stats() const { return stats_; }
  double lastStamp() const { return last_stamp_; }
  /// Crop requests produced by the latest process() call (cleared at the start of the next).
  const std::vector<AppearanceQuery>& appearanceQueries() const { return queries_; }
  /// Results that arrived with no use (invalid crop, unknown stamp, ...), for diagnostics.
  int appearanceInvalidCount() const { return app_invalid_; }

  /// Forget all tracks and time (e.g. after a bag loop / sim reset). Keeps the episode id counter.
  void reset() {
    tracks_.clear();
    episodes_.clear();
    records_.clear();
    app_emb_.clear();
    queries_.clear();
    have_stamp_ = false;
    last_stamp_ = 0.0;
    next_id_ = 0;
    stats_ = FrameStats();
  }

  /// Camera pose of the NEXT process() call (optical frame -> odom): origin and rotation. Only read with
  /// mover_test = dodt_vote (history of camera poses for the FOV test of the point votes).
  void setCameraPose(const Eigen::Vector3d& pos, const Eigen::Matrix3d& rot) {
    cam_pos_ = pos;
    cam_rot_ = rot;
    have_cam_ = true;
  }

  /// Process one sensor frame at `stamp` [s]. `fov` may be empty (then everything is inside);
  /// `pd_fn` may be empty (then P_D = p_d inside the FOV). Returns false (state untouched) if
  /// stamp is not finite or older than the last frame.
  bool process(double stamp, const DetVec& dets, const FovPredicate& fov,
               const PdFunction& pd_fn = PdFunction()) {
    stats_ = FrameStats();
    stats_.n_dets_in = static_cast<int>(dets.size());
    if (!std::isfinite(stamp) || (have_stamp_ && stamp < last_stamp_)) return false;
    stats_.accepted = true;
    have_stamp_ = true;
    last_stamp_ = stamp;
    queries_.clear();

    Frame f;
    f.stamp = stamp;
    f.dets = &dets;
    f.fov = fov;
    f.pd_fn = pd_fn;
    f.valid.reserve(dets.size());
    for (std::size_t i = 0; i < dets.size(); ++i) {
      if (isValid(dets[i])) f.valid.push_back(static_cast<int>(i));
      else ++stats_.n_rejected;
    }
    const int m = static_cast<int>(f.valid.size());
    f.p_g = 1.0 - std::exp(-0.5 * p_.gate_gamma);  // chi^2_2 probability mass in the gate
    f.log_fa = std::log(p_.lambda_fa);
    f.emb.assign(static_cast<std::size_t>(m), static_cast<const Eigen::VectorXf*>(nullptr));
    for (int j = 0; j < m; ++j) {
      std::map<std::pair<double, int>, AppEntry>::const_iterator it = app_emb_.find(std::make_pair(stamp, f.det(j).id));
      if (it != app_emb_.end() && !it->second.consumed) f.emb[static_cast<std::size_t>(j)] = &it->second.e;
    }

    predictAll(stamp);
    const int n = static_cast<int>(tracks_.size());

    // ---- gate rows: main tracks outside episodes, and every member of every branch ----
    f.ep_of.assign(static_cast<std::size_t>(n), -1);
    for (std::size_t e = 0; e < episodes_.size(); ++e)
      for (std::size_t k = 0; k < episodes_[e].members.size(); ++k) {
        const int ti = indexOfId(episodes_[e].members[k]);
        if (ti >= 0) f.ep_of[static_cast<std::size_t>(ti)] = static_cast<int>(e);
      }
    f.main_rows.assign(static_cast<std::size_t>(n), GateRow());
    f.assign.assign(static_cast<std::size_t>(n), -2);
    f.conf.assign(static_cast<std::size_t>(n), 0);
    f.handled.assign(static_cast<std::size_t>(n), 0);
    f.det_used.assign(static_cast<std::size_t>(m), 0);
    for (int i = 0; i < n; ++i) {
      Track& t = tracks_[static_cast<std::size_t>(i)];
      t.n_candidates = 0;
      t.ambiguity_mass = 0.0;
      computeRow(f, t, t, f.main_rows[static_cast<std::size_t>(i)]);
      t.n_candidates = f.main_rows[static_cast<std::size_t>(i)].n_cand;
    }
    for (std::size_t e = 0; e < episodes_.size(); ++e) {
      Episode& E = episodes_[e];
      for (std::size_t b = 0; b < E.branches.size(); ++b) {
        Branch& br = E.branches[b];
        br.rows.assign(E.members.size(), GateRow());
        for (std::size_t k = 0; k < E.members.size(); ++k) br.rows[k].cost.assign(static_cast<std::size_t>(m), kForbidden);
        for (std::size_t k = 0; k < E.members.size(); ++k) {
          const int ti = indexOfId(E.members[k]);
          if (ti >= 0) computeRow(f, tracks_[static_cast<std::size_t>(ti)], br.tracks[k], br.rows[k]);
        }
      }
    }

    // ---- groups ----
    const std::vector<std::vector<int> > groups = buildGroups(f, n);
    for (std::size_t g = 0; g < groups.size(); ++g) processGroup(f, groups[g]);

    // ---- close episodes, commit ----
    closePass(f);

    // ---- update the tracks no episode has updated ----
    for (int i = 0; i < n; ++i) {
      Track& t = tracks_[static_cast<std::size_t>(i)];
      if (f.handled[static_cast<std::size_t>(i)]) continue;
      if (f.assign[static_cast<std::size_t>(i)] >= 0) {
        const int j = f.assign[static_cast<std::size_t>(i)];
        const double t_prev = t.last_update;
        applyHitCore(t, f, j, f.main_rows[static_cast<std::size_t>(i)].pd, &t);
        updateFootprint(t, t_prev);
        applyAttributes(t, f.det(j), false);
        updateMoverFlag(t, t.hist, stamp, &f.det(j));
      } else {
        applyMiss(t, f.main_rows[static_cast<std::size_t>(i)].pd);
      }
    }
    for (int i = 0; i < n; ++i) {
      Track& t = tracks_[static_cast<std::size_t>(i)];
      if (!t.confirmed && t.r >= p_.r_confirm && t.hits >= p_.min_hits) t.confirmed = true;
    }

    recordFrame(f);

    // ---- deletion (members of open episodes are protected until the episode closes) ----
    {
      std::set<int> open_ids;
      for (std::size_t e = 0; e < episodes_.size(); ++e)
        open_ids.insert(episodes_[e].members.begin(), episodes_[e].members.end());
      const std::size_t before = tracks_.size();
      const TrackStoreParams& pp = p_;
      tracks_.erase(std::remove_if(tracks_.begin(), tracks_.end(),
                                   [&open_ids, &pp](const Track& t) -> bool {
                                     if (open_ids.count(t.id)) return false;
                                     const double sp = std::sqrt(std::max(t.kf.P(0, 0), t.kf.P(1, 1)));
                                     return !(t.r >= pp.r_min) || !(sp <= pp.sigma_pos_max);
                                   }),
                    tracks_.end());
      stats_.n_deleted += static_cast<int>(before - tracks_.size());
    }

    // ---- births from detections unassigned in the committed / top hypothesis ----
    for (int j = 0; j < m; ++j) {
      if (f.det_used[static_cast<std::size_t>(j)]) continue;
      const Detection& d = f.det(j);
      if (insideBirthExclusion(d)) continue;
      Track t;
      t.id = next_id_++;
      t.kf = initState(d.z, d.R, stamp, p_.sigma_v0);
      t.r = p_.r_birth;
      t.hits = 1;
      t.updated = true;
      t.last_update = stamp;
      t.last_det_id = d.id;
      HistSample hs;
      hs.t = stamp;
      hs.z = d.z;
      hs.R = d.R;
      hs.censored = d.censored();
      if (p_.fs_mode > 0) {  // counts are logged; a birth frame carries no evidence (label U)
        hs.fs_label = 0;
        hs.fs_n_vox = d.fs.n_vox;
        hs.fs_n_free = d.fs.n_free;
        hs.fs_n_prior = 0;
        hs.fs_n_self = static_cast<int>(d.fs.occ.size());
        hs.fs_n_unknown = d.fs.n_unknown;
      }
      t.hist.push_back(hs);
      t.t_birth = stamp;
      t.last_app_request = stamp;
      applyAttributes(t, d, true);
      updateFootprint(t, stamp);
      if (p_.mover_test == 1) dvAppend(t, d, stamp);  // first history entry; no vote with a single frame
      tracks_.push_back(t);
      ++stats_.n_births;
      if (d.has_box) addQuery(f, d, kReasonNewTrack);
      if (!records_.empty()) {  // a birth is certain: its detection may seed the gallery
        AssignRec ar;
        ar.track_id = t.id;
        ar.det_id = d.id;
        ar.confident = true;
        records_.back().assigned.push_back(ar);
      }
    }

    // ---- refresh requests of confirmed tracks, ambiguity requests of open episodes ----
    for (std::size_t i = 0; i < tracks_.size(); ++i) {
      Track& t = tracks_[i];
      if (!t.confirmed || !t.updated || t.last_det_id < 0) continue;
      if (stamp - t.last_app_request < p_.t_app_refresh) continue;
      for (int j = 0; j < m; ++j) {
        const Detection& d = f.det(j);
        if (d.id == t.last_det_id && d.has_box) {
          addQuery(f, d, kReasonRefresh);
          t.last_app_request = stamp;
          break;
        }
      }
    }
    finishQueries(f);

    // ---- status, modes, episode signals ----
    syncOutputs(stamp);

    // ---- in-frame appearance results (stamp == this frame): gallery + margin only ----
    {
      std::vector<std::pair<std::pair<double, int>, Eigen::VectorXf> > todo;
      for (std::map<std::pair<double, int>, AppEntry>::iterator it = app_emb_.begin(); it != app_emb_.end(); ++it)
        if (!it->second.consumed && it->first.first <= stamp + 1e-9) {
          it->second.consumed = true;
          todo.push_back(std::make_pair(it->first, it->second.e));
        }
      for (std::size_t k = 0; k < todo.size(); ++k)
        delayedAppearance(todo[k].first.first, todo[k].first.second, todo[k].second,
                          todo[k].first.first < stamp - 1e-9);
    }
    trimCaches(stamp);

    stats_.n_episodes_open = static_cast<int>(episodes_.size());
    stats_.n_branches = 0;
    for (std::size_t e = 0; e < episodes_.size(); ++e) stats_.n_branches += static_cast<int>(episodes_[e].branches.size());
    return true;
  }

  /// Appearance result for detection `det_id` of the frame stamped `stamp` (any time after the
  /// request). Invalid crops / zero embeddings give no evidence. If the frame has been processed
  /// already: open-episode branches are reweighted by the LLR of the track they gave the detection
  /// to, the gallery of that track is updated if the association was confident, and the
  /// appearance margin is refreshed. If it has not been processed yet the embedding is held and
  /// enters that frame's association cost as -LLR.
  void addAppearance(double stamp, int det_id, const Eigen::VectorXf& emb, bool valid) {
    if (!valid) {
      ++app_invalid_;
      return;
    }
    Eigen::VectorXf e = emb;
    if (!normalizeEmbedding(e)) {
      ++app_invalid_;
      return;
    }
    const std::pair<double, int> key(stamp, det_id);
    std::map<std::pair<double, int>, AppEntry>::iterator it = app_emb_.find(key);
    if (it != app_emb_.end() && it->second.consumed) return;  // duplicate of an applied result
    AppEntry& ent = app_emb_[key];
    ent.e = e;
    if (!have_stamp_ || stamp > last_stamp_ + 1e-9) {
      ent.consumed = false;
      return;
    }
    ent.consumed = true;
    delayedAppearance(stamp, det_id, e, true);
  }

 private:
  struct AppEntry {
    Eigen::VectorXf e;
    bool consumed = false;
  };
  struct AssignRec {
    int track_id, det_id;
    bool confident;
  };
  struct FrameRecord {
    double stamp = 0.0;
    std::vector<AssignRec> assigned;
    std::vector<std::pair<int, int> > cands;  ///< (track id, detection id) inside the gate
  };
  struct Frame {
    double stamp = 0.0;
    const DetVec* dets = nullptr;
    std::vector<int> valid;
    FovPredicate fov;
    PdFunction pd_fn;
    double p_g = 0.0, log_fa = 0.0;
    std::vector<const Eigen::VectorXf*> emb;
    std::vector<GateRow> main_rows;
    std::vector<int> ep_of;       ///< per track index: episode index or -1
    std::vector<int> assign;      ///< per track index: valid-detection index, -1 miss, -2 unprocessed
    std::vector<char> conf;       ///< per track index: association confident
    std::vector<char> det_used;
    std::vector<char> handled;    ///< per track index: already updated by an episode this frame
    std::set<std::pair<int, int> > cands;  ///< (track id, detection id) inside a gate (episode members)
    std::vector<AppearanceQuery> raw_queries;
    const Detection& det(int j) const { return (*dets)[static_cast<std::size_t>(valid[static_cast<std::size_t>(j)])]; }
  };

  // ---------------------------------------------------------------------------------------------
  static bool isValid(const Detection& d) {
    if (!d.z.allFinite() || !d.R.allFinite()) return false;
    if (!std::isfinite(d.width) || !std::isfinite(d.height) || !std::isfinite(d.thickness) ||
        !std::isfinite(d.z_height))
      return false;
    // R must be a usable covariance (symmetric part positive definite)
    return d.R(0, 0) > 0.0 && d.R(1, 1) > 0.0 && (d.R(0, 0) * d.R(1, 1) - d.R(0, 1) * d.R(1, 0)) > 0.0;
  }

  int indexOfId(int id) const {
    for (std::size_t i = 0; i < tracks_.size(); ++i)
      if (tracks_[i].id == id) return static_cast<int>(i);
    return -1;
  }

  // Predict tracks and branch copies to the stamp. Existence gets the survival step.
  void predictAll(double stamp) {
    for (std::size_t i = 0; i < tracks_.size(); ++i) {
      Track& t = tracks_[i];
      t.dt_frame = std::max(0.0, stamp - t.kf.t);
      predictCore(t, stamp);
    }
    // drop tracks whose state went non-finite (cannot happen for finite inputs; safety net)
    std::set<int> bad;
    for (std::size_t i = 0; i < tracks_.size(); ++i)
      if (!isFinite(tracks_[i].kf)) bad.insert(tracks_[i].id);
    for (std::size_t e = 0; e < episodes_.size(); ++e) {
      Episode& E = episodes_[e];
      for (std::size_t b = 0; b < E.branches.size(); ++b)
        for (std::size_t k = 0; k < E.branches[b].tracks.size(); ++k) predictCore(E.branches[b].tracks[k], stamp);
      // a branch with a non-finite member is dropped; with no branch left the episode dissolves
      std::vector<Branch> keep;
      for (std::size_t b = 0; b < E.branches.size(); ++b) {
        bool ok = true;
        for (std::size_t k = 0; k < E.branches[b].tracks.size(); ++k) ok = ok && isFinite(E.branches[b].tracks[k].kf);
        if (ok) keep.push_back(E.branches[b]);
      }
      if (keep.size() != E.branches.size()) {
        E.branches.swap(keep);
        renormalise(E);
      }
      if (E.branches.empty()) E.dead = true;
    }
    episodes_.erase(std::remove_if(episodes_.begin(), episodes_.end(), [](const Episode& e) -> bool { return e.dead; }),
                    episodes_.end());
    if (!bad.empty()) {
      std::set<int> member_ids;
      for (std::size_t e = 0; e < episodes_.size(); ++e)
        member_ids.insert(episodes_[e].members.begin(), episodes_[e].members.end());
      const std::size_t before = tracks_.size();
      tracks_.erase(std::remove_if(tracks_.begin(), tracks_.end(),
                                   [&bad, &member_ids](const Track& t) -> bool {
                                     return bad.count(t.id) && !member_ids.count(t.id);
                                   }),
                    tracks_.end());
      stats_.n_deleted += static_cast<int>(before - tracks_.size());
    }
  }

  void predictCore(TrackCore& c, double stamp) const {
    const double dt = std::max(0.0, stamp - c.kf.t);
    predictTo(c.kf, stamp, p_.sigma_a);
    if (dt > 0.0) c.r *= std::pow(p_.p_survive, dt);
  }

  // Gate row of core state `c` of track `t` (t supplies z and the appearance gallery).
  void computeRow(const Frame& f, const Track& t, const TrackCore& c, GateRow& row) const {
    const int m = static_cast<int>(f.valid.size());
    row.cost.assign(static_cast<std::size_t>(m), kForbidden);
    row.n_cand = 0;
    const Eigen::Vector2d pos = c.kf.x.head<2>();
    double pd = 0.0;
    if (!f.fov || f.fov(pos)) {
      pd = f.pd_fn ? f.pd_fn(t, pos) : p_.p_d;
      if (!std::isfinite(pd)) pd = p_.p_d;
      pd = std::min(1.0, std::max(0.0, pd));
    }
    row.pd = pd;
    row.miss = pd > 0.0 ? -std::log(std::max(1e-12, 1.0 - pd * f.p_g)) : 0.0;
    const double log_pd = std::log(std::max(pd, p_.p_d_floor));
    for (int j = 0; j < m; ++j) {
      const Detection& d = f.det(j);
      const Innovation in = innovation(c.kf, d.z, d.R);
      if (in.d2 <= p_.gate_gamma && std::isfinite(in.log_lik)) {
        double ll = in.log_lik + log_pd - f.log_fa;
        const Eigen::VectorXf* e = f.emb[static_cast<std::size_t>(j)];
        if (e != nullptr && t.gallery.size() == e->size()) ll += appearanceLlr(cosineSimilarity(t.gallery, *e), p_.app);
        row.cost[static_cast<std::size_t>(j)] = -ll;
        ++row.n_cand;
      }
    }
  }

  // Columns (valid-detection indices) gated by any of the rows.
  static std::vector<int> gatedColumns(const std::vector<const GateRow*>& rows, int m) {
    std::vector<int> cols;
    for (int j = 0; j < m; ++j)
      for (std::size_t r = 0; r < rows.size(); ++r)
        if (rows[r]->cost[static_cast<std::size_t>(j)] != kForbidden) {
          cols.push_back(j);
          break;
        }
    return cols;
  }

  // K-best joint hypotheses of `rows` over the detection columns `cols`; the miss column of row r
  // is cols.size() + r in Assignment::row_to_col.
  static std::vector<Assignment> solveRows(const std::vector<const GateRow*>& rows, const std::vector<int>& cols,
                                           int K) {
    CostMatrix sub(static_cast<int>(rows.size()), static_cast<int>(cols.size()), kForbidden);
    std::vector<double> miss(rows.size());
    for (std::size_t r = 0; r < rows.size(); ++r) {
      miss[r] = rows[r]->miss;
      for (std::size_t c = 0; c < cols.size(); ++c)
        sub(static_cast<int>(r), static_cast<int>(c)) = rows[r]->cost[static_cast<std::size_t>(cols[c])];
    }
    return kBestAssignments(augmentWithMisses(sub, miss), std::max(1, K));
  }

  static int detOf(const Assignment& a, std::size_t row, const std::vector<int>& cols) {
    const int c = a.row_to_col[row];
    return (c >= 0 && c < static_cast<int>(cols.size())) ? cols[static_cast<std::size_t>(c)] : -1;
  }

  // Connected components of the gating graph over tracks. Members of one open episode are always
  // in one group, and a detection gated by a member in ANY branch connects.
  std::vector<std::vector<int> > buildGroups(const Frame& f, int n) const {
    std::vector<int> parent(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) parent[static_cast<std::size_t>(i)] = i;
    struct Find {
      static int root(std::vector<int>& p, int x) {
        while (p[static_cast<std::size_t>(x)] != x) {
          p[static_cast<std::size_t>(x)] = p[static_cast<std::size_t>(p[static_cast<std::size_t>(x)])];
          x = p[static_cast<std::size_t>(x)];
        }
        return x;
      }
      static void unite(std::vector<int>& p, int a, int b) {
        const int ra = root(p, a), rb = root(p, b);
        if (ra != rb) p[static_cast<std::size_t>(std::max(ra, rb))] = std::min(ra, rb);
      }
    };
    const int m = static_cast<int>(f.valid.size());
    std::vector<int> first(static_cast<std::size_t>(m), -1);  // first track gating detection j
    auto touch = [&](int ti, int j) {
      int& fj = first[static_cast<std::size_t>(j)];
      if (fj < 0) fj = ti;
      else Find::unite(parent, fj, ti);
    };
    for (int i = 0; i < n; ++i) {
      if (f.ep_of[static_cast<std::size_t>(i)] >= 0) continue;
      for (int j = 0; j < m; ++j)
        if (f.main_rows[static_cast<std::size_t>(i)].cost[static_cast<std::size_t>(j)] != kForbidden) touch(i, j);
    }
    for (std::size_t e = 0; e < episodes_.size(); ++e) {
      const Episode& E = episodes_[e];
      int anchor = -1;
      for (std::size_t k = 0; k < E.members.size(); ++k) {
        const int ti = indexOfId(E.members[k]);
        if (ti < 0) continue;
        if (anchor < 0) anchor = ti;
        else Find::unite(parent, anchor, ti);
        for (std::size_t b = 0; b < E.branches.size(); ++b)
          for (int j = 0; j < m; ++j)
            if (E.branches[b].rows[k].cost[static_cast<std::size_t>(j)] != kForbidden) touch(ti, j);
      }
    }
    std::vector<std::vector<int> > groups;
    std::vector<int> gidx(static_cast<std::size_t>(n), -1);
    for (int i = 0; i < n; ++i) {
      const int r = Find::root(parent, i);
      if (gidx[static_cast<std::size_t>(r)] < 0) {
        gidx[static_cast<std::size_t>(r)] = static_cast<int>(groups.size());
        groups.push_back(std::vector<int>());
      }
      groups[static_cast<std::size_t>(gidx[static_cast<std::size_t>(r)])].push_back(i);
    }
    return groups;
  }

  void processGroup(Frame& f, const std::vector<int>& g) {
    const int m = static_cast<int>(f.valid.size());
    std::vector<int> eps;  // indices of episodes touched by the group
    for (std::size_t k = 0; k < g.size(); ++k) {
      const int e = f.ep_of[static_cast<std::size_t>(g[k])];
      if (e >= 0 && std::find(eps.begin(), eps.end(), e) == eps.end()) eps.push_back(e);
    }
    if (eps.empty()) {
      std::vector<const GateRow*> rows;
      for (std::size_t k = 0; k < g.size(); ++k) rows.push_back(&f.main_rows[static_cast<std::size_t>(g[k])]);
      const std::vector<int> cols = gatedColumns(rows, m);
      for (std::size_t k = 0; k < g.size(); ++k) {
        f.assign[static_cast<std::size_t>(g[k])] = -1;
        f.conf[static_cast<std::size_t>(g[k])] = 1;
      }
      if (cols.empty()) return;  // nothing gated: all rows miss
      const std::vector<Assignment> hyps = solveRows(rows, cols, p_.k_best);
      if (hyps.empty()) return;
      const std::vector<double> w = hypothesisWeights(hyps);
      const double a = 1.0 - w[0];
      ++stats_.n_clusters;
      if (a > 0.05) ++stats_.n_ambiguous;
      for (std::size_t k = 0; k < g.size(); ++k) tracks_[static_cast<std::size_t>(g[k])].ambiguity_mass = a;
      if (a <= p_.beta * p_.risk_epsilon) {  // level 0: commit the best hypothesis
        for (std::size_t k = 0; k < g.size(); ++k) {
          const int j = detOf(hyps[0], k, cols);
          f.assign[static_cast<std::size_t>(g[k])] = j;
          if (j >= 0) f.det_used[static_cast<std::size_t>(j)] = 1;
        }
        return;
      }
      eps.push_back(openEpisode(f, g, a));
    }
    // ---- episode path: merge touched episodes, add late joiners, expand ----
    const int keep = eps[0];
    for (std::size_t k = 1; k < eps.size(); ++k) mergeEpisodes(f, keep, eps[k]);
    joinMembers(f, keep, g);
    expandEpisode(f, keep);
  }

  int openEpisode(Frame& f, const std::vector<int>& g, double a) {
    Episode E;
    E.id = next_episode_id_++;
    E.t_open = f.stamp;
    Branch root;
    for (std::size_t k = 0; k < g.size(); ++k) {
      E.members.push_back(tracks_[static_cast<std::size_t>(g[k])].id);
      root.tracks.push_back(tracks_[static_cast<std::size_t>(g[k])]);  // slicing Track -> TrackCore on purpose
      root.rows.push_back(f.main_rows[static_cast<std::size_t>(g[k])]);
    }
    E.branches.push_back(root);
    episodes_.push_back(E);
    const int idx = static_cast<int>(episodes_.size()) - 1;
    for (std::size_t k = 0; k < g.size(); ++k) f.ep_of[static_cast<std::size_t>(g[k])] = idx;
    ++stats_.n_episodes_opened;
    std::ostringstream note;
    note << "a_C=" << a << " tracks=";
    for (std::size_t k = 0; k < g.size(); ++k) note << (k ? ";" : "") << E.members[k];
    logEvent(f.stamp, E.id, "episode_open", note.str());
    return idx;
  }

  // Product of two episodes' branch sets (independent hypotheses multiply), pruned to K_max.
  void mergeEpisodes(Frame& f, int keep, int other) {
    Episode& A = episodes_[static_cast<std::size_t>(keep)];
    Episode& B = episodes_[static_cast<std::size_t>(other)];
    std::vector<Branch> prod;
    for (std::size_t a = 0; a < A.branches.size(); ++a)
      for (std::size_t b = 0; b < B.branches.size(); ++b) {
        Branch nb = A.branches[a];
        nb.tracks.insert(nb.tracks.end(), B.branches[b].tracks.begin(), B.branches[b].tracks.end());
        nb.rows.insert(nb.rows.end(), B.branches[b].rows.begin(), B.branches[b].rows.end());
        nb.log.insert(nb.log.end(), B.branches[b].log.begin(), B.branches[b].log.end());
        nb.logw = A.branches[a].logw + B.branches[b].logw;
        prod.push_back(nb);
      }
    A.members.insert(A.members.end(), B.members.begin(), B.members.end());
    A.branches.swap(prod);
    A.dropped_mass += B.dropped_mass;
    A.t_open = std::min(A.t_open, B.t_open);
    renormalise(A);
    pruneBranches(A);
    logEvent(f.stamp, B.id, "episode_close", "merged into " + std::to_string(A.id));
    B.dead = true;
    B.branches.clear();
    B.members.clear();
    for (std::size_t i = 0; i < f.ep_of.size(); ++i)
      if (f.ep_of[i] == other) f.ep_of[i] = keep;
    ++stats_.n_episodes_closed;
    ++stats_.n_episodes_merged;
  }

  void joinMembers(Frame& f, int ei, const std::vector<int>& g) {
    Episode& E = episodes_[static_cast<std::size_t>(ei)];
    for (std::size_t k = 0; k < g.size(); ++k) {
      const int ti = g[k];
      if (f.ep_of[static_cast<std::size_t>(ti)] == ei) continue;
      E.members.push_back(tracks_[static_cast<std::size_t>(ti)].id);
      for (std::size_t b = 0; b < E.branches.size(); ++b) {
        E.branches[b].tracks.push_back(tracks_[static_cast<std::size_t>(ti)]);
        E.branches[b].rows.push_back(f.main_rows[static_cast<std::size_t>(ti)]);
      }
      f.ep_of[static_cast<std::size_t>(ti)] = ei;
    }
  }

  static void renormalise(Episode& E) {
    if (E.branches.empty()) return;
    double mx = -std::numeric_limits<double>::infinity();
    for (std::size_t b = 0; b < E.branches.size(); ++b) mx = std::max(mx, E.branches[b].logw);
    double s = 0.0;
    for (std::size_t b = 0; b < E.branches.size(); ++b) s += std::exp(E.branches[b].logw - mx);
    const double lse = mx + std::log(s);
    for (std::size_t b = 0; b < E.branches.size(); ++b) {
      E.branches[b].logw -= lse;
      E.branches[b].w = std::exp(E.branches[b].logw);
    }
  }

  // Sort by weight, keep K_max, drop weights < eps_w (never the best), record the dropped mass.
  void pruneBranches(Episode& E) const {
    std::stable_sort(E.branches.begin(), E.branches.end(),
                     [](const Branch& a, const Branch& b) -> bool { return a.logw > b.logw; });
    std::size_t keep = 0;
    while (keep < E.branches.size() && static_cast<int>(keep) < p_.K_max && (keep == 0 || E.branches[keep].w >= p_.eps_w))
      ++keep;
    double dropped = 0.0;
    for (std::size_t b = keep; b < E.branches.size(); ++b) dropped += E.branches[b].w;
    E.branches.resize(keep);
    E.dropped_mass += dropped;
    renormalise(E);
  }

  void expandEpisode(Frame& f, int ei) {
    Episode& E = episodes_[static_cast<std::size_t>(ei)];
    const int m = static_cast<int>(f.valid.size());
    const std::size_t nm = E.members.size();
    const std::size_t nb = E.branches.size();
    // union of gated columns over all branches and members
    std::vector<char> gated(static_cast<std::size_t>(m), 0);
    for (std::size_t b = 0; b < nb; ++b)
      for (std::size_t k = 0; k < nm; ++k)
        for (int j = 0; j < m; ++j)
          if (E.branches[b].rows[k].cost[static_cast<std::size_t>(j)] != kForbidden) gated[static_cast<std::size_t>(j)] = 1;
    std::vector<int> cols;
    for (int j = 0; j < m; ++j)
      if (gated[static_cast<std::size_t>(j)]) cols.push_back(j);

    // candidate pairs (any branch) for the appearance margin
    for (std::size_t k = 0; k < nm; ++k)
      for (std::size_t b = 0; b < nb; ++b)
        for (int j = 0; j < m; ++j)
          if (E.branches[b].rows[k].cost[static_cast<std::size_t>(j)] != kForbidden)
            f.cands.insert(std::make_pair(E.members[k], f.det(j).id));

    // separation: in EVERY branch, no detection is gated by two members (judged per branch: a
    // detection gated by track 0 in one branch and by track 1 in another is not "shared")
    {
      bool all_sep = true;
      for (std::size_t b = 0; b < nb && all_sep; ++b) {
        std::vector<int> par(nm);
        for (std::size_t k = 0; k < nm; ++k) par[k] = static_cast<int>(k);
        std::vector<int> owner(static_cast<std::size_t>(m), -1);
        for (std::size_t k = 0; k < nm; ++k)
          for (int j = 0; j < m; ++j) {
            if (E.branches[b].rows[k].cost[static_cast<std::size_t>(j)] == kForbidden) continue;
            int& o = owner[static_cast<std::size_t>(j)];
            if (o < 0) {
              o = static_cast<int>(k);
              continue;
            }
            int x = o, y = static_cast<int>(k);
            while (par[static_cast<std::size_t>(x)] != x) x = par[static_cast<std::size_t>(x)];
            while (par[static_cast<std::size_t>(y)] != y) y = par[static_cast<std::size_t>(y)];
            if (x != y) par[static_cast<std::size_t>(std::max(x, y))] = std::min(x, y);
          }
        int comps = 0;
        for (std::size_t k = 0; k < nm; ++k)
          if (par[k] == static_cast<int>(k)) ++comps;
        if (comps != static_cast<int>(nm)) all_sep = false;
      }
      if (all_sep) ++E.sep_frames;
      else E.sep_frames = 0;
    }

    // children: every branch expanded with its own top-K_max hypotheses
    struct Child {
      std::size_t parent;
      std::size_t hyp;
      double logw;
    };
    std::vector<std::vector<Assignment> > hyps(nb);
    std::vector<Child> kids;
    for (std::size_t b = 0; b < nb; ++b) {
      std::vector<const GateRow*> rows(nm);
      for (std::size_t k = 0; k < nm; ++k) rows[k] = &E.branches[b].rows[k];
      hyps[b] = solveRows(rows, cols, p_.K_max);
      for (std::size_t h = 0; h < hyps[b].size(); ++h) {
        Child c;
        c.parent = b;
        c.hyp = h;
        c.logw = E.branches[b].logw - hyps[b][h].cost;
        kids.push_back(c);
      }
    }
    std::vector<Branch> next;
    if (kids.empty()) {  // solver failure: every member misses in every branch
      next = E.branches;
      for (std::size_t b = 0; b < next.size(); ++b) {
        next[b].last_j.assign(nm, -1);
        for (std::size_t k = 0; k < nm; ++k) applyMiss(next[b].tracks[k], E.branches[b].rows[k].pd);
      }
    } else {
      std::stable_sort(kids.begin(), kids.end(), [](const Child& a, const Child& b) -> bool { return a.logw > b.logw; });
      const double mx = kids[0].logw;
      double s = 0.0;
      for (std::size_t c = 0; c < kids.size(); ++c) s += std::exp(kids[c].logw - mx);
      const double lse = mx + std::log(s);
      std::size_t keep = 0;
      double dropped = 0.0;
      while (keep < kids.size() && static_cast<int>(keep) < p_.K_max &&
             (keep == 0 || std::exp(kids[keep].logw - lse) >= p_.eps_w))
        ++keep;
      for (std::size_t c = keep; c < kids.size(); ++c) dropped += std::exp(kids[c].logw - lse);
      E.dropped_mass += dropped;
      for (std::size_t c = 0; c < keep; ++c) {
        const Branch& par = E.branches[kids[c].parent];
        const Assignment& as = hyps[kids[c].parent][kids[c].hyp];
        Branch nbr;
        nbr.tracks = par.tracks;
        nbr.log = par.log;
        nbr.logw = kids[c].logw;
        nbr.last_j.assign(nm, -1);
        for (std::size_t k = 0; k < nm; ++k) {
          const int j = detOf(as, k, cols);
          nbr.last_j[k] = j;
          if (j >= 0) {
            const int own = indexOfId(E.members[k]);
            applyHitCore(nbr.tracks[k], f, j, par.rows[k].pd, own >= 0 ? &tracks_[static_cast<std::size_t>(own)] : nullptr);
            nbr.log.push_back(mkLog(f.stamp, E.members[k], f.det(j).id));
          } else {
            applyMiss(nbr.tracks[k], par.rows[k].pd);
            nbr.log.push_back(mkLog(f.stamp, E.members[k], -1));
          }
        }
        next.push_back(nbr);
      }
    }
    E.branches.swap(next);
    renormalise(E);
    ++E.frames;

    // trim logs to the episode horizon
    for (std::size_t b = 0; b < E.branches.size(); ++b) {
      std::vector<LogEntry>& lg = E.branches[b].log;
      std::size_t cut = 0;
      while (cut < lg.size() && lg[cut].t < f.stamp - std::max(p_.t_episode_max, p_.app_horizon) - 1.0) ++cut;
      if (cut > 0) lg.erase(lg.begin(), lg.begin() + static_cast<std::ptrdiff_t>(cut));
    }

    // signals and top-branch assignments
    const Branch& top = E.branches[0];
    const double a_ep = 1.0 - top.w;
    ++stats_.n_clusters;
    if (a_ep > 0.05) ++stats_.n_ambiguous;
    const bool confident = top.w >= 1.0 - p_.beta * p_.risk_epsilon;
    for (std::size_t k = 0; k < nm; ++k) {
      const int ti = indexOfId(E.members[k]);
      if (ti < 0) continue;
      Track& t = tracks_[static_cast<std::size_t>(ti)];
      t.ambiguity_mass = a_ep;
      t.episode_id = E.id;
      const int j = top.last_j.empty() ? -1 : top.last_j[k];
      f.assign[static_cast<std::size_t>(ti)] = j;
      f.conf[static_cast<std::size_t>(ti)] = confident ? 1 : 0;
      if (j >= 0) f.det_used[static_cast<std::size_t>(j)] = 1;
    }
    // ambiguity requests for the cluster
    if (a_ep > p_.beta * p_.risk_epsilon)
      for (std::size_t c = 0; c < cols.size(); ++c)
        if (f.det(cols[c]).has_box) addQuery(f, f.det(cols[c]), kReasonAmbiguity);
    writeEpisodeLog(f, E);
    // top branch -> main track (marginal existence, top state, top history)
    for (std::size_t k = 0; k < nm; ++k) {
      const int ti = indexOfId(E.members[k]);
      if (ti < 0) continue;
      Track& t = tracks_[static_cast<std::size_t>(ti)];
      double r_marg = 0.0;
      for (std::size_t b = 0; b < E.branches.size(); ++b) r_marg += E.branches[b].w * E.branches[b].tracks[k].r;
      const double t_prev_fp = t.last_update;
      static_cast<TrackCore&>(t) = top.tracks[k];
      t.r = r_marg;
      f.handled[static_cast<std::size_t>(ti)] = 1;
      const int j = f.assign[static_cast<std::size_t>(ti)];
      if (j >= 0) {
        updateFootprint(t, t_prev_fp);
        applyAttributes(t, f.det(j), false);
        updateMoverFlag(t, t.hist, f.stamp, &f.det(j));
      }
    }
  }

  static LogEntry mkLog(double t, int track_id, int det_id) {
    LogEntry l;
    l.t = t;
    l.track_id = track_id;
    l.det_id = det_id;
    return l;
  }

  // Close rule: max weight >= 1 - beta*eps, members separated for n_sep frames, or too long.
  void closePass(Frame& f) {
    for (std::size_t e = 0; e < episodes_.size(); ++e) {
      Episode& E = episodes_[e];
      if (E.dead || E.branches.empty()) continue;
      const char* reason = nullptr;
      if (E.top_w() >= 1.0 - p_.beta * p_.risk_epsilon) reason = "resolved";
      else if (p_.n_sep > 0 && E.sep_frames >= p_.n_sep) reason = "separated";
      else if (f.stamp - E.t_open > p_.t_episode_max) reason = "timeout";
      if (reason == nullptr) continue;
      // commit the top branch into the main tracks
      const Branch& top = E.branches[0];
      for (std::size_t k = 0; k < E.members.size(); ++k) {
        const int ti = indexOfId(E.members[k]);
        if (ti < 0) continue;
        static_cast<TrackCore&>(tracks_[static_cast<std::size_t>(ti)]) = top.tracks[k];
        tracks_[static_cast<std::size_t>(ti)].episode_id = -1;
      }
      std::ostringstream note;
      note << reason << " w_top=" << E.top_w() << " frames=" << E.frames << " dropped=" << E.dropped_mass;
      logEvent(f.stamp, E.id, "episode_close", note.str());
      E.dead = true;
      ++stats_.n_episodes_closed;
    }
    episodes_.erase(std::remove_if(episodes_.begin(), episodes_.end(), [](const Episode& e) -> bool { return e.dead; }),
                    episodes_.end());
  }

  // ---------------------------------------------------------------------------------------------
  // Core updates (shared by main tracks and branch copies).
  double ipdaHit(double r, double pd, double Lambda) const {
    const double num = r * (1.0 - pd + Lambda);
    const double den = 1.0 - r * pd + r * Lambda;
    return den > 1e-300 ? std::min(1.0, std::max(0.0, num / den)) : r;
  }

  void applyHitCore(TrackCore& c, const Frame& f, int j, double pd, const Track* owner = nullptr) const {
    const Detection& d = f.det(j);
    const Innovation in = innovation(c.kf, d.z, d.R);
    const double pd_eff = std::max(pd, p_.p_d_floor);
    const double Lambda = pd_eff * std::exp(in.log_lik) / p_.lambda_fa;
    update(c.kf, d.z, d.R);
    c.r = ipdaHit(c.r, pd_eff, Lambda);
    ++c.hits;
    c.consecutive_misses = 0;
    c.updated = true;
    c.last_update = f.stamp;
    c.last_det_id = d.id;
    HistSample hs;
    hs.t = f.stamp;
    hs.z = d.z;
    hs.R = d.R;
    hs.censored = d.censored();
    if (p_.fs_mode > 0 && d.fs.valid && owner != nullptr) labelFrame(hs, d.fs, *owner);
    c.hist.push_back(hs);
    trimHistory(c.hist, f.stamp, p_.t_glrt);
  }

  // Free-space label of one frame for track `owner` (plan section 1.2): an occupied-run voxel is
  // static evidence only if the track's footprint had NOT covered its column at or before the start
  // of the voxel's occupied run (otherwise the track itself explains the occupancy).
  //   D: more ever-free than prior-occupied voxels; S: more prior-occupied than ever-free; else U.
  void labelFrame(HistSample& hs, const FsDetEvidence& e, const Track& owner) const {
    int n_prior = 0, n_self = 0;
    for (std::size_t k = 0; k < e.occ.size(); ++k) {
      const std::unordered_map<int64_t, double>::const_iterator it = owner.visited.find(e.occ[k].first);
      if (it == owner.visited.end() || it->second > e.occ[k].second + 1e-6) ++n_prior;
      else ++n_self;
    }
    hs.fs_n_vox = e.n_vox;
    hs.fs_n_free = e.n_free;
    hs.fs_n_prior = n_prior;
    hs.fs_n_self = n_self;
    hs.fs_n_unknown = e.n_unknown;
    const double L = std::log((1.0 - p_.fs_eps) / p_.fs_eps);
    if (e.n_free > n_prior) { hs.fs_label = 1; hs.fs_llr = L; }
    else if (n_prior > e.n_free) { hs.fs_label = 2; hs.fs_llr = -L; }
    else { hs.fs_label = 0; hs.fs_llr = 0.0; }
  }

  // Footprint memory: every column within the track's inflated footprint of its position gets
  // visited[col] = min(existing, t_visit); t_visit = the track's previous update time, because
  // between two updates it may have been anywhere on its way.
  void updateFootprint(Track& t, double t_visit) const {
    if (p_.fs_mode <= 0) return;
    const double sigma = std::sqrt(std::max(0.0, std::max(t.kf.P(0, 0), t.kf.P(1, 1))));
    const double rfp = t.radius(p_) + p_.fs_voxel * 0.7071067811865476 + p_.fs_fp_k * sigma;
    const double x = t.kf.x(0), y = t.kf.x(1);
    if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(rfp)) return;
    const double v = p_.fs_voxel;
    const int i0 = static_cast<int>(std::floor((x - rfp) / v)), i1 = static_cast<int>(std::floor((x + rfp) / v));
    const int j0 = static_cast<int>(std::floor((y - rfp) / v)), j1 = static_cast<int>(std::floor((y + rfp) / v));
    for (int ix = i0; ix <= i1; ++ix)
      for (int iy = j0; iy <= j1; ++iy) {
        const double dx = (ix + 0.5) * v - x, dy = (iy + 0.5) * v - y;
        if (dx * dx + dy * dy > rfp * rfp) continue;
        const int64_t key = columnKey(ix, iy);
        const std::unordered_map<int64_t, double>::iterator it = t.visited.find(key);
        if (it == t.visited.end()) t.visited.insert(std::make_pair(key, t_visit));
        else if (t_visit < it->second) it->second = t_visit;
      }
    if (t.visited.size() > 600) {  // evict columns that left the rolling grid
      const double lim = 0.5 * p_.fs_grid_xy + rfp;
      for (std::unordered_map<int64_t, double>::iterator it = t.visited.begin(); it != t.visited.end();) {
        const int cx = static_cast<int32_t>(it->first >> 32);
        const int cy = static_cast<int32_t>(static_cast<uint32_t>(it->first & 0xffffffffLL));
        if (std::fabs((cx + 0.5) * v - x) > lim || std::fabs((cy + 0.5) * v - y) > lim) it = t.visited.erase(it);
        else ++it;
      }
    }
  }

  void applyMiss(TrackCore& c, double pd) const {
    c.updated = false;
    ++c.consecutive_misses;
    c.r = c.r * (1.0 - pd) / std::max(1e-12, 1.0 - c.r * pd);
  }

  // A detection just outside the 0.997 gate of a confirmed track that found no detection this
  // frame is most likely that track's own measurement outlier, not a new target.
  bool insideBirthExclusion(const Detection& d) const {
    if (!(p_.birth_suppress_gamma > 0.0)) return false;
    for (std::size_t i = 0; i < tracks_.size(); ++i) {
      const Track& t = tracks_[i];
      if (!t.confirmed || t.updated) continue;
      if (innovation(t.kf, d.z, d.R).d2 <= p_.birth_suppress_gamma) return true;
    }
    return false;
  }

  // Low-pass size / height / z. Never overwritten by a single frame; the first sample initialises.
  void applyAttributes(Track& t, const Detection& d, bool init) const {
    if (init) {
      t.width = d.width;
      t.height = d.height;
      t.thickness = d.thickness;
      t.z = d.z_height;
    } else {
      const double a = p_.size_alpha;
      // A detection cut by the image border only shows part of the object: its width is a lower
      // bound, so it may enlarge the low-pass width but never shrink it.
      if (!(d.truncated_lr || d.truncated_um) || d.width > t.width) t.width += a * (d.width - t.width);
      t.height += a * (d.height - t.height);
      if (!d.truncated_range || d.thickness > t.thickness) t.thickness += a * (d.thickness - t.thickness);
      t.z += a * (d.z_height - t.z);
    }
    t.has_box = d.has_box;
    t.box_x = d.box_x;
    t.box_y = d.box_y;
    t.box_w = d.box_w;
    t.box_h = d.box_h;
  }

  // GLRT mover test with hysteresis; runs on associated frames only, so a mover stays a mover
  // while coasting.
  void updateMoverFlag(Track& t, const History& hist, double stamp, const Detection* det = nullptr) const {
    // A frame whose detection was cut by the image border (or the depth cutoff) carries no motion information (the
    // sample is censored in glrt()): the flag and its counters keep their state, as while coasting.
    if (p_.fs_mode > 0 && !hist.empty() && hist.back().t >= stamp - 1e-9) {  // debug fields of this update
      const HistSample& h = hist.back();
      t.fs_label_last = h.fs_label;
      t.fs_n_vox = h.fs_n_vox;
      t.fs_n_free = h.fs_n_free;
      t.fs_n_prior = h.fs_n_prior;
      t.fs_n_self = h.fs_n_self;
      t.fs_n_unknown = h.fs_n_unknown;
    }
    if (!hist.empty() && hist.back().t >= stamp - 1e-9) t.censored_last = hist.back().censored;  // debug field, also with fs_mode off
    if (det != nullptr) t.um_trunc_last = det->truncated_um;
    if (p_.mover_test == 1) {  // DODT point-level voting replaces the GLRT and its hysteresis (see dodt_vote.h)
      moverDodt(t, hist, stamp, det);
      return;
    }
    if (!hist.empty() && hist.back().censored && hist.back().t >= stamp - 1e-9) return;
    const GlrtResult g = glrt(hist, stamp, p_.t_glrt, p_.glrt_min_samples, p_.glrt_min_span);
    t.motion_m = g.valid ? g.stat : 0.0;
    bool significant = g.valid && (g.stat > p_.motion_chi2) && (g.v.norm() > p_.v_floor);
    t.glrt_valid = g.valid;  // debug fields (/scot/tracks_debug), set in every mode; no decision reads them
    t.glrt_n = g.n;
    t.glrt_speed = g.valid ? g.v.norm() : 0.0;
    if (p_.fs_mode > 0) {
      // Free-space evidence as a likelihood term: T' = T + 2 * sum of the sample LLRs over exactly
      // the samples glrt() used. Mode 2 decides with T'; mode 1 only records it.
      double lam = 0.0;
      for (History::const_iterator it = hist.begin(); it != hist.end(); ++it) {
        if (it->censored || it->t < stamp - p_.t_glrt - 1e-9 || it->t > stamp + 1e-9) continue;
        lam += it->fs_llr;
      }
      const double Tc = g.stat + 2.0 * lam;
      const bool sig_c = g.valid && (Tc > p_.motion_chi2) && (g.v.norm() > p_.v_floor);
      t.fs_lambda = lam;
      t.motion_comb = g.valid ? Tc : 0.0;
      t.sig_used = (p_.fs_mode == 2) ? sig_c : significant;
      t.sig_alt = (p_.fs_mode == 2) ? significant : sig_c;
      if (p_.fs_mode == 2) significant = sig_c;
    }
    if (significant) {
      if (t.on_count == 0) t.on_since = stamp;
      ++t.on_count;
      t.off_count = 0;
    } else {
      ++t.off_count;
      t.on_count = 0;
    }
    if (!t.mover && t.on_count >= p_.n_on && stamp - t.on_since >= p_.t_on - 1e-9) {
      t.mover = true;
      t.off_count = 0;
    } else if (t.mover && t.off_count >= p_.n_off) {
      t.mover = false;
      t.on_count = 0;
    }
  }

  // History entry of a track for this frame (member points + camera pose + box position).
  void dvAppend(Track& t, const Detection& d, double stamp) const {
    DvEntry e;
    e.t = stamp;
    e.cam_pos = cam_pos_;
    e.cam_rot = cam_rot_;
    e.pts = d.pts;
    e.box = Eigen::Vector3d(t.kf.x(0), t.kf.x(1), d.z_height);
    dvPush(t.dv_hist, p_.dv, std::move(e));
  }

  // mover_test = dodt_vote: the mover flag is DODT's dynamic decision of this frame (dodt_vote.h). It is
  // re-evaluated only on frames with an associated detection (this function is called from the hit paths
  // only), so while a track coasts the last decision persists, exactly like the GLRT flag. The GLRT is
  // still computed for the log columns (glrt_*), but nothing reads it.
  void moverDodt(Track& t, const History& hist, double stamp, const Detection* det) const {
    const GlrtResult g = glrt(hist, stamp, p_.t_glrt, p_.glrt_min_samples, p_.glrt_min_span);
    t.motion_m = g.valid ? g.stat : 0.0;
    t.glrt_valid = g.valid;
    t.glrt_n = g.n;
    t.glrt_speed = g.valid ? g.v.norm() : 0.0;
    if (det == nullptr) return;
    dvAppend(t, *det, stamp);
    if (det->truncated_um) {  // V6: the box edge is a segmentation border, the frame casts no vote; the flag keeps its state (as a censored GLRT frame)
      t.dv = DvResult();
      t.dv.gap = std::min(static_cast<int>(t.dv_hist.size()) - 1, p_.dv.frame_skip);
      t.dv.n_pts = static_cast<int>(det->pts.size());
      t.sig_used = false;
      return;
    }
    t.dv = dodtClassify(t.dv_hist, p_.dv, Eigen::Vector2d(t.kf.x(2), t.kf.x(3)));
    t.sig_used = t.dv.candidate;
    t.sig_alt = false;
    t.mover = t.dv.dynamic;
  }

  // ---------------------------------------------------------------------------------------------
  // Frame bookkeeping, appearance.
  void recordFrame(Frame& f) {
    FrameRecord rec;
    rec.stamp = f.stamp;
    for (std::size_t i = 0; i < tracks_.size() && i < f.assign.size(); ++i) {
      const int j = f.assign[i];
      if (j >= 0) {
        AssignRec a;
        a.track_id = tracks_[i].id;
        a.det_id = f.det(j).id;
        a.confident = f.conf[i] != 0;
        rec.assigned.push_back(a);
      }
      if (!f.handled[i]) {
        const GateRow& row = f.main_rows[i];
        for (std::size_t jj = 0; jj < row.cost.size(); ++jj)
          if (row.cost[jj] != kForbidden)
            rec.cands.push_back(std::make_pair(tracks_[i].id, f.det(static_cast<int>(jj)).id));
      }
    }
    rec.cands.insert(rec.cands.end(), f.cands.begin(), f.cands.end());
    records_.push_back(rec);
    while (!records_.empty() && records_.front().stamp < f.stamp - p_.app_horizon - 1e-9) records_.pop_front();
  }

  void addQuery(Frame& f, const Detection& d, int reason) {
    AppearanceQuery q;
    q.stamp = f.stamp;
    q.det_id = d.id;
    q.box_x = d.box_x;
    q.box_y = d.box_y;
    q.box_w = d.box_w;
    q.box_h = d.box_h;
    if (std::isfinite(d.depth)) {
      q.depth_min = std::max(0.0, d.depth - 0.5 * d.thickness - p_.app_depth_margin);
      q.depth_max = d.depth + 0.5 * d.thickness + p_.app_depth_margin;
    }
    q.reason = reason;
    f.raw_queries.push_back(q);
  }

  // Ambiguity-cluster requests, then priority order (ambiguity > new track > refresh), dedupe by
  // detection, cap at app_max_per_frame.
  void finishQueries(Frame& f) {
    static const int prio[3] = {1, 0, 2};  // reason order
    std::set<int> seen;
    for (int pi = 0; pi < 3; ++pi)
      for (std::size_t k = 0; k < f.raw_queries.size(); ++k) {
        const AppearanceQuery& q = f.raw_queries[k];
        if (q.reason != prio[pi] || seen.count(q.det_id)) continue;
        if (static_cast<int>(queries_.size()) >= p_.app_max_per_frame) break;
        seen.insert(q.det_id);
        queries_.push_back(q);
      }
    stats_.n_requests = static_cast<int>(queries_.size());
  }

  // Delayed (or in-frame) appearance evidence for (stamp, det_id). `reweight`: apply the LLR to
  // the open branches (false for in-frame results, which already entered the association costs).
  void delayedAppearance(double stamp, int det_id, const Eigen::VectorXf& e, bool reweight) {
    if (reweight) {
      for (std::size_t ep = 0; ep < episodes_.size(); ++ep) {
        Episode& E = episodes_[ep];
        bool changed = false;
        for (std::size_t b = 0; b < E.branches.size(); ++b) {
          Branch& br = E.branches[b];
          for (std::size_t q = 0; q < br.log.size(); ++q) {
            const LogEntry& l = br.log[q];
            if (l.det_id != det_id || std::fabs(l.t - stamp) > 1e-6) continue;
            const int ti = indexOfId(l.track_id);
            if (ti < 0) continue;
            const Track& t = tracks_[static_cast<std::size_t>(ti)];
            if (t.gallery.size() != e.size()) continue;
            br.logw += appearanceLlr(cosineSimilarity(t.gallery, e), p_.app);
            changed = true;
          }
        }
        if (changed) {
          renormalise(E);
          std::stable_sort(E.branches.begin(), E.branches.end(),
                           [](const Branch& a, const Branch& b) -> bool { return a.logw > b.logw; });
        }
      }
    }
    // record of that frame: which track took the detection, was it confident, candidates
    const FrameRecord* rec = nullptr;
    for (std::deque<FrameRecord>::const_iterator it = records_.begin(); it != records_.end(); ++it)
      if (std::fabs(it->stamp - stamp) < 1e-6) rec = &*it;
    if (rec == nullptr) return;
    // margin: best minus second-best LLR over the candidate detections (with a result) of a track
    std::set<int> cand_tracks;
    for (std::size_t c = 0; c < rec->cands.size(); ++c)
      if (rec->cands[c].second == det_id) cand_tracks.insert(rec->cands[c].first);
    for (std::set<int>::const_iterator it = cand_tracks.begin(); it != cand_tracks.end(); ++it) {
      const int ti = indexOfId(*it);
      if (ti < 0) continue;
      Track& t = tracks_[static_cast<std::size_t>(ti)];
      if (t.gallery.size() == 0) continue;
      std::vector<double> llrs;
      for (std::size_t c = 0; c < rec->cands.size(); ++c) {
        if (rec->cands[c].first != *it) continue;
        std::map<std::pair<double, int>, AppEntry>::const_iterator ae = app_emb_.find(std::make_pair(stamp, rec->cands[c].second));
        if (ae == app_emb_.end() || ae->second.e.size() != t.gallery.size()) continue;
        llrs.push_back(appearanceLlr(cosineSimilarity(t.gallery, ae->second.e), p_.app));
      }
      if (llrs.size() >= 2) {
        std::sort(llrs.begin(), llrs.end(), std::greater<double>());
        t.appearance_margin = llrs[0] - llrs[1];
        t.appearance_margin_t = stamp;
      }
    }
    // gallery update only for confident associations
    for (std::size_t a = 0; a < rec->assigned.size(); ++a) {
      if (rec->assigned[a].det_id != det_id) continue;
      const int ti = indexOfId(rec->assigned[a].track_id);
      if (ti < 0 || !rec->assigned[a].confident) continue;
      Track& t = tracks_[static_cast<std::size_t>(ti)];
      if (t.episode_id >= 0) {  // still inside an open episode: only if its top branch is settled
        bool settled = false;
        for (std::size_t ep = 0; ep < episodes_.size(); ++ep)
          if (episodes_[ep].id == t.episode_id) settled = episodes_[ep].top_w() >= 1.0 - p_.beta * p_.risk_epsilon;
        if (!settled) continue;
      }
      galleryUpdate(t.gallery, e, p_.app.alpha);
    }
  }

  void trimCaches(double stamp) {
    for (std::map<std::pair<double, int>, AppEntry>::iterator it = app_emb_.begin(); it != app_emb_.end();) {
      if (it->first.first < stamp - 2.0 * p_.app_horizon - 1e-9) app_emb_.erase(it++);
      else ++it;
    }
    while (app_emb_.size() > 512) app_emb_.erase(app_emb_.begin());
  }

  // Status, exported modes, published ambiguity signals.
  void syncOutputs(double stamp) {
    for (std::size_t i = 0; i < tracks_.size(); ++i) {
      Track& t = tracks_[i];
      if (!t.confirmed) t.status = Track::TENTATIVE;
      else t.status = t.updated ? Track::CONFIRMED : Track::COASTING;
      t.mover_out = t.mover && (p_.coast_mover == 0 || t.updated);  // V5: a coasting track is not published as mover
      t.modes.clear();
      const Episode* E = nullptr;
      std::size_t slot = 0;
      for (std::size_t e = 0; e < episodes_.size() && E == nullptr; ++e)
        for (std::size_t k = 0; k < episodes_[e].members.size(); ++k)
          if (episodes_[e].members[k] == t.id) {
            E = &episodes_[e];
            slot = k;
            break;
          }
      if (E != nullptr) {
        t.episode_id = E->id;
        for (std::size_t b = 0; b < E->branches.size(); ++b) {
          TrackMode md;
          md.weight = E->branches[b].w;
          md.kf = E->branches[b].tracks[slot].kf;
          t.modes.push_back(md);
        }
      } else {
        t.episode_id = -1;
        TrackMode md;
        md.weight = 1.0;
        md.kf = t.kf;
        t.modes.push_back(md);
      }
      if (stamp - t.appearance_margin_t > p_.margin_hold) t.appearance_margin = std::numeric_limits<double>::quiet_NaN();
    }
  }

  // ---------------------------------------------------------------------------------------------
  // Episode CSV log: t,episode_id,branch_idx,weight,track_id,det_id,event,note
  bool openLog() {
    if (p_.episode_log_path.empty()) return false;
    if (log_.is_open()) return true;
    log_.open(p_.episode_log_path.c_str(), std::ios::out | std::ios::app);
    if (!log_.is_open()) return false;
    log_.seekp(0, std::ios::end);
    if (log_.tellp() == std::streampos(0)) log_ << "t,episode_id,branch_idx,weight,track_id,det_id,event,note\n";
    return true;
  }

  void logEvent(double t, int episode_id, const char* event, const std::string& note) {
    if (!openLog()) return;
    log_.precision(9);
    log_ << t << ',' << episode_id << ",-1,1,-1,-1," << event << ',' << note << '\n';
    log_.flush();
  }

  void writeEpisodeLog(const Frame& f, const Episode& E) {
    if (!openLog()) return;
    log_.precision(9);
    for (std::size_t b = 0; b < E.branches.size(); ++b)
      for (std::size_t k = 0; k < E.members.size(); ++k) {
        const Branch& br = E.branches[b];
        const int j = (k < br.last_j.size()) ? br.last_j[k] : -1;
        log_ << f.stamp << ',' << E.id << ',' << b << ',' << br.w << ',' << E.members[k] << ','
             << (j >= 0 ? f.det(j).id : -1) << ",row,\n";
      }
    log_.flush();
  }

  TrackStoreParams p_;
  TrackVec tracks_;
  std::vector<Episode> episodes_;
  FrameStats stats_;
  bool have_stamp_ = false;
  double last_stamp_ = 0.0;
  Eigen::Vector3d cam_pos_ = Eigen::Vector3d::Zero();      // camera pose of the current frame (setCameraPose)
  Eigen::Matrix3d cam_rot_ = Eigen::Matrix3d::Identity();
  bool have_cam_ = false;
  int next_id_ = 0;
  int next_episode_id_ = 0;
  std::deque<FrameRecord> records_;
  std::map<std::pair<double, int>, AppEntry> app_emb_;
  std::vector<AppearanceQuery> queries_;
  int app_invalid_ = 0;
  std::ofstream log_;
};

}  // namespace scot
