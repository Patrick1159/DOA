/// @file: ObstacleTracker.h
/// @brief: Header file for ObstacleTracker.cpp

#ifndef OBSTACLE_TRACKER_H
#define OBSTACLE_TRACKER_H

#include <umap/KalmanFilter.h>
#include <umap/legacy_flags.h>
#include <Eigen/Dense>
#include <deque>
#include <limits>
#include <string>
#include <vector>

namespace onboardDetector {

struct Obstacle {
    int id;
    Eigen::Vector3d position;
    Eigen::Vector3d velocity;
    Eigen::Vector3d dimensions; // Dimensions of the 3D box (length, width, height)
    std::vector<Eigen::Vector3d> history_pos; // Store the history of the obstacle position
    double timestamp;
};

/// Innovation statistics of the last measurement update (computed before the update was applied).
struct UpdateStat {
    bool valid = false;
    double t_since_update = 0.0; // s since the previous real observation
    double d2 = 0.0;             // nu' S^-1 nu
    double logdetS = 0.0;        // ln |S|
    Eigen::Vector3d nu = Eigen::Vector3d::Zero();
};

/// Constant-velocity Kalman tracker, state [x y z vx vy vz].
///
/// Time bookkeeping: `state_time_` is the time the KF state refers to. Every
/// predict path goes through predictTo(t), which propagates by t - state_time_
/// (nothing if the state is already at t). `lastUpdateTime` is a different
/// quantity: the time of the last real observation (lifecycle, warm start).
class ObstacleTracker {
private:
    kalman_filter kf;
    bool initialized;

    double lastUpdateTime; // last time observed, for manage lifecycle
    double state_time_;    // time the KF state refers to
    double q_xy_, q_z_;    // white-noise-acceleration intensities (m^2/s^3), defined in the gravity frame
    Eigen::Matrix3d G_ = Eigen::Matrix3d::Identity(); // rotation R(filter frame <- gravity frame), see makeQRot
    UpdateStat last_stat_;
    bool vel_init_external_ = false; // velocity state set by initVelocity(): no finite-difference warm start at the first update
    double legacy_dt_ = 0.1; // v1 member `dt` (legacy/dt): set by every v1 dt computation, reused by the predict-with-expansion path

    void initializeKalmanFilter(const Eigen::Matrix3d& R0);
    /// Process noise used by every predict: 0.01 I (legacy/Q) or the rotated Q(dt).
    Eigen::MatrixXd processNoise(double dt) const;
    /// A(dt), Q(dt), predict.
    void propagate(double dt);
    /// v1 dt rule from lastUpdateTime (stored in legacy_dt_).
    double legacyDtFrom(double t);
    /// Filter part of a measurement update: predict, velocity warm start, innovation statistics, covariance update.
    void filterUpdate(const Eigen::Vector3d& measurement, const Eigen::Matrix3d& R, double timestamp);
    /// Observation bookkeeping: lastUpdateTime, position and velocity histories.
    void recordObservation(const Eigen::Vector3d& measurement, double timestamp, int history_size);
    /// Shared by update() and updateWithFeature().
    void measurementUpdate(const Eigen::Vector3d& measurement, const Eigen::Matrix3d& R, double timestamp, int history_size);

public:
    /// Measurement covariance actually used: 0.1 I (legacy/R) or the supplied R. (public since LLR1: the relink score uses the same R as the filter)
    static Eigen::Matrix3d effectiveR(const Eigen::Matrix3d& R);
    /// q_xy, q_z: process-noise intensity of the horizontal / vertical axes of the gravity
    /// frame (z up). G: rotation taking gravity-frame vectors into the filter's frame.
    explicit ObstacleTracker(double q_xy = 1.0, double q_z = 0.05,
                             const Eigen::Matrix3d& G = Eigen::Matrix3d::Identity());
    /// Update G (the nodes call this once per frame, from TF, before any predict or innovation).
    void setGravityRotation(const Eigen::Matrix3d& G) { G_ = G; }
    const Eigen::Matrix3d& gravityRotation() const { return G_; }

    /// Process noise of the discretised continuous white-noise-acceleration model,
    /// state order [x y z vx vy vz]; per axis q * [[dt^3/3, dt^2/2],[dt^2/2, dt]].
    static Eigen::MatrixXd makeQ(double dt, double q_xy, double q_z);
    /// Q in the filter's frame: Gb Q_grav(dt) Gb', Gb = blockdiag(G, G) on [pos; vel], Q_grav = makeQ
    /// (z = vertical of the gravity frame). Equals makeQ for G = I.
    static Eigen::MatrixXd makeQRot(double dt, double q_xy, double q_z, const Eigen::Matrix3d& G);
    /// Constant-velocity transition matrix.
    static Eigen::MatrixXd makeA(double dt);
    /// d2 = nu' S^-1 nu and ln|S| (Cholesky). Returns false if S is not positive definite.
    static bool nis(const Eigen::Vector3d& nu, const Eigen::Matrix3d& S, double& d2, double& logdetS);

    /// R0: covariance of the first detection; it becomes the position block of P0.
    void init(const Eigen::Vector3d& initial_pos, const Eigen::Vector3d& bounding_box_size, double timestamp, const int newtracker_id, const std::string& uuid, const Eigen::Matrix3d& R0);
    void initWithFeature(const Eigen::Vector3d& initial_pos, const Eigen::Vector3d& bounding_box_size, const std::vector<float> feature, double timestamp, const int newtracker_id, const Eigen::Matrix3d& R0);
    /// R: covariance of this measurement, in the frame of the state.
    void update(const Eigen::Vector3d& measurement, const Eigen::Vector3d& dimensions, const Eigen::Matrix3d& R, double timestamp, int history_size = 10);
    void updateWithFeature(const Eigen::Vector3d& measurement, const Eigen::Vector3d& dimensions, const Eigen::Matrix3d& R, std::vector<float> feature, double timestamp, int history_size = 10);
    /// Velocity measurement update (switch 1, tracked-point velocity): z = v, H_v = [0_3 I_3], R = Rv (used as given,
    /// not replaced by the legacy 0.1 I). Applied to the current (post-position-update) state without a predict; same
    /// covariance form as the position update (Joseph, or (I-KH)P under legacy/update). d2 = nu' S^-1 nu and logdetS are
    /// computed before the update. Returns false (no update) if the tracker is uninitialised or S is not positive definite.
    bool velocityUpdate(const Eigen::Vector3d& v, const Eigen::Matrix3d& Rv, double& d2, double& logdetS);
    /// Switch B v2 (coarse-stage latch): birth with a measured velocity. Sets the KF velocity state to v and the velocity block of P to Pvv
    /// (the covariance of the measurement that produced v), and suppresses the first-update finite-difference velocity warm start (it would
    /// overwrite v). Call right after initWithFeature / init; refused (false) if the tracker is uninitialised or v / Pvv are not finite.
    bool initVelocity(const Eigen::Vector3d& v, const Eigen::Matrix3d& Pvv);
    /// Re-match interface (rematch/enable only; never called otherwise): a lost track is continued by a new detection. Predicts to `timestamp`, sets the position
    /// state to `measurement` with the (effective) measurement covariance (position-velocity cross terms zeroed), keeps the velocity mean, raises each velocity
    /// variance to at least `min_vel_var` (the birth P0 value), and does the observation bookkeeping (lastUpdateTime = timestamp, histories, box dimensions).
    void resetVelocity(double vel_var);   // re-match: velocity mean 0, velocity covariance vel_var*I, cross terms 0
    void relinkTo(const Eigen::Vector3d& measurement, const Eigen::Vector3d& dimensions, const Eigen::Matrix3d& R, double timestamp,
                  double min_vel_var = 1.0, int history_size = 10);
    bool velInitExternal() const { return vel_init_external_; }
    /// Propagate the KF state to time t (no-op if the state is already at or past t).
    void predictTo(double t);
    /// Predict state when no measurement is available (does not change lastUpdateTime)
    void predictOnly(double current_time);
    /// Predict state with dimension expansion based on time since last update
    void predictOnlyWithDimensionExpansion(double current_time, double expansion_rate = 0.1);
    /// Innovation nu = z - H x and S = H P H' + R of a candidate at time t. The state is
    /// predicted to t on a copy; the tracker is not modified.
    bool innovationAt(const Eigen::Vector3d& z, const Eigen::Matrix3d& R, double t, Eigen::Vector3d& nu, Eigen::Matrix3d& S) const;
    const UpdateStat& getLastUpdateStat() const { return last_stat_; }
    double getStateTime() const { return state_time_; }
    Obstacle getState() const; // Obstacle struct is {id + pos + vel + timestamp}, state of a tracker is the obstacle that represented
    bool isInitialized() const { return initialized; }
    double getLastUpdateTime() const { return lastUpdateTime; }

    // KF state-covariance diagonal elements at the *current* (post-update)
    // step. State indices: 0=x, 1=y, 2=z, 3=vx, 4=vy, 5=vz. Returns 0.0 when
    // the tracker is not yet initialized. Downstream consumers (MPC) use
    // these to grow obstacle uncertainty along the prediction horizon via
    //   sigma(k) = sqrt(sigma_pos^2 + (k*dt)^2 * sigma_vel^2)
    // — a closed-form approximation of the constant-velocity KF P-propagate.
    double getCovariance(int i, int j) const { return kf.covariance(i, j); }

    // Tracker properties
    int track_id;
    std::string track_uuid;

    bool isDynamic;
    bool last_dynamic_inst = false; // instantaneous result of the last isDynamicTracker() call (K6 coarse_tracks log only)
    // Store the history of whether the tracker is dynamic
    std::vector<bool> isDynamicHistory;
    std::vector<Eigen::Vector3d> history_pos; // store the history of the tracker
    std::vector<Eigen::Vector3d> history_vel; // store the history of the tracker
    std::vector<float> obcstacleClipFeatures; // clip feature of obstacle tracker
    Eigen::Vector3d box_dimensions; // Dimensions of the 3D box (width, height, thickness)
    Eigen::Vector3d original_box_dimensions; // Original dimensions when last observed
    int update_count; // Number of updates received
    Eigen::Vector3d last_post_pos = Eigen::Vector3d::Zero(); // position state right after the last observation (birth, update or re-link); written always, read only by the re-match interface
    bool was_dimension_expanded; // Flag to track if tracker was updated with dimension expansion
    float last_confidence = 1.0f; // last observation's confidence (forwarded to TrackerDetail)

    // v1.1 r5 M-of-N confirmation (fine stage, see outlier_gate.h): a tentative track is not published.
    bool tentative = false; // true until M hits within the first N frames
    int conf_frames = 0;    // fine-stage messages since birth (the birth message is frame 1)
    int conf_hits = 0;      // messages in which the track was assigned a measurement (birth counts)

    // Switch B (legacy/dyntest, see dyntest.h): dynamic decision of the fine track. 0 = undecided (birth state), 1 = dynamic.
    int dyn_state = 0;
    // Switch B v2 (legacy/dyntest, coarse stage): latch L1. latched = a ① reading with T = v' Sigma^-1 v > chi2_3(0.99) was received for this coarse
    // track (never reverts). The triggering reading (velocity, covariance, stamp, T) is stored and carried into the fine stage as init_vel.
    bool latched = false;
    double latch_stamp = std::numeric_limits<double>::quiet_NaN();   // stamp of the triggering reading
    double T_trigger = std::numeric_limits<double>::quiet_NaN();
    Eigen::Vector3d trig_v = Eigen::Vector3d::Zero();
    Eigen::Matrix3d trig_cov = Eigen::Matrix3d::Zero();
    // re-match interface (rematch/enable only, LLR1 2026-11-27): KF state and covariance right after the last frame in which this track was updated
    // (position and velocity updates, a birth or a re-link); rm_post_t < 0 = never taken. Written by snapshotPosterior(), read by the relink score.
    Eigen::Matrix<double, 6, 1> rm_post_x = Eigen::Matrix<double, 6, 1>::Zero();
    Eigen::Matrix<double, 6, 6> rm_post_P = Eigen::Matrix<double, 6, 6>::Identity();
    double rm_post_t = -1.0;
    void snapshotPosterior();
    int latch_cause = 0;         // re-match interface: 1 = latched by a /rematch/relink message (rematch/enable only); 0 = by the velocity reading or not latched
    bool trig_init_ok = false;   // trig_v / trig_cov are expressed in the output frame and may be sent as init_vel
    // Stage-2 M-of-N confirmation (dyntest/confirm_m, confirm_n; coarse_latch.h): pass (1) / fail (0) of the last N valid readings, oldest first. Invalid
    // readings are not stored. Unused beyond the latch decision; with M = N = 1 it holds at most the last outcome and changes nothing.
    std::deque<char> conf_hist;
    int birth_vel_src = 0;       // fine stage: 0 = born with KF default velocity (0, P_vv = 1), 1 = born with init_vel
    double dyn_T_last = std::numeric_limits<double>::quiet_NaN(); // T = v' Sigma^-1 v of the last test (NaN: never tested)
};

}  // namespace onboardDetector
#endif
