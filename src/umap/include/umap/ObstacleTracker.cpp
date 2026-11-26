/**
 * @file ObstacleTracker.cpp
 * @brief Implementation of the ObstacleTracker class for tracking obstacles using a Kalman Filter.
 *
 * Constant-velocity model, state [x, y, z, vx, vy, vz], position measurements.
 * Process noise is the discretised continuous white-noise-acceleration model
 * (Bar-Shalom, Li & Kirubarajan 2001), so Q scales with the time step. The
 * measurement covariance R is supplied per measurement. The KF state carries
 * its own time (`state_time_`); every predict path propagates by the time
 * elapsed since the state, never by the time since the last observation.
 *
 * Namespace:
 * - onboardDetector
 */

#include "ObstacleTracker.h"
#include <ros/ros.h>
#include <cmath>
#include <algorithm>

namespace onboardDetector {

ObstacleTracker::ObstacleTracker(double q_xy, double q_z, const Eigen::Matrix3d& G)
    : initialized(false), lastUpdateTime(0.0), state_time_(0.0), q_xy_(q_xy), q_z_(q_z), G_(G),
      track_id(0), update_count(0), was_dimension_expanded(false) {}

Eigen::MatrixXd ObstacleTracker::makeA(double dt) {
    Eigen::MatrixXd A = Eigen::MatrixXd::Identity(6, 6);
    A.block(0, 3, 3, 3) = Eigen::MatrixXd::Identity(3, 3) * dt;
    return A;
}

Eigen::MatrixXd ObstacleTracker::makeQ(double dt, double q_xy, double q_z) {
    Eigen::MatrixXd Q = Eigen::MatrixXd::Zero(6, 6);
    const double q[3] = {q_xy, q_xy, q_z};
    const double dt2 = dt * dt, dt3 = dt2 * dt;
    for (int a = 0; a < 3; ++a) {
        Q(a, a)         = q[a] * dt3 / 3.0;
        Q(a, a + 3)     = q[a] * dt2 / 2.0;
        Q(a + 3, a)     = q[a] * dt2 / 2.0;
        Q(a + 3, a + 3) = q[a] * dt;
    }
    return Q;
}

Eigen::MatrixXd ObstacleTracker::makeQRot(double dt, double q_xy, double q_z, const Eigen::Matrix3d& G) {
    Eigen::MatrixXd Gb = Eigen::MatrixXd::Zero(6, 6);
    Gb.block(0, 0, 3, 3) = G;
    Gb.block(3, 3, 3, 3) = G;
    return Gb * makeQ(dt, q_xy, q_z) * Gb.transpose();
}

bool ObstacleTracker::nis(const Eigen::Vector3d& nu, const Eigen::Matrix3d& S, double& d2, double& logdetS) {
    Eigen::LLT<Eigen::Matrix3d> llt(S);
    if (llt.info() != Eigen::Success) return false;
    const Eigen::Matrix3d L = llt.matrixL();
    d2 = L.triangularView<Eigen::Lower>().solve(nu).squaredNorm(); // nu' S^-1 nu = |L^-1 nu|^2
    logdetS = 2.0 * (std::log(L(0, 0)) + std::log(L(1, 1)) + std::log(L(2, 2)));
    return true;
}

void ObstacleTracker::initializeKalmanFilter(const Eigen::Matrix3d& R0) {
    const int state_size = 6;  // [x, y, z, vx, vy, vz]
    const int meas_size = 3;   // [x, y, z]

    Eigen::MatrixXd states = Eigen::MatrixXd::Zero(state_size, 1);
    Eigen::MatrixXd A = Eigen::MatrixXd::Identity(state_size, state_size); // set per step
    Eigen::MatrixXd H = Eigen::MatrixXd::Zero(meas_size, state_size);
    H.block(0, 0, 3, 3) = Eigen::MatrixXd::Identity(3, 3);
    Eigen::MatrixXd Q = Eigen::MatrixXd::Zero(state_size, state_size);    // set per step

    // Initial covariance: position block = the first measurement's R, velocity unknown (1 m/s).
    Eigen::MatrixXd P = Eigen::MatrixXd::Identity(state_size, state_size) * 1.0;
    if (!umap::legacy::flags().R) P.block(0, 0, 3, 3) = R0; // legacy/R: P0 = 1.0 I as in v1

    // Input matrix (not used in this implementation)
    Eigen::MatrixXd B = Eigen::MatrixXd::Zero(state_size, 1);

    kf.setup(states, A, B, H, P, Q);
}

void ObstacleTracker::init(const Eigen::Vector3d& initial_pos, const Eigen::Vector3d& bounding_box_size, double timestamp,
        const int newtracker_id, const std::string& uuid, const Eigen::Matrix3d& R0) {
    initializeKalmanFilter(R0);

    kf.setState(0, initial_pos.x());
    kf.setState(1, initial_pos.y());
    kf.setState(2, initial_pos.z());

    track_id = newtracker_id; // Set the ID for the new tracker
    track_uuid = uuid; // Set the UUID for the new tracker

    lastUpdateTime = timestamp;
    state_time_ = timestamp;
    box_dimensions = bounding_box_size; // initialize bounding box size
    original_box_dimensions = bounding_box_size; // store original dimensions
    history_pos.push_back(initial_pos); // Store position history
    last_post_pos = initial_pos;
    // Intentionally do NOT push a zero-velocity sample here. The first
    // entry in history_vel must come from a real update() so that
    // downstream SUSTAINED_VELOCITY checks see only observed velocities.
    isDynamic = true; // Initialize as dynamic
    was_dimension_expanded = false; // Initialize dimension expansion flag
    initialized = true;
    update_count = 1; // count init as the first observation
}

void ObstacleTracker::initWithFeature(const Eigen::Vector3d& initial_pos, const Eigen::Vector3d& bounding_box_size, const std::vector<float> feature, double timestamp, const int newtracker_id, const Eigen::Matrix3d& R0) {
    initializeKalmanFilter(R0);

    kf.setState(0, initial_pos.x());
    kf.setState(1, initial_pos.y());
    kf.setState(2, initial_pos.z());

    track_id = newtracker_id; // Set the ID for the new tracker

    obcstacleClipFeatures = feature; // initialize clip feature
    box_dimensions = bounding_box_size; // initialize bounding box size
    original_box_dimensions = bounding_box_size; // store original dimensions
    lastUpdateTime = timestamp;
    state_time_ = timestamp;
    history_pos.push_back(initial_pos); // Store position history
    last_post_pos = initial_pos;
    // See note in init() above; keep history_vel empty until first update().
    isDynamic = true; // Initialize as dynamic
    was_dimension_expanded = false; // Initialize dimension expansion flag
    initialized = true;
    update_count = 1; // Initialize update count
}

void ObstacleTracker::predictTo(double t) {
    if (!initialized) return;
    const double dt = t - state_time_;
    if (dt <= 1e-9) return; // state already at t: propagating again would extrapolate twice
    propagate(dt);
    state_time_ = t;
}

Eigen::MatrixXd ObstacleTracker::processNoise(double dt) const {
    if (umap::legacy::flags().Q) return Eigen::MatrixXd::Identity(6, 6) * 0.01; // v1: fixed, not scaled by dt
    return makeQRot(dt, q_xy_, q_z_, G_);
}

Eigen::Matrix3d ObstacleTracker::effectiveR(const Eigen::Matrix3d& R) {
    if (umap::legacy::flags().R) return Eigen::Matrix3d::Identity() * 0.1; // v1
    return R;
}

void ObstacleTracker::propagate(double dt) {
    kf.setA(makeA(dt));
    kf.setQ(processNoise(dt));
    Eigen::MatrixXd u = Eigen::MatrixXd::Zero(1, 1); // No control input
    kf.predict(u);
}

double ObstacleTracker::legacyDtFrom(double t) {
    const double actual_dt = t - lastUpdateTime;
    if (actual_dt > 0.0 && actual_dt < 1.0) legacy_dt_ = actual_dt;
    else if (actual_dt <= 0.0) legacy_dt_ = 0.033;
    else legacy_dt_ = actual_dt; // large gap: real interval
    return legacy_dt_;
}

bool ObstacleTracker::innovationAt(const Eigen::Vector3d& z, const Eigen::Matrix3d& R, double t,
                                   Eigen::Vector3d& nu, Eigen::Matrix3d& S) const {
    if (!initialized) return false;
    kalman_filter tmp = kf;
    const double dt = t - state_time_;
    if (dt > 1e-9) {
        tmp.setA(makeA(dt));
        tmp.setQ(processNoise(dt));
        tmp.predict(Eigen::MatrixXd::Zero(1, 1));
    }
    Eigen::MatrixXd zm(3, 1), nu_m, S_m;
    zm << z.x(), z.y(), z.z();
    tmp.innovation(zm, effectiveR(R), nu_m, S_m);
    nu = nu_m.col(0);
    S = S_m;
    return true;
}

void ObstacleTracker::filterUpdate(const Eigen::Vector3d& measurement, const Eigen::Matrix3d& R_in, double timestamp) {
    const auto& L = umap::legacy::flags();
    const Eigen::Matrix3d R = effectiveR(R_in);

    if (L.dt) {
        // v1: dt from the last real observation, velocity warm start from the last observed position
        const double dt = legacyDtFrom(timestamp);
        if (history_vel.empty() && !history_pos.empty() && dt > 1e-6 && !vel_init_external_) {
            Eigen::Vector3d v_seed = (measurement - history_pos.back()) / dt;
            const double v_max = 5.0;
            if (v_seed.norm() > v_max) v_seed = v_seed.normalized() * v_max;
            kf.setState(3, v_seed.x());
            kf.setState(4, v_seed.y());
            kf.setState(5, v_seed.z());
        }
        propagate(dt);
        state_time_ = timestamp;
    } else {
        // KF velocity warm-start: on the very first update after init(), seed the
        // KF velocity state from the finite difference between the state position
        // and the measurement. Without this, KF velocity converges only after
        // several frames because H observes position only.
        const double dt_seed = timestamp - state_time_;
        if (history_vel.empty() && dt_seed > 1e-6 && !vel_init_external_) {
            Eigen::Vector3d p(kf.output(0), kf.output(1), kf.output(2));
            Eigen::Vector3d v_seed = (measurement - p) / dt_seed;
            // Clamp to a reasonable velocity bound to guard against bad dt /
            // outlier detections (typical pedestrians / robots well under 5 m/s).
            const double v_max = 5.0;
            if (v_seed.norm() > v_max) v_seed = v_seed.normalized() * v_max;
            kf.setState(3, v_seed.x());
            kf.setState(4, v_seed.y());
            kf.setState(5, v_seed.z());
        }
        predictTo(timestamp);
    }

    Eigen::MatrixXd z(3, 1); // Measurement vector
    z << measurement.x(), measurement.y(), measurement.z();

    // Innovation statistics before the update (consistency monitoring); computed in every mode
    // from the filter as it actually runs (legacy R / Q / dt included).
    Eigen::MatrixXd nu_m, S_m;
    kf.innovation(z, R, nu_m, S_m);
    last_stat_ = UpdateStat();
    last_stat_.t_since_update = timestamp - lastUpdateTime;
    last_stat_.nu = nu_m.col(0);
    last_stat_.valid = nis(last_stat_.nu, S_m, last_stat_.d2, last_stat_.logdetS);

    kf.update(z, R, !L.update);
}

void ObstacleTracker::recordObservation(const Eigen::Vector3d& measurement, double timestamp, int history_size) {
    lastUpdateTime = timestamp;
    last_post_pos << kf.output(0), kf.output(1), kf.output(2);

    // Store position history
    history_pos.push_back(measurement);
    if (history_pos.size() > history_size) {
        history_pos.erase(history_pos.begin()); // Keep only the last history_size measurements
    }

    // Extract velocity and store it in history_vel
    Eigen::Vector3d velocity(kf.output(3), kf.output(4), kf.output(5));
    history_vel.push_back(velocity);
    if (history_vel.size() > history_size) {
        history_vel.erase(history_vel.begin()); // Keep only the last history_size velocities
    }
}

void ObstacleTracker::measurementUpdate(const Eigen::Vector3d& measurement, const Eigen::Matrix3d& R, double timestamp, int history_size) {
    filterUpdate(measurement, R, timestamp);
    recordObservation(measurement, timestamp, history_size);
}

/// @brief Update the Kalman Filter with a new measurement
void ObstacleTracker::update(const Eigen::Vector3d& measurement, const Eigen::Vector3d& dimensions, const Eigen::Matrix3d& R, double timestamp, int history_size) {
    if (!initialized) return;

    measurementUpdate(measurement, R, timestamp, history_size);

    box_dimensions << dimensions.x(), dimensions.y(), dimensions.z(); // width, height, thickness
    update_count++;
}

/// @brief Update the Kalman Filter with a new measurement and replace the stored feature
void ObstacleTracker::updateWithFeature(const Eigen::Vector3d& measurement, const Eigen::Vector3d& dimensions, const Eigen::Matrix3d& R, const std::vector<float> feature, double timestamp, int history_size) {
    if (!initialized) return;

    if (umap::legacy::flags().placeholder) {
        // v1: the filter is updated, then a shorter feature returns before any bookkeeping
        // (lastUpdateTime, histories, box dimensions, update_count are NOT updated).
        filterUpdate(measurement, R, timestamp);
        if (feature.size() < obcstacleClipFeatures.size()) {
            ROS_ERROR("[Tracker %d] feature too short, skip update to avoid OOB", track_id);
            return;
        }
        for (size_t i = 0; i < obcstacleClipFeatures.size(); ++i) obcstacleClipFeatures[i] = feature[i];
        recordObservation(measurement, timestamp, history_size);
    } else {
        // K3: a real detection always updates the filter, whatever its descriptor.
        measurementUpdate(measurement, R, timestamp, history_size);

        // Replace the stored descriptor by the newest one. A shorter vector is the
        // aggregator's placeholder for a missing feature ([1,1,1]); keep the old
        // descriptor then. A track born with a placeholder adopts the first real one.
        if (!feature.empty() && feature.size() >= obcstacleClipFeatures.size()) {
            obcstacleClipFeatures = feature;
        } else {
            ROS_WARN("[Tracker %d] candidate feature size %zu < stored %zu (placeholder); KF updated, descriptor kept",
                     track_id, feature.size(), obcstacleClipFeatures.size());
        }
    }

    box_dimensions << dimensions.x(), dimensions.y(), dimensions.z(); // width, height, thickness
    original_box_dimensions = box_dimensions; // update original dimensions when observing

    update_count++;
}

bool ObstacleTracker::velocityUpdate(const Eigen::Vector3d& v, const Eigen::Matrix3d& Rv, double& d2, double& logdetS) {
    if (!initialized) return false;
    Eigen::MatrixXd H = Eigen::MatrixXd::Zero(3, 6);
    H.block(0, 3, 3, 3) = Eigen::MatrixXd::Identity(3, 3);
    Eigen::MatrixXd z(3, 1);
    z << v.x(), v.y(), v.z();
    Eigen::MatrixXd nu_m, S_m;
    kf.innovationH(H, z, Rv, nu_m, S_m);
    if (!nis(nu_m.col(0), S_m, d2, logdetS)) return false;
    kf.updateH(H, z, Rv, !umap::legacy::flags().update);
    return true;
}

bool ObstacleTracker::initVelocity(const Eigen::Vector3d& v, const Eigen::Matrix3d& Pvv) {
    if (!initialized || !v.allFinite() || !Pvv.allFinite()) return false;
    kf.setState(3, v.x());
    kf.setState(4, v.y());
    kf.setState(5, v.z());
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) kf.setCovariance(3 + r, 3 + c, Pvv(r, c));
    vel_init_external_ = true;
    return true;
}

void ObstacleTracker::relinkTo(const Eigen::Vector3d& measurement, const Eigen::Vector3d& dimensions, const Eigen::Matrix3d& R, double timestamp,
                               double min_vel_var, int history_size) {
    if (!initialized) return;
    predictTo(timestamp);
    state_time_ = timestamp;
    const Eigen::Matrix3d Re = effectiveR(R);
    for (int i = 0; i < 3; ++i) kf.setState(i, measurement[i]);
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) {
            kf.setCovariance(r, 3 + c, 0.0);
            kf.setCovariance(3 + c, r, 0.0);
            kf.setCovariance(r, c, Re(r, c));
        }
    for (int i = 3; i < 6; ++i) kf.setCovariance(i, i, std::max(kf.covariance(i, i), min_vel_var));
    recordObservation(measurement, timestamp, history_size);
    box_dimensions << dimensions.x(), dimensions.y(), dimensions.z();
    original_box_dimensions = box_dimensions;
    was_dimension_expanded = false;
    update_count++;
}

void ObstacleTracker::snapshotPosterior() {
    for (int i = 0; i < 6; ++i) {
        rm_post_x(i) = kf.output(i);
        for (int j = 0; j < 6; ++j) rm_post_P(i, j) = kf.covariance(i, j);
    }
    rm_post_t = state_time_;
}

void ObstacleTracker::resetVelocity(double vel_var) {
    if (!initialized) return;
    for (int i = 3; i < 6; ++i) {
        kf.setState(i, 0.0);
        for (int j = 0; j < 6; ++j) { kf.setCovariance(i, j, 0.0); kf.setCovariance(j, i, 0.0); }
        kf.setCovariance(i, i, vel_var);
    }
}

void ObstacleTracker::predictOnly(double current_time) {
    // Note: lastUpdateTime is intentionally not changed here; it reflects last observation time.
    // History arrays are not updated for prediction-only steps to keep them as observation history.
    if (umap::legacy::flags().dt) {
        if (!initialized) return;
        propagate(legacyDtFrom(current_time)); // v1: recompute dt from lastUpdateTime
        state_time_ = current_time;
        return;
    }
    predictTo(current_time);
}

void ObstacleTracker::predictOnlyWithDimensionExpansion(double current_time, double expansion_rate) {
    if (!initialized) return;

    if (umap::legacy::flags().dt) {
        propagate(legacy_dt_); // v1: stale member dt, not recomputed
        state_time_ = current_time;
    } else {
        predictTo(current_time);
    }

    // Calculate time since last observation
    double time_since_update = current_time - lastUpdateTime;

    // Expand bounding box dimensions based on time elapsed
    if (time_since_update > 0.0) {
        // Linear expansion: new_dimension = original + expansion_rate * time_elapsed
        Eigen::Vector3d expansion = original_box_dimensions * expansion_rate * time_since_update;
        box_dimensions = original_box_dimensions + expansion;

        // Ensure minimum dimensions (prevent negative or zero dimensions)
        box_dimensions = box_dimensions.cwiseMax(original_box_dimensions);

        // Optional: Set maximum expansion limit (e.g., 3x original size)
        Eigen::Vector3d max_dimensions = original_box_dimensions * 3.0;
        box_dimensions = box_dimensions.cwiseMin(max_dimensions);
    }

    // Note: lastUpdateTime is intentionally not changed here; it reflects last observation time.
    // History arrays are not updated for prediction-only steps to keep them as observation history.
}


Obstacle ObstacleTracker::getState() const {
    /// @brief Get the current state of the obstacle, represented in onboardDetector::Obstacle

    Obstacle obstacle;
    obstacle.id = track_id;

    // Extract position
    obstacle.position = Eigen::Vector3d(
        kf.output(0),
        kf.output(1),
        kf.output(2)
    );

    // Extract velocity
    obstacle.velocity = Eigen::Vector3d(
        kf.output(3),
        kf.output(4),
        kf.output(5)
    );

    obstacle.dimensions = box_dimensions; // Dimensions of the 3D box (width, height, thickness)
    obstacle.history_pos = history_pos; // vector<Eigen::Vector3d>
    return obstacle;
}

}  // namespace onboardDetector
