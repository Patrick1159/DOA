/*
	FILE: kalman_filter.h
	--------------------------------------
	header of kalman_filter velocity estimator
*/

#ifndef KALMAN_FILTER_H
#define KALMAN_FILTER_H

#include <Eigen/Dense>

using Eigen::MatrixXd;

namespace onboardDetector{
    class kalman_filter
    {
        private:
        // members
        bool is_initialized;
        MatrixXd states;
        MatrixXd A; // state matrix
        MatrixXd B; // input matrix
        MatrixXd H; // observation matrix
        MatrixXd P; // uncertianty
        MatrixXd Q; // process noise (set per step by the caller: Q depends on dt)

        public:
        // constructor
        kalman_filter();

        // set up the filter
        void setup(const MatrixXd& states,
                   const MatrixXd& A,
                   const MatrixXd& B,
                   const MatrixXd& H,
                   const MatrixXd& P,
                   const MatrixXd& Q);

        // set A and Q (both depend on the time step)
        void setA(const MatrixXd& A);
        void setQ(const MatrixXd& Q);

        // time update with the stored A and Q: x = A x + B u, P = A P A' + Q
        void predict(const MatrixXd& u);

        // measurement update at the current (already predicted) state with a
        // per-measurement noise covariance R. Joseph-form covariance update, or the v1
        // update P = (I - KH) P when joseph is false (legacy/update).
        void update(const MatrixXd& z, const MatrixXd& R, bool joseph = true);

        // Innovation nu = z - H x and S = H P H' + R at the current state.
        // Does not modify the filter.
        void innovation(const MatrixXd& z, const MatrixXd& R, MatrixXd& nu, MatrixXd& S) const;

        // Measurement update / innovation with a per-call observation matrix H (e.g. a velocity-only measurement
        // H = [0 I]) instead of the stored one. Same update forms as update() / innovation().
        void innovationH(const MatrixXd& H, const MatrixXd& z, const MatrixXd& R, MatrixXd& nu, MatrixXd& S) const;
        void updateH(const MatrixXd& H, const MatrixXd& z, const MatrixXd& R, bool joseph = true);

        // read output from the state
        double output(int state_index) const; // Maybe should not be const

        // set a single state component (used for velocity warm-start seeding)
        void setState(int state_index, double value);

        // Read a single covariance element P(i, j). Used by downstream
        // consumers (e.g. MPC) to size obstacle uncertainty inflation.
        // Returns 0.0 when uninitialized or out of bounds (caller treats
        // that as "no covariance info available").
        double covariance(int i, int j) const;

        // set a single covariance element P(i, j) (used to initialise P_vv of a track born with a measured velocity, switch B v2)
        void setCovariance(int i, int j, double value);
    };
}

#endif