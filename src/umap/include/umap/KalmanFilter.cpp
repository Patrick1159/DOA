/*
	FILE: kalman_filter.cpp
	--------------------------------------
	function definition of kalman_filter velocity estimator
*/
#include <umap/KalmanFilter.h>
#include <iostream>
using Eigen::MatrixXd;

namespace onboardDetector{
    kalman_filter::kalman_filter()
    {
        this->is_initialized = false;
    }

    void kalman_filter::setup(const MatrixXd& states, const MatrixXd& A, const MatrixXd& B, const MatrixXd& H, const MatrixXd& P, const MatrixXd& Q)
    {
        this->states = states;
        this->A = A;
        this->B = B;
        this->H = H;
        this->P = P;
        this->Q = Q;
        this->is_initialized = true;
    }

    void kalman_filter::setA(const MatrixXd& A)
    {
        this->A = A;
    }

    void kalman_filter::setQ(const MatrixXd& Q)
    {
        this->Q = Q;
    }

    void kalman_filter::predict(const MatrixXd& u)
    {
        this->states = this->A * this->states + this->B * u;
        this->P = this->A * this->P * this->A.transpose() + this->Q;
    }

    void kalman_filter::innovation(const MatrixXd& z, const MatrixXd& R, MatrixXd& nu, MatrixXd& S) const
    {
        nu = z - this->H * this->states;
        S = this->H * this->P * this->H.transpose() + R;
    }

    void kalman_filter::update(const MatrixXd& z, const MatrixXd& R, bool joseph)
    {
        MatrixXd nu, S;
        this->innovation(z, R, nu, S);
        MatrixXd K = this->P * this->H.transpose() * S.inverse(); // Kalman gain
        this->states = this->states + K * nu;
        MatrixXd IKH = MatrixXd::Identity(this->P.rows(), this->P.cols()) - K * this->H;
        if (joseph) {
            // Joseph form keeps P symmetric positive semi-definite for any gain
            this->P = IKH * this->P * IKH.transpose() + K * R * K.transpose();
        } else {
            this->P = IKH * this->P; // v1: (I - KH) P
        }
    }

    void kalman_filter::innovationH(const MatrixXd& H, const MatrixXd& z, const MatrixXd& R, MatrixXd& nu, MatrixXd& S) const
    {
        nu = z - H * this->states;
        S = H * this->P * H.transpose() + R;
    }

    void kalman_filter::updateH(const MatrixXd& H, const MatrixXd& z, const MatrixXd& R, bool joseph)
    {
        MatrixXd nu, S;
        this->innovationH(H, z, R, nu, S);
        MatrixXd K = this->P * H.transpose() * S.inverse();
        this->states = this->states + K * nu;
        MatrixXd IKH = MatrixXd::Identity(this->P.rows(), this->P.cols()) - K * H;
        if (joseph) {
            this->P = IKH * this->P * IKH.transpose() + K * R * K.transpose();
        } else {
            this->P = IKH * this->P;
        }
    }

    double kalman_filter::output(int state_index) const
    {
        if(this->is_initialized)
        {
            return this->states(state_index, 0);
        }
        else
        {
            return 0;
        }
    }

    void kalman_filter::setState(int state_index, double value)
    {
        if (this->is_initialized && state_index >= 0 && state_index < this->states.rows()) {
            this->states(state_index, 0) = value;
        }
    }

    double kalman_filter::covariance(int i, int j) const
    {
        if (!this->is_initialized) return 0.0;
        if (i < 0 || j < 0) return 0.0;
        if (i >= this->P.rows() || j >= this->P.cols()) return 0.0;
        return this->P(i, j);
    }

    void kalman_filter::setCovariance(int i, int j, double value)
    {
        if (this->is_initialized && i >= 0 && j >= 0 && i < this->P.rows() && j < this->P.cols()) {
            this->P(i, j) = value;
        }
    }

}
