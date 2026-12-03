/// @file rematch_pool.h
/// @brief Pure logic of the re-match interface (rematch/enable): lost-track pools with expiry, the reach-disk gate, the thresholded Munkres assignment
/// over feasible (candidate, target) pairs, the EMA update of the appearance feature, the clean-box test and the coarse-id -> fine-id link map.
/// Header-only, no ROS and no Eigen, so it is unit-tested without a catkin build (test/rematch_test.cpp). See .planning/2026-11-26-rematch/plan.md section 2.
#pragma once

#include <munkres/munkres.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <map>
#include <utility>
#include <vector>

namespace umap {
namespace rematch {

/// DINOv2-S CLS descriptor length. A feature of any other length is the aggregator's placeholder ([1,1,1]) and cannot be compared.
constexpr size_t kFeatDim = 384;

/// Parameters (rosparam `rematch/...`); every default is "off / frozen behaviour".
struct Params {
    bool enable = false;
    double T_lost = 5.0;       ///< s a lost track stays in a pool
    double v_max = 2.0;        ///< m/s reach bound
    double margin = 0.5;       ///< m added to the reach radius
    double probation_s = 1.0;  ///< s after birth an unlatched coarse track may be a probation entry
    double q_xy = 0.22;        ///< m^2/s^3, white-noise-acceleration intensity of the relink prediction (LLR1; DEV MLE 2026-11-27)
    double log_prior_odds = 0.0;  ///< log prior odds that an in-reach candidate is the target; accept iff LLR + log_prior_odds >= 0 (Bayes decision). 0 = frozen behaviour (2026-12-03)
    double ema_alpha = 0.9;    ///< weight on the stored feature
    double border_px = 2.0;    ///< a box closer than this to the image border is not clean
    int image_w = 0, image_h = 0;  ///< 0 = every box is clean
};

// ---------------------------------------------------------------------------------------------------------------- reach disk

/// Radius a pedestrian last seen `gap` seconds ago can have covered.
inline double reachRadius(double gap, double v_max, double margin) { return v_max * std::max(gap, 0.0) + margin; }

inline double distXY(double ax, double ay, double bx, double by) { return std::hypot(ax - bx, ay - by); }

/// Reach gate: ||p - p_last||_xy <= v_max * gap + margin (the boundary is inside).
inline bool inReach(double px, double py, double lx, double ly, double gap, double v_max, double margin) {
    return distXY(px, py, lx, ly) <= reachRadius(gap, v_max, margin);
}

// ---------------------------------------------------------------------------------------------------------------- kinematic LLR (LLR1)

/// Target posterior at its last update, xy blocks only. Ppp, Pvv, R are symmetric 2x2 as {xx, xy, yy}; Ppv is cov(pos_i, vel_j) row-major {xx, xy, yx, yy}.
struct Post2 {
    double px = 0, py = 0, vx = 0, vy = 0;
    double Ppp[3] = {0, 0, 0}, Ppv[4] = {0, 0, 0, 0}, Pvv[3] = {0, 0, 0};
};

struct Kin {
    bool ok = false;
    double d2 = 0, logdet = 0, llr = 0;
};

/// LLR of "the candidate (cx, cy) is this target" against "it is someone else / a new person", kinematic part.
/// H1: c ~ N(p + v g, Sigma), Sigma = Ppp + g (Ppv + Ppv') + g^2 Pvv + (q g^3 / 3) I + R (constant velocity, white-noise acceleration of intensity q).
/// H0: c uniform over the reach disk of radius r = v_max g + margin (density 1 / (pi r^2)).
/// llr = -d2 / 2 - log((2 pi)^2 |Sigma|) / 2 + log(pi r^2). A velocity faster than v_max is not physical (birth transient): v = 0, Pvv = I, Ppv = 0.
/// ok = false if Sigma is not positive definite.
inline Kin kinematicLLR(double cx, double cy, Post2 t, const double R[3], double g, double q, double v_max, double margin) {
    Kin k;
    g = std::max(g, 0.0);
    if (std::hypot(t.vx, t.vy) > v_max) {
        t.vx = t.vy = 0.0;
        t.Pvv[0] = 1.0; t.Pvv[1] = 0.0; t.Pvv[2] = 1.0;
        for (double& e : t.Ppv) e = 0.0;
    }
    const double qg = q * g * g * g / 3.0;
    const double a = t.Ppp[0] + 2.0 * g * t.Ppv[0] + g * g * t.Pvv[0] + qg + R[0];
    const double b = t.Ppp[1] + g * (t.Ppv[1] + t.Ppv[2]) + g * g * t.Pvv[1] + R[1];
    const double d = t.Ppp[2] + 2.0 * g * t.Ppv[3] + g * g * t.Pvv[2] + qg + R[2];
    const double det = a * d - b * b;
    if (!(a > 0.0) || !(det > 0.0)) return k;
    const double ex = cx - (t.px + t.vx * g), ey = cy - (t.py + t.vy * g);
    k.d2 = (d * ex * ex - 2.0 * b * ex * ey + a * ey * ey) / det;
    k.logdet = std::log(det);
    const double r = reachRadius(g, v_max, margin);
    k.llr = -0.5 * k.d2 - 0.5 * (2.0 * std::log(2.0 * M_PI) + k.logdet) + std::log(M_PI * r * r);
    k.ok = std::isfinite(k.llr);
    return k;
}

// ---------------------------------------------------------------------------------------------------------------- pool

template <class T>
struct Lost {
    T obj;
    double t_last;  ///< time of the last update of the lost track
    Lost(const T& o, double t) : obj(o), t_last(t) {}
};

/// Pool of recently lost tracks. An entry older than T_lost (now - t_last > T_lost) is dropped by expire().
template <class T>
class LostPool {
public:
    void add(const T& obj, double t_last) { items_.push_back(Lost<T>(obj, t_last)); }
    /// Drop entries with now - t_last > T_lost. Returns the number dropped.
    size_t expire(double now, double T_lost) {
        const size_t n0 = items_.size();
        items_.erase(std::remove_if(items_.begin(), items_.end(), [&](const Lost<T>& e) { return now - e.t_last > T_lost; }), items_.end());
        return n0 - items_.size();
    }
    template <class Pred>
    size_t removeIf(Pred pred) {
        const size_t n0 = items_.size();
        items_.erase(std::remove_if(items_.begin(), items_.end(), [&](const Lost<T>& e) { return pred(e.obj); }), items_.end());
        return n0 - items_.size();
    }
    size_t size() const { return items_.size(); }
    bool empty() const { return items_.empty(); }
    std::vector<Lost<T>>& items() { return items_; }
    const std::vector<Lost<T>>& items() const { return items_; }

private:
    std::vector<Lost<T>> items_;
};

/// Coarse pool entry: the lost latched track's external id and its position at the last update (odom).
struct LostPoint {
    int id;
    double x, y, z;
    LostPoint() : id(-1), x(0.0), y(0.0), z(0.0) {}
    LostPoint(int id_, double x_, double y_, double z_) : id(id_), x(x_), y(y_), z(z_) {}
};

/// True if some pool entry's reach disk contains (x, y) at time `now`.
inline bool anyInReach(const LostPool<LostPoint>& pool, double x, double y, double now, double v_max, double margin) {
    for (const auto& e : pool.items())
        if (inReach(x, y, e.obj.x, e.obj.y, now - e.t_last, v_max, margin)) return true;
    return false;
}

/// Coarse rule: a tracker removed as stale enters the pool only if it was latched (an unlatched track was never dynamic).
template <class Pool>
inline bool poolIfLatched(Pool& pool, bool latched, const LostPoint& p, double t_last) {
    if (!latched) return false;
    pool.add(p, t_last);
    return true;
}

// ---------------------------------------------------------------------------------------------------------------- appearance

inline bool is384(const std::vector<float>& f) { return f.size() == kFeatDim; }

/// Cosine similarity; NaN unless both vectors are 384-d (a placeholder is not comparable) and both norms are non-zero.
inline double cosine(const std::vector<float>& a, const std::vector<float>& b) {
    if (!is384(a) || !is384(b)) return std::numeric_limits<double>::quiet_NaN();
    double d = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < kFeatDim; ++i) {
        d += static_cast<double>(a[i]) * b[i];
        na += static_cast<double>(a[i]) * a[i];
        nb += static_cast<double>(b[i]) * b[i];
    }
    if (na < 1e-12 || nb < 1e-12) return std::numeric_limits<double>::quiet_NaN();
    return d / std::sqrt(na * nb);
}

/// A box is clean if all four edges are at least border_px from the image border; image_w / image_h <= 0 means every box is clean.
inline bool isCleanBox(double x, double y, double w, double h, int image_w, int image_h, double border_px) {
    if (image_w <= 0 || image_h <= 0) return true;
    return x >= border_px && y >= border_px && (x + w) <= image_w - border_px && (y + h) <= image_h - border_px;
}

/// Feature update of a tracker: no 384-d feature yet -> store the new one (if it is 384-d); else, if the new one is 384-d and the box is clean,
/// f <- normalize(alpha f + (1 - alpha) f_new); otherwise keep f. Returns true if f changed.
inline bool emaUpdate(std::vector<float>& f, const std::vector<float>& f_new, bool clean, double alpha) {
    if (!is384(f_new)) return false;
    if (!is384(f)) {
        f = f_new;
        return true;
    }
    if (!clean) return false;
    std::vector<double> m(kFeatDim);
    double n2 = 0.0;
    for (size_t i = 0; i < kFeatDim; ++i) {
        m[i] = alpha * f[i] + (1.0 - alpha) * f_new[i];
        n2 += m[i] * m[i];
    }
    if (n2 < 1e-12) return false;  // opposite unit vectors cancel: no direction, keep the stored one
    const double inv = 1.0 / std::sqrt(n2);
    for (size_t i = 0; i < kFeatDim; ++i) f[i] = static_cast<float>(m[i] * inv);
    return true;
}

// ---------------------------------------------------------------------------------------------------------------- assignment

struct Accepted {
    int cand, target;
    double cos;
    Accepted() : cand(-1), target(-1), cos(0.0) {}
    Accepted(int c, int t, double s) : cand(c), target(t), cos(s) {}
};

/// Thresholded assignment of nC candidates to nT targets. cos and feasible are nC x nT, row-major. A pair is assignable iff feasible, cos finite and
/// cos >= cos_thresh; the cost is (cos_thresh - cos) <= 0 and not assigning costs 0, solved exactly as one square (nC+nT) Munkres problem (the
/// augmentation of rematchNode::association), so the result is the set of assignable pairs of maximum total cos margin; each candidate and each
/// target is used at most once. A pair that is infeasible, or below the threshold, is never returned.
inline std::vector<Accepted> assignThreshold(int nC, int nT, const std::vector<double>& cos, const std::vector<char>& feasible, double cos_thresh) {
    std::vector<Accepted> out;
    if (nC <= 0 || nT <= 0) return out;
    auto ok = [&](int i, int j) {
        const size_t k = static_cast<size_t>(i) * nT + j;
        return feasible[k] && std::isfinite(cos[k]) && cos[k] >= cos_thresh;
    };
    constexpr double kInvalid = 1.0e4;
    const int N = nC + nT;
    std::vector<double> aug(static_cast<size_t>(N) * N, kInvalid);
    auto A = [&](int i, int j) -> double& { return aug[static_cast<size_t>(i) * N + j]; };
    bool any = false;
    for (int i = 0; i < nC; ++i)
        for (int j = 0; j < nT; ++j)
            if (ok(i, j)) {
                A(i, j) = cos_thresh - cos[static_cast<size_t>(i) * nT + j];
                any = true;
            }
    if (!any) return out;
    for (int i = 0; i < nC; ++i) A(i, nT + i) = 0.0;  // candidate i unassigned
    for (int j = 0; j < nT; ++j) A(nC + j, j) = 0.0;  // target j unassigned
    for (int i = 0; i < nT; ++i)
        for (int j = 0; j < nC; ++j) A(nC + i, nT + j) = 0.0;
    const double shift = -std::min(0.0, *std::min_element(aug.begin(), aug.end()));
    Matrix<double> mm(N, N);
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j) mm(i, j) = A(i, j) + shift;
    Munkres<double> mk;
    mk.solve(mm);
    for (int i = 0; i < nC; ++i)
        for (int j = 0; j < nT; ++j)
            if (mm(i, j) == 0 && ok(i, j)) out.push_back(Accepted(i, j, cos[static_cast<size_t>(i) * nT + j]));
    return out;
}

// ---------------------------------------------------------------------------------------------------------------- link map

/// coarse id -> fine id of the accepted re-links. Erased when the fine track dies, or T_lost after it was set.
class LinkMap {
public:
    void set(int coarse_id, int fine_id, double t) { m_[coarse_id] = std::make_pair(fine_id, t); }
    bool has(int coarse_id) const { return m_.count(coarse_id) > 0; }
    int get(int coarse_id) const {
        auto it = m_.find(coarse_id);
        return it == m_.end() ? -1 : it->second.first;
    }
    /// Remove every link that points at `fine_id`. Returns the number removed.
    size_t eraseFine(int fine_id) {
        size_t n = 0;
        for (auto it = m_.begin(); it != m_.end();) {
            if (it->second.first == fine_id) {
                it = m_.erase(it);
                ++n;
            } else {
                ++it;
            }
        }
        return n;
    }
    size_t expire(double now, double T_lost) {
        size_t n = 0;
        for (auto it = m_.begin(); it != m_.end();) {
            if (now - it->second.second > T_lost) {
                it = m_.erase(it);
                ++n;
            } else {
                ++it;
            }
        }
        return n;
    }
    size_t size() const { return m_.size(); }

private:
    std::map<int, std::pair<int, double>> m_;
};

}  // namespace rematch
}  // namespace umap
