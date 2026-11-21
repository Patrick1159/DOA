// appearance.h -- appearance evidence helpers of the SCOT v2 tracker (D2).
//
// Per track a gallery embedding g (EMA of L2-normalised embeddings). For a (track, detection)
// pair with embedding e the evidence is the log-likelihood ratio of the cosine similarity
// s = <g, e> under "same person" vs "different person":
//   LLR(s) = log N(s; mu_same, sd_same) - log N(s; mu_diff, sd_diff),   clipped to +-llr_max.
// The two Gaussians are fitted on simulation ground truth in D3 (calibrate_appearance.py); the
// defaults below are placeholders. No embedding / invalid crop = no evidence (LLR 0), never a
// mismatch.
//
// Header-only; depends on Eigen and the STL.
#pragma once

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <vector>

namespace scot {

struct AppearanceParams {
  double mu_same = 0.95;   ///< [-] mean cosine similarity of two crops of the same person
  double sd_same = 0.03;
  double mu_diff = 0.85;   ///< [-] mean cosine similarity of crops of different people
  double sd_diff = 0.05;
  double llr_max = 4.0;    ///< [nats] clip of a single LLR
  double alpha = 0.2;      ///< EMA weight of a new embedding in the gallery
};

/// Why a crop is requested (same values as AppearanceRequest.reason).
enum AppearanceReason { kReasonNewTrack = 0, kReasonAmbiguity = 1, kReasonRefresh = 2 };

/// One crop request produced by TrackStore::process (the node turns these into the message).
struct AppearanceQuery {
  double stamp = 0.0;      ///< stamp of the frame (= of the RGB image)
  int det_id = -1;
  int box_x = 0, box_y = 0, box_w = 0, box_h = 0;  ///< [px]
  double depth_min = 0.0, depth_max = 100.0;       ///< [m] foreground range for masking
  int reason = kReasonNewTrack;
};

inline double gaussianLogPdf(double x, double mu, double sd) {
  const double s = std::max(sd, 1e-6);
  const double z = (x - mu) / s;
  return -0.5 * z * z - std::log(s) - 0.5 * std::log(2.0 * M_PI);
}

inline double appearanceLlr(double s, const AppearanceParams& p) {
  const double l = gaussianLogPdf(s, p.mu_same, p.sd_same) - gaussianLogPdf(s, p.mu_diff, p.sd_diff);
  return std::max(-p.llr_max, std::min(p.llr_max, l));
}

/// L2-normalise in place; false (and untouched) if the vector is empty, non-finite or ~zero.
inline bool normalizeEmbedding(Eigen::VectorXf& e) {
  if (e.size() == 0 || !e.allFinite()) return false;
  const float n = e.norm();
  if (!(n > 1e-6f)) return false;
  e /= n;
  return true;
}

/// Cosine similarity of two L2-normalised embeddings (0 if the sizes differ).
inline double cosineSimilarity(const Eigen::VectorXf& a, const Eigen::VectorXf& b) {
  if (a.size() == 0 || a.size() != b.size()) return 0.0;
  return static_cast<double>(a.dot(b));
}

/// Gallery EMA step: g <- normalise((1 - alpha) g + alpha e); an empty gallery takes e.
inline void galleryUpdate(Eigen::VectorXf& g, const Eigen::VectorXf& e, double alpha) {
  if (g.size() != e.size()) {
    g = e;
    return;
  }
  g = static_cast<float>(1.0 - alpha) * g + static_cast<float>(alpha) * e;
  normalizeEmbedding(g);
}

}  // namespace scot
