// K-best linear assignment (Murty's algorithm) for multi-hypothesis data
// association. Header-only, C++14, no Eigen, no external dependencies.
// Matrices are row-major std::vector<double>; kForbidden (+inf) marks gated
// or disallowed entries.
#ifndef UMAP_SCOT_KBEST_ASSIGNMENT_H
#define UMAP_SCOT_KBEST_ASSIGNMENT_H

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <queue>
#include <utility>
#include <vector>

namespace scot {

/// Marks a disallowed (gated) assignment.
constexpr double kForbidden = std::numeric_limits<double>::infinity();

/// Dense row-major cost matrix. Rows are tracks, columns are options
/// (detections, miss slots, ...). Solvers require rows <= cols.
struct CostMatrix {
  int rows;
  int cols;
  std::vector<double> c;  // size rows*cols, row-major

  CostMatrix() : rows(0), cols(0), c() {}
  CostMatrix(int r, int cc, double fill = 0.0)
      : rows(r), cols(cc),
        c(static_cast<std::size_t>(r > 0 ? r : 0) * static_cast<std::size_t>(cc > 0 ? cc : 0), fill) {}

  double operator()(int i, int j) const {
    return c[static_cast<std::size_t>(i) * static_cast<std::size_t>(cols) + static_cast<std::size_t>(j)];
  }
  double& operator()(int i, int j) {
    return c[static_cast<std::size_t>(i) * static_cast<std::size_t>(cols) + static_cast<std::size_t>(j)];
  }
};

/// One feasible assignment: row_to_col[i] is the column chosen by row i;
/// cost is the sum of the chosen entries (same units as the matrix).
struct Assignment {
  std::vector<int> row_to_col;
  double cost = 0.0;
};

/// Min-cost assignment of every row to a distinct column (rows <= cols),
/// Hungarian algorithm with potentials (shortest augmenting paths),
/// O(rows^2 * cols). Entries equal to kForbidden are not allowed.
/// Returns false if infeasible, if rows > cols, if the size of C.c is
/// inconsistent, or if any entry is NaN or -inf (never hangs). Internally
/// forbidden entries get a large finite sentinel so no inf enters the
/// potentials; infeasibility is detected by inspecting the chosen entries.
/// 0 rows is feasible with an empty assignment of cost 0.
inline bool solveAssignment(const CostMatrix& C, Assignment& out) {
  const int n = C.rows, m = C.cols;
  if (n < 0 || m < 0 || n > m) return false;
  if (C.c.size() != static_cast<std::size_t>(n) * static_cast<std::size_t>(m)) return false;
  double maxabs = 0.0;
  for (double v : C.c) {
    if (std::isnan(v) || v == -kForbidden) return false;
    if (v != kForbidden) maxabs = std::max(maxabs, std::fabs(v));
  }
  out.row_to_col.assign(static_cast<std::size_t>(n), -1);
  out.cost = 0.0;
  if (n == 0) return true;

  // Any solution that uses a forbidden entry costs more than any feasible one.
  const double big = 2.0 * (n + 1) * (maxabs + 1.0);
  auto a = [&](int i, int j) {  // 1-based accessor
    const double v = C(i - 1, j - 1);
    return v == kForbidden ? big : v;
  };

  const double inf = std::numeric_limits<double>::infinity();
  std::vector<double> u(static_cast<std::size_t>(n) + 1, 0.0), v(static_cast<std::size_t>(m) + 1, 0.0);
  std::vector<int> p(static_cast<std::size_t>(m) + 1, 0), way(static_cast<std::size_t>(m) + 1, 0);
  std::vector<double> minv;
  std::vector<char> used;
  for (int i = 1; i <= n; ++i) {
    p[0] = i;
    int j0 = 0;
    minv.assign(static_cast<std::size_t>(m) + 1, inf);
    used.assign(static_cast<std::size_t>(m) + 1, 0);
    do {
      used[static_cast<std::size_t>(j0)] = 1;
      const int i0 = p[static_cast<std::size_t>(j0)];
      double delta = inf;
      int j1 = 0;
      for (int j = 1; j <= m; ++j) {
        if (used[static_cast<std::size_t>(j)]) continue;
        const double cur = a(i0, j) - u[static_cast<std::size_t>(i0)] - v[static_cast<std::size_t>(j)];
        if (cur < minv[static_cast<std::size_t>(j)]) {
          minv[static_cast<std::size_t>(j)] = cur;
          way[static_cast<std::size_t>(j)] = j0;
        }
        if (minv[static_cast<std::size_t>(j)] < delta) {
          delta = minv[static_cast<std::size_t>(j)];
          j1 = j;
        }
      }
      if (j1 == 0) return false;  // cannot happen for finite input; safety net
      for (int j = 0; j <= m; ++j) {
        if (used[static_cast<std::size_t>(j)]) {
          u[static_cast<std::size_t>(p[static_cast<std::size_t>(j)])] += delta;
          v[static_cast<std::size_t>(j)] -= delta;
        } else {
          minv[static_cast<std::size_t>(j)] -= delta;
        }
      }
      j0 = j1;
    } while (p[static_cast<std::size_t>(j0)] != 0);
    do {
      const int j1 = way[static_cast<std::size_t>(j0)];
      p[static_cast<std::size_t>(j0)] = p[static_cast<std::size_t>(j1)];
      j0 = j1;
    } while (j0 != 0);
  }
  for (int j = 1; j <= m; ++j)
    if (p[static_cast<std::size_t>(j)] != 0) out.row_to_col[static_cast<std::size_t>(p[static_cast<std::size_t>(j)] - 1)] = j - 1;

  double cost = 0.0;
  for (int i = 0; i < n; ++i) {
    const double e = C(i, out.row_to_col[static_cast<std::size_t>(i)]);
    if (e == kForbidden) {
      out.row_to_col.clear();
      out.cost = 0.0;
      return false;
    }
    cost += e;
  }
  out.cost = cost;
  return true;
}

namespace detail {
struct MurtyNode {
  CostMatrix M;
  Assignment sol;
  std::size_t seq;
};
struct MurtyNodeWorse {  // priority_queue top = lowest cost, earliest seq
  bool operator()(const MurtyNode& a, const MurtyNode& b) const {
    if (a.sol.cost != b.sol.cost) return a.sol.cost > b.sol.cost;
    return a.seq > b.seq;
  }
};
}  // namespace detail

/// Up to K distinct feasible assignments in nondecreasing cost order
/// (Murty's partitioning; each subproblem is a copy of C with some entries
/// forbidden, a forced pair is encoded by forbidding the rest of its row and
/// column). Cost O(K * rows) calls of solveAssignment, i.e. O(K rows^3 cols).
/// Returns an empty list if K <= 0, the input is invalid (see
/// solveAssignment) or no feasible assignment exists.
inline std::vector<Assignment> kBestAssignments(const CostMatrix& C, int K) {
  std::vector<Assignment> result;
  if (K <= 0) return result;
  Assignment first;
  if (!solveAssignment(C, first)) return result;

  std::priority_queue<detail::MurtyNode, std::vector<detail::MurtyNode>, detail::MurtyNodeWorse> pq;
  std::size_t seq = 0;
  pq.push(detail::MurtyNode{C, first, seq++});

  while (!pq.empty() && static_cast<int>(result.size()) < K) {
    detail::MurtyNode node = pq.top();
    pq.pop();
    result.push_back(node.sol);
    if (static_cast<int>(result.size()) >= K) break;

    const int n = node.M.rows, m = node.M.cols;
    CostMatrix W = node.M;  // accumulates forced pairs of rows < i
    for (int i = 0; i < n; ++i) {
      const int ci = node.sol.row_to_col[static_cast<std::size_t>(i)];
      CostMatrix child = W;
      child(i, ci) = kForbidden;
      Assignment s;
      if (solveAssignment(child, s)) pq.push(detail::MurtyNode{std::move(child), std::move(s), seq++});
      // force (i, ci) in W for the remaining children
      for (int j = 0; j < m; ++j)
        if (j != ci) W(i, j) = kForbidden;
      for (int r = 0; r < n; ++r)
        if (r != i) W(r, ci) = kForbidden;
    }
  }
  return result;
}

/// Standard tracking matrix of size n x (m + n) from the n x m association
/// matrix `assoc`: left block = assoc (kForbidden where gated), right block =
/// diag(miss_cost) with kForbidden off the diagonal, so each track either
/// takes one detection or its own "missed" column (exactly n of the m+n
/// columns are used; unused detection columns are implicitly clutter/new).
///
/// Convention (all costs are dimensionless negative log-likelihoods):
///   assoc(i,j)   = -log( L(det j | track i) / L(det j is clutter/new) ),
///                  the negative log-likelihood ratio of track i generating
///                  detection j versus detection j being clutter/new;
///   miss_cost(i) = -log(1 - P_D * P_G), P_D = detection probability,
///                  P_G = gating probability.
/// Returns an empty (0x0) matrix if miss_cost.size() != assoc.rows.
/// Cost O(n (m + n)).
inline CostMatrix augmentWithMisses(const CostMatrix& assoc, const std::vector<double>& miss_cost) {
  const int n = assoc.rows, m = assoc.cols;
  if (n < 0 || m < 0 || miss_cost.size() != static_cast<std::size_t>(n)) return CostMatrix();
  CostMatrix A(n, m + n, kForbidden);
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < m; ++j) A(i, j) = assoc(i, j);
    A(i, m + i) = miss_cost[static_cast<std::size_t>(i)];
  }
  return A;
}

/// Hypothesis weights w_h = exp(-cost_h) / sum_k exp(-cost_k), computed
/// stably by subtracting the minimum cost. Costs are negative log-likelihoods
/// (dimensionless). Empty input gives empty output; weights sum to 1.
/// Cost O(H).
inline std::vector<double> hypothesisWeights(const std::vector<Assignment>& hyps) {
  std::vector<double> w(hyps.size(), 0.0);
  if (hyps.empty()) return w;
  double mn = hyps[0].cost;
  for (const Assignment& h : hyps) mn = std::min(mn, h.cost);
  double sum = 0.0;
  for (std::size_t k = 0; k < hyps.size(); ++k) {
    w[k] = std::exp(-(hyps[k].cost - mn));
    sum += w[k];
  }
  for (double& x : w) x /= sum;
  return w;
}

/// Gating clusters: connected components over rows (tracks), two rows being
/// connected if they share any non-forbidden column. Each row appears in
/// exactly one cluster; isolated rows form singletons. Clusters are ordered
/// by their smallest row and rows within a cluster are ascending.
/// Cost O(rows * cols * alpha).
inline std::vector<std::vector<int>> gatingClusters(const CostMatrix& assoc) {
  const int n = assoc.rows, m = assoc.cols;
  std::vector<int> parent(static_cast<std::size_t>(n > 0 ? n : 0));
  std::iota(parent.begin(), parent.end(), 0);
  auto find = [&](int x) {
    while (parent[static_cast<std::size_t>(x)] != x) {
      parent[static_cast<std::size_t>(x)] = parent[static_cast<std::size_t>(parent[static_cast<std::size_t>(x)])];
      x = parent[static_cast<std::size_t>(x)];
    }
    return x;
  };
  for (int j = 0; j < m; ++j) {
    int first = -1;
    for (int i = 0; i < n; ++i) {
      if (assoc(i, j) == kForbidden) continue;
      if (first < 0) {
        first = i;
      } else {
        const int a = find(first), b = find(i);
        if (a != b) parent[static_cast<std::size_t>(std::max(a, b))] = std::min(a, b);
      }
    }
  }
  std::vector<std::vector<int>> clusters;
  std::vector<int> cluster_of(static_cast<std::size_t>(n > 0 ? n : 0), -1);
  for (int i = 0; i < n; ++i) {
    const int r = find(i);
    if (cluster_of[static_cast<std::size_t>(r)] < 0) {
      cluster_of[static_cast<std::size_t>(r)] = static_cast<int>(clusters.size());
      clusters.emplace_back();
    }
    clusters[static_cast<std::size_t>(cluster_of[static_cast<std::size_t>(r)])].push_back(i);
  }
  return clusters;
}

}  // namespace scot

#endif  // UMAP_SCOT_KBEST_ASSIGNMENT_H
