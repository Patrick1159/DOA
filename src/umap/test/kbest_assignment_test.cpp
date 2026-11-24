// Build: g++ -std=c++14 -O2 -Wall -Wextra -Isrc/umap/include src/umap/test/kbest_assignment_test.cpp -o /tmp/kbest_test && /tmp/kbest_test
#include <umap/scot/kbest_assignment.h>

#include <chrono>
#include <cstdio>
#include <random>
#include <set>

using namespace scot;

static int g_fail = 0;
#define CHECK(cond, ...)                                              \
  do {                                                                \
    if (!(cond)) {                                                    \
      ++g_fail;                                                       \
      std::printf("  check failed (line %d): %s  ", __LINE__, #cond); \
      std::printf(__VA_ARGS__);                                       \
      std::printf("\n");                                              \
    }                                                                 \
  } while (0)

static void enumerate(const CostMatrix& C, int row, std::vector<int>& cur, std::vector<char>& used,
                      double cost, std::vector<double>& costs) {
  if (row == C.rows) { costs.push_back(cost); return; }
  for (int j = 0; j < C.cols; ++j) {
    if (used[static_cast<std::size_t>(j)] || C(row, j) == kForbidden) continue;
    used[static_cast<std::size_t>(j)] = 1;
    cur.push_back(j);
    enumerate(C, row + 1, cur, used, cost + C(row, j), costs);
    cur.pop_back();
    used[static_cast<std::size_t>(j)] = 0;
  }
}

static std::vector<double> bruteForceCosts(const CostMatrix& C) {
  std::vector<double> costs;
  std::vector<int> cur;
  std::vector<char> used(static_cast<std::size_t>(C.cols), 0);
  enumerate(C, 0, cur, used, 0.0, costs);
  std::sort(costs.begin(), costs.end());
  return costs;
}

static bool testRandomVsBruteForce() {
  std::mt19937 rng(12345);
  const int before = g_fail;
  int infeasible_cases = 0;
  for (int quant = 0; quant < 2; ++quant) {
    for (int t = 0; t < 2000; ++t) {
      const int rows = 1 + static_cast<int>(rng() % 4);
      const int cols = rows + static_cast<int>(rng() % static_cast<unsigned>(6 - rows + 1));
      CostMatrix C(rows, cols);
      std::uniform_real_distribution<double> U(0.0, 10.0);
      std::uniform_int_distribution<int> Q(0, 3);
      std::uniform_real_distribution<double> P(0.0, 1.0);
      for (double& x : C.c) x = P(rng) < 0.3 ? kForbidden : (quant ? static_cast<double>(Q(rng)) : U(rng));
      const std::vector<double> bf = bruteForceCosts(C);
      const int K = std::min<int>(8, static_cast<int>(bf.size()));
      const std::vector<Assignment> res = kBestAssignments(C, 8);
      if (bf.empty()) {
        ++infeasible_cases;
        CHECK(res.empty(), "infeasible matrix gave %zu hypotheses", res.size());
        continue;
      }
      CHECK(static_cast<int>(res.size()) == K, "size %zu != %d (quant=%d t=%d)", res.size(), K, quant, t);
      if (static_cast<int>(res.size()) != K) continue;
      std::set<std::vector<int>> seen;
      for (int k = 0; k < K; ++k) {
        const Assignment& a = res[static_cast<std::size_t>(k)];
        CHECK(std::fabs(a.cost - bf[static_cast<std::size_t>(k)]) < 1e-9, "cost[%d]=%g bf=%g", k, a.cost, bf[static_cast<std::size_t>(k)]);
        CHECK(static_cast<int>(a.row_to_col.size()) == rows, "bad size");
        std::set<int> cs;
        double sum = 0.0;
        bool ok = true;
        for (int i = 0; i < rows; ++i) {
          const int j = a.row_to_col[static_cast<std::size_t>(i)];
          if (j < 0 || j >= cols || C(i, j) == kForbidden) { ok = false; break; }
          cs.insert(j);
          sum += C(i, j);
        }
        CHECK(ok && static_cast<int>(cs.size()) == rows, "infeasible/non-injective hypothesis");
        CHECK(ok && std::fabs(sum - a.cost) < 1e-9, "reported cost != recomputed");
        CHECK(seen.insert(a.row_to_col).second, "duplicate hypothesis");
      }
      if (g_fail - before > 20) return false;
    }
  }
  CHECK(infeasible_cases > 0, "no infeasible case exercised");
  std::printf("  (infeasible cases exercised: %d)\n", infeasible_cases);
  return g_fail == before;
}

static bool testBadInput() {
  const int before = g_fail;
  const double bad[] = {std::numeric_limits<double>::quiet_NaN(), -std::numeric_limits<double>::infinity()};
  for (double b : bad) {
    CostMatrix C(3, 4, 1.0);
    C(1, 2) = b;
    Assignment a;
    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = solveAssignment(C, a);
    const bool kb = kBestAssignments(C, 5).empty();
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    CHECK(!ok, "solveAssignment accepted bad entry %g", b);
    CHECK(kb, "kBestAssignments accepted bad entry %g", b);
    CHECK(ms < 100.0, "took %g ms", ms);
  }
  // +inf is just forbidden, and rows > cols is rejected.
  CostMatrix F(2, 2, kForbidden);
  Assignment a;
  CHECK(!solveAssignment(F, a), "all-forbidden should be infeasible");
  CostMatrix T(3, 2, 1.0);
  CHECK(!solveAssignment(T, a), "rows>cols should be rejected");
  return g_fail == before;
}

static bool testCrossing() {
  const int before = g_fail;
  CostMatrix A(2, 2);
  A(0, 0) = 1.0; A(0, 1) = 1.2;
  A(1, 0) = 1.1; A(1, 1) = 1.0;
  const CostMatrix M = augmentWithMisses(A, {5.0, 5.0});
  CHECK(M.rows == 2 && M.cols == 4, "augmented size %dx%d", M.rows, M.cols);
  CHECK(M(0, 3) == kForbidden && M(1, 2) == kForbidden && M(0, 2) == 5.0 && M(1, 3) == 5.0, "diagonal block");
  const std::vector<Assignment> h = kBestAssignments(M, 2);
  CHECK(h.size() == 2, "expected 2 hypotheses");
  if (h.size() == 2) {
    CHECK(h[0].row_to_col == std::vector<int>({0, 1}), "best should be keep");
    CHECK(h[1].row_to_col == std::vector<int>({1, 0}), "second should be swap");
    const std::vector<double> w = hypothesisWeights(h);
    CHECK(std::fabs(w[0] + w[1] - 1.0) < 1e-12, "weights sum %g", w[0] + w[1]);
    CHECK(std::fabs(w[0] / w[1] - std::exp(h[1].cost - h[0].cost)) < 1e-9, "ratio %g", w[0] / w[1]);
    CHECK(std::fabs((h[1].cost - h[0].cost) - 0.3) < 1e-12, "delta cost");
  }
  return g_fail == before;
}

static bool testClusters() {
  const int before = g_fail;
  CostMatrix A(6, 6, kForbidden);
  A(0, 1) = 1; A(2, 1) = 1;          // rows 0,2 share col 1
  A(1, 4) = 1;                       // row 1 isolated
  A(3, 2) = 1; A(4, 2) = 1;          // rows 3,4 share col 2
  A(4, 5) = 1; A(5, 5) = 1;          // rows 4,5 share col 5
  const auto cl = gatingClusters(A);
  const std::vector<std::vector<int>> expect = {{0, 2}, {1}, {3, 4, 5}};
  CHECK(cl == expect, "clusters differ (got %zu clusters)", cl.size());
  CostMatrix B(3, 2, kForbidden);    // all gated out -> three singletons
  CHECK(gatingClusters(B).size() == 3, "singleton clusters");
  return g_fail == before;
}

static bool testTiming() {
  std::mt19937 rng(777);
  std::uniform_real_distribution<double> U(0.0, 10.0);
  const int reps = 1000;
  std::vector<CostMatrix> mats;
  for (int r = 0; r < reps; ++r) {
    CostMatrix C(8, 16);
    for (double& x : C.c) x = U(rng);
    mats.push_back(C);
  }
  std::size_t total = 0;
  const auto t0 = std::chrono::steady_clock::now();
  for (const CostMatrix& C : mats) total += kBestAssignments(C, 10).size();
  const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps;
  std::printf("  K=10, 8x16, %d reps: mean %.1f us per call (%zu hypotheses total)\n", reps, us, total);
  CHECK(total == static_cast<std::size_t>(reps) * 10, "unexpected hypothesis count");
  return true;
}

int main() {
  struct { const char* name; bool (*fn)(); } tests[] = {
      {"random vs brute force", testRandomVsBruteForce},
      {"NaN / -inf rejection", testBadInput},
      {"crossing keep/swap", testCrossing},
      {"gating clusters", testClusters},
      {"timing", testTiming},
  };
  for (auto& t : tests) {
    std::printf("[%s]\n", t.name);
    const bool ok = t.fn();
    std::printf("%s: %s\n", ok ? "PASS" : "FAIL", t.name);
  }
  std::printf(g_fail == 0 ? "ALL PASS\n" : "FAILED (%d checks)\n", g_fail);
  return g_fail == 0 ? 0 : 1;
}
