/* Deterministic final ranking of blockwise binary64 dot-product candidates.
 * Windows x64 SSE2 is sufficient. No fused arithmetic, fast math or OpenMP.
 */
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>
#include <emmintrin.h>

namespace {
using Neighbor = std::pair<double, int>;

struct RoundingScope {
    unsigned old = _mm_getcsr();
    RoundingScope() { _mm_setcsr(old & ~0xe040u); }  // round to nearest, no DAZ/FTZ
    ~RoundingScope() { _mm_setcsr(old); }
};

double distance2(const double* a, const double* b, int width) {
    __m128d lo = _mm_setzero_pd(), hi = _mm_setzero_pd();
    int j = 0;
    for (; j + 3 < width; j += 4) {
        __m128d d = _mm_sub_pd(_mm_loadu_pd(a+j), _mm_loadu_pd(b+j));
        __m128d e = _mm_sub_pd(_mm_loadu_pd(a+j+2), _mm_loadu_pd(b+j+2));
        lo = _mm_add_pd(lo, _mm_mul_pd(d, d));
        hi = _mm_add_pd(hi, _mm_mul_pd(e, e));
    }
    double lane[4];
    _mm_storeu_pd(lane, lo);
    _mm_storeu_pd(lane+2, hi);
    double sum = (lane[0]+lane[1]) + (lane[2]+lane[3]);
    for (; j < width; j++) {
        const double d = a[j]-b[j];
        sum += d*d;
    }
    return sum;
}
}

extern "C" __declspec(dllexport) int rank_euclidean_v1(
        const double* x, int n, int d, int k, int first, int count,
        const double* norm, const double* dots, double margin, double* distances, int* indices) {
    try {
        RoundingScope rounding;
        std::vector<double> best(k);
        std::vector<Neighbor> candidates;
        candidates.reserve(size_t(k)*8);
        for (int i = first; i < first + count; ++i) {
            auto* row = dots + int64_t(i-first)*n;
            std::fill(best.begin(), best.end(), std::numeric_limits<double>::infinity());
            candidates.clear();
            double cutoff = best.front();
            for (int j = 0; j < n; ++j) {
                const double score = norm[i]+norm[j]-2.*row[j];
                if (score > cutoff || i == j) continue;
                candidates.emplace_back(score, j);
                if (score < best.front()) {
                    // Replace the largest of the k estimates and sift down.
                    int pos = 0;
                    while (pos < k/2) {
                        int child = pos*2+1;
                        if (child+1 < k && best[child] < best[child+1]) ++child;
                        if (best[child] <= score) break;
                        best[pos] = best[child];
                        pos = child;
                    }
                    best[pos] = score;
                    cutoff = best.front() + margin;
                }
            }
            // If scores can err by <= E, the true kth score is <= estimated
            // kth + E. Keep everything within another E, including all ties.
            size_t kept = 0;
            for (const auto& candidate : candidates) {
                if (candidate.first > cutoff) continue;
                const int j = candidate.second;
                candidates[kept++] = {distance2(x+int64_t(i)*d, x+int64_t(j)*d, d), j};
            }
            if (kept < size_t(k)) return 0;
            candidates.resize(kept);
            std::sort(candidates.begin(), candidates.end());
            for (int j = 0; j < k; ++j) {
                const auto& v = candidates[j];
                indices[int64_t(i)*k+j] = v.second;
                distances[int64_t(i)*k+j] = std::sqrt(v.first);
            }
        }
        return 1;
    } catch (...) { return 0; }
}
