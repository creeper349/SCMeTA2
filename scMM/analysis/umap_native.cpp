/* UMAP compatibility update adapted from umap-learn 0.6.1 layouts.py and utils.py.
BSD 3-Clause License

Copyright (c) 2017, Leland McInnes
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.

* Neither the name of the copyright holder nor the names of its
  contributors may be used to endorse or promote products derived from
  this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

*/
// Single-threaded 2D UMAP compatibility layout. See umap_native.py for the
// upstream version and ABI checks. All working arrays belong to this fit.
#include <cmath>
#include <cstdint>
#include <immintrin.h>

using std::int32_t;
using std::int64_t;
using std::uint32_t;

namespace {
// Match the three int64 state words and int32 output in umap.utils.tau_rand_int.
// On first use the upper bits include a double's bit pattern. Preserve them
// through the arithmetic right shift; a plain uint32 Tausworthe is different.
template<int A, int B, int C, uint32_t Mask>
__forceinline int64_t step(int64_t state) {
    const uint32_t lo = static_cast<uint32_t>(state);
    return ((lo & Mask) << C) ^ ((state ^ (lo << A)) >> B);
}

__forceinline int32_t next_vertex(int64_t *s, int32_t vertices) {
    s[0] = step<13, 19, 12, 0xfffffffeu>(s[0]);
    s[1] = step<2, 25, 4, 0xfffffff8u>(s[1]);
    s[2] = step<3, 11, 17, 0xfffffff0u>(s[2]);
    int32_t r = static_cast<int32_t>(s[0] ^ s[1] ^ s[2]) % vertices;
    return r < 0 ? r + vertices : r;
}

__forceinline __m128 load_xy(const float *p) {
    return _mm_castsi128_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(p)));
}
__forceinline void store_xy(float *p, __m128 xy) {
    _mm_storel_epi64(reinterpret_cast<__m128i *>(p), _mm_castps_si128(xy));
}

__forceinline double squared_distance(__m128 diff) {
    const __m128 y = _mm_shuffle_ps(diff, diff, _MM_SHUFFLE(1, 1, 1, 1));
    // Numba rdist uses one FMA here. All other arithmetic remains strict.
    return _mm_cvtss_f32(_mm_fmadd_ss(y, y, _mm_mul_ss(diff, diff)));
}

__forceinline __m128d displacement(__m128 diff, double coeff, double alpha) {
    const __m128d raw = _mm_mul_pd(_mm_cvtps_pd(diff), _mm_set1_pd(coeff));
    const __m128d clip = _mm_max_pd(_mm_set1_pd(-4.), _mm_min_pd(_mm_set1_pd(4.), raw));
    return _mm_mul_pd(clip, _mm_set1_pd(alpha));
}
}

// Contract: x[vertices,2], streams[vertices,3], all other arrays [edges].
// head/tail are range checked before invocation by the Python adapter.
extern "C" __declspec(dllexport) void scmm_umap_epoch_v1(
    float *x, int32_t vertices, int32_t edges, const int32_t *head, const int32_t *tail,
    const double *period, const double *negative_period, double *next, double *next_negative,
    int64_t *streams, double a, double b, double gamma, double alpha, int32_t epoch) {
    const double attraction = -2. * a * b;
    const double repulsion = 2. * gamma * b;
    for (int32_t i = 0; i < edges; ++i) {
        if (next[i] > epoch) continue;
        const int32_t j = head[i];
        float *const src = x + 2LL * j;
        float *const dst = x + 2LL * tail[i];
        __m128 current = load_xy(src);
        const __m128 other = load_xy(dst);
        const __m128 diff = _mm_sub_ps(current, other);
        const double d = squared_distance(diff);
        if (d > 0.) {
            const double coeff = attraction * std::pow(d, b - 1.) / (a * std::pow(d, b) + 1.);
            const __m128d delta = displacement(diff, coeff, alpha);
            current = _mm_cvtpd_ps(_mm_add_pd(_mm_cvtps_pd(current), delta));
            store_xy(dst, _mm_cvtpd_ps(_mm_sub_pd(_mm_cvtps_pd(other), delta)));
        }
        next[i] += period[i];
        const int32_t count = static_cast<int32_t>((epoch - next_negative[i]) / negative_period[i]);
        int64_t *const state = streams + 3LL * j;
        for (int32_t p = 0; p < count; ++p) {
            const int32_t k = next_vertex(state, vertices);
            if (k == j) continue;
            const __m128 delta = _mm_sub_ps(current, load_xy(x + 2LL * k));
            const double d2 = squared_distance(delta);
            if (d2 > 0.) {
                const double coeff = repulsion / ((0.001 + d2) * (a * std::pow(d2, b) + 1.));
                current = _mm_cvtpd_ps(_mm_add_pd(_mm_cvtps_pd(current),
                                                  displacement(delta, coeff, alpha)));
            }
        }
        store_xy(src, current);
        next_negative[i] += count * negative_period[i];
    }
}


