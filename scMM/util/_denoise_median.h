#ifndef SCMM_DENOISE_MEDIAN_H
#define SCMM_DENOISE_MEDIAN_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

/* Reject values >= 2^63 to avoid overflow in residual squares. Positive IEEE binary32 values sort in the same order as their unsigned
   bit patterns. Keep only nonzeros so zero-majority windows are cheap. */
static inline uint32_t scmm_median_bits(float x)
{
    uint32_t bits;
    memcpy(&bits, &x, sizeof(bits));
    return bits;
}

static inline size_t scmm_median_lower(const uint32_t *a, size_t n, uint32_t v)
{
    size_t lo = 0;
    while (lo < n) {
        const size_t mid = lo + (n - lo) / 2;
        if (a[mid] < v) lo = mid + 1;
        else n = mid;
    }
    return lo;
}

static inline void scmm_median_add(uint32_t *a, size_t n, uint32_t v)
{
    const size_t k = scmm_median_lower(a, n, v);
    if (k < n) memmove(a + k + 1, a + k, (n - k) * sizeof(*a));
    a[k] = v;
}


#if defined(_M_X64) || defined(__x86_64__)
#include <emmintrin.h>
#include <intrin.h>
/* Generic 32-bit counters for four columns at once. Adjacent rows are
   reflected only at the two ends. Only materialize a sorted list when
   the rolling count exceeds half of the window. */
static int scmm_roll(const float *input, size_t stride, size_t rows,
                     size_t cols, size_t width, float *residual, float *baseline)
{
    enum { TILE = 128 };
    uint32_t positive[TILE][64], counts[TILE];
    const size_t r = width/2;
    const __m128i zero = _mm_setzero_si128(), half = _mm_set1_epi32((int)r);
    const __m128i maxfloat = _mm_set1_epi32(0x5effffff);
    for (size_t first = 0; first < cols; first += TILE) {
        const size_t span = cols-first < TILE ? cols-first : TILE;
        memset(counts,0,span*sizeof(*counts));
        /* Prime with the first 2*r values; add one value in the main loop. */
        for (size_t k = 0; k < r; ++k) {
            for (size_t j = 0; j < span; ++j) {
                uint32_t a = scmm_median_bits(input[k*stride+first+j]);
                if (a >= UINT32_C(0x5f000000)) return 0;
                if (a) counts[j] += 2;
            }
        }
        for (size_t i = 0; i < rows; ++i) {
            const size_t gone = i <= r ? r - i : i - r - 1;
            const size_t next = i < rows - r ? i + r : rows - 1 - (i - (rows - r));
            const float *outgoing = input + gone * stride + first;
            const float *incoming = input + next * stride + first;
            float *dest = residual + i*cols + first;
            float *base = baseline ? baseline + i*cols + first : NULL;
            const float *src = input + i*stride + first;
            memcpy(dest,src,span*sizeof(float));
            if (base) memset(base,0,span*sizeof(float));
            __m128i invalid = zero;
            for (size_t group = 0; group < span; group += 4) {
                __m128i v = _mm_loadu_si128((const __m128i *)(incoming+group));
                invalid = _mm_or_si128(invalid,_mm_or_si128(v,_mm_cmpgt_epi32(v,maxfloat)));
                __m128i u = i ? _mm_loadu_si128((const __m128i *)(outgoing+group)) : zero;
                __m128i count = _mm_loadu_si128((const __m128i *)(counts+group));
                count = _mm_add_epi32(count,_mm_sub_epi32(_mm_cmpeq_epi32(v,zero),_mm_cmpeq_epi32(u,zero)));
                _mm_storeu_si128((__m128i *)(counts+group),count);
                unsigned long mask = (unsigned long)_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpgt_epi32(count,half)));
                while (mask) {
                    unsigned long bit;
                    _BitScanForward(&bit,mask);
                    mask &= mask-1;
                    const size_t j = group + bit;
                    uint32_t *a = positive[j];
                    const size_t n = counts[j];
                    const uint32_t before = scmm_median_bits(outgoing[j]);
                    const uint32_t after = scmm_median_bits(incoming[j]);
                    /* Entering a nonzero-majority window: the preceding
                       sparse window had no list, so rebuild this one once. */
                    if (!i || (n == r+1 && !before && after)) {
                        size_t active = 0;
                        for(size_t k = 0; k < width; ++k) {
                            size_t pos = i+k;
                            pos = pos < r ? r-pos-1 : pos-r;
                            if (pos >= rows) pos = rows-1-(pos-rows);
                            uint32_t val = scmm_median_bits(input[pos*stride+first+j]);
                            if (val) scmm_median_add(a,active++,val);
                        }
                    } else if (before != after) {
                        if (!before) {
                            scmm_median_add(a,n-1,after);
                        } else if (!after) {
                            const size_t k = scmm_median_lower(a,n+1,before);
                            if (k<n) memmove(a+k,a+k+1,(n-k)*sizeof(*a));
                        } else {
                            /* Both counts are nonzero. Locate both ranks
                               before sliding the intervening subarray once. */
                            size_t k = 0, q = 0;
                            for (size_t jump = n; jump > 1; jump -= jump/2) {
                                const size_t d = jump/2;
                                k += (a[k + d - 1] < before) * d;
                                q += (a[q + d - 1] < after) * d;
                            }
                            k += a[k] < before;
                            q += a[q] < after;
                            if (q > k) {
                                --q;
                                if (q != k) memmove(a+k,a+k+1,(q-k)*sizeof(*a));
                            } else if (q < k) memmove(a+q+1,a+q,(k-q)*sizeof(*a));
                            a[q] = after;
                        }
                    }
                    float median;
                    memcpy(&median,a+n-r-1,sizeof(median));
                    dest[j] = src[j]-median;
                    if (base) base[j]=median;
                }
            }
            if (_mm_movemask_ps(_mm_castsi128_ps(invalid))) return 0;
        }
    }
    return 1;
}
#endif

/* Input is a row-major slice of a larger EIC matrix. Both outputs are
   contiguous. Reflect repeats the endpoint, like scipy.ndimage reflect. */
static int make_residual(const float *input, size_t stride, size_t rows,
                         size_t cols, size_t width, float *residual, float *baseline)
{
    enum { TILE = 16, MAX_WIDTH = 255 };
    uint32_t positive[TILE][MAX_WIDTH];
    if (!input || !residual || stride < cols || width < 3 || !(width & 1)
            || width > MAX_WIDTH || width > rows) return 0;
#if defined(_M_X64) || defined(__x86_64__)
    if (width <= 63 && cols % 4 == 0) return scmm_roll(input,stride,rows,cols,width,residual,baseline);
#endif
    /* Scalar path for longer windows or a partial four-column group. */
    const size_t r = width / 2;
    for (size_t first = 0; first < cols; first += TILE) {
        size_t count[TILE] = {0};
        const size_t span = cols - first < TILE ? cols - first : TILE;
        /* The first window contains rows 0..r-1 twice, then r once. */
        for (size_t i = 0; i <= r; ++i) {
            const float *p = input + i * stride + first;
            for (size_t j = 0; j < span; ++j) {
                const uint32_t v = scmm_median_bits(p[j]);
                if (v >= UINT32_C(0x5f000000)) return 0; /* NaN, infinity, signed values */
                if (v) {
                    scmm_median_add(positive[j], count[j]++, v);
                    if (i < r) scmm_median_add(positive[j], count[j]++, v);
                }
            }
        }
        for (size_t i = 0; i < rows; ++i) {
            if (i) {
                const size_t gone = i <= r ? r - i : i - r - 1;
                const size_t next = i < rows - r ? i + r : rows - 1 - (i - (rows - r));
                const float *outgoing = input + gone * stride + first;
                const float *incoming = input + next * stride + first;
                for (size_t j = 0; j < span; ++j) {
                    const uint32_t before = scmm_median_bits(outgoing[j]);
                    const uint32_t after = scmm_median_bits(incoming[j]);
                    if (after >= UINT32_C(0x5f000000)) return 0;
                    if (before == after) continue;
                    uint32_t *a = positive[j];
                    size_t n = count[j];
                    if (before) {
                        const size_t k = scmm_median_lower(a, n, before);
                        if (k >= n || a[k] != before) return 0;
                        --n;
                        if (k < n) memmove(a + k, a + k + 1, (n - k) * sizeof(*a));
                    }
                    if (after) scmm_median_add(a, n++, after);
                    count[j] = n;
                }
            }
            const float *src = input + i * stride + first;
            float *dst = residual + i * cols + first;
            float *base = baseline ? baseline + i * cols + first : NULL;
            for (size_t j = 0; j < span; ++j) {
                float median = 0.0f;
                if (count[j] > r)
                    memcpy(&median, positive[j] + count[j] - r - 1, sizeof(median));
                dst[j] = src[j] - median;
                if (base) base[j] = median;
            }
        }
    }
    return 1;
}

#endif
