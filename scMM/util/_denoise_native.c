/* Optional x64 float32 EIC kernels. Keep IEEE rounding and disable contraction. */
#include <stddef.h>
#include <stdint.h>
#include <math.h>
#include <float.h>
#include <intrin.h>
#include "_denoise_median.h"

#define API __declspec(dllexport)
extern void step_avx2(const float *, const float *, double *, double *, size_t);

API int denoise_abi(void) { return 1; }

__attribute__((target("xsave")))
API int has_avx2(void) {
    int cpu[4];
    __cpuid(cpu, 0);
    if (cpu[0] < 7) return 0;
    __cpuid(cpu, 1);
    if ((cpu[2] & 0x18000000) != 0x18000000 || (_xgetbv(0) & 6) != 6) return 0;
    __cpuidex(cpu, 7, 0);
    return (cpu[1] & 32) != 0;
}

API int subtract_baseline(const float *input, size_t stride, size_t rows, size_t cols,
                          size_t width, float *residual, float *baseline) {
    return make_residual(input, stride, rows, cols, width, residual, baseline);
}

/* Intensity already holds the peak height. Single-frame windows stay unchanged. */
API void sum_positive_windows(const float *res, size_t cols, const int64_t *bounds,
                              size_t cells, float *intensity, double *totals) {
    for (size_t k = 0; k < cells; ++k) {
        const size_t start = bounds[2*k], stop = bounds[2*k+1];
        if (start == stop) continue;
        for (size_t j = 0; j < cols; ++j) totals[j] = 0.;
        for (size_t i = start; i <= stop; ++i) {
            const float *row = res + i*cols;
            for (size_t j = 0; j < cols; ++j)
                if (row[j] > 0.f) totals[j] += (double)row[j];
        }
        for (size_t j = 0; j < cols; ++j) intensity[k*cols+j] = (float)totals[j];
    }
}

/* Like scipy.ndimage.uniform_filter1d: update with the difference first.
   Squaring the residual is a float32 operation before the float64 mask. */
static void step(const float *in, const float *out, double *sum, double *sq, size_t cols, size_t simd) {
    if (simd) step_avx2(in, out, sum, sq, simd);
    for (size_t j = simd; j < cols; ++j) {
        const float a = in[j], b = out[j];
        sum[j] += (double)a - (double)b;
        sq[j] += (double)(a*a) - (double)(b*b);
    }
}

static inline double local_sd(double s, double q, double count, double width, double fallback) {
    if (count > 1.0) {
        /* Preserve *both* rounded operations from uniform_filter1d(...) * width. */
        const double mean = ((s / width) * width) / count;
        const double var = ((q / width) * width) / count - mean * mean;
        if (var > 0.) {
            double sd = sqrt(var);
            if (sd > FLT_EPSILON) return sd;
        }
    }
    return fallback;
}

/* Caller validates ordered non-overlapping ranges, layout and all buffer sizes.
   Scratch belongs to this invocation, including in concurrent block calls. */
API void measure_windows(const float *res, size_t rows, size_t cols, size_t width,
                         const uint8_t *excluded, const double *counts, const double *fallback,
                         const int64_t *bounds, size_t cells, double *scratch, const float *zeros,
                         float *intensity, double *snr, int64_t *apex, double *noise, int use_asm) {
    const size_t simd = use_asm && has_avx2() ? cols & ~(size_t)3 : 0;
    const size_t left = width / 2, right = width - left - 1;
    double *sum = scratch, *sq = scratch + cols;
    size_t k = 0;
    for (size_t i=0; i<right && i<rows; ++i)
        if (!excluded[i]) step(res + i*cols, zeros, sum, sq, cols, simd);
    for (size_t i=0; i<rows; ++i) {
        if (!noise && k == cells) break;
        const float *in = i+right < rows && !excluded[i+right] ? res+(i+right)*cols : zeros;
        const float *out = i>left && !excluded[i-left-1] ? res+(i-left-1)*cols : zeros;
        if (in != out) step(in, out, sum, sq, cols, simd);
        double *diag = noise ? noise + i*cols : NULL;
        if (diag) {
            for (size_t j=0; j<cols; ++j)
                diag[j] = local_sd(sum[j], sq[j], counts[i], (double)width, fallback[j]);
        }
        if (k == cells || i < (size_t)bounds[k*2]) continue;
        const float *row = res+i*cols;
        float *best = intensity+k*cols;
        double *ratio = snr+k*cols;
        int64_t *idx = apex ? apex+k*cols : NULL;
        const int first = i == (size_t)bounds[k*2];
        const int last = i == (size_t)bounds[k*2+1];
        for (size_t j=0; j<cols; ++j) {
            const float x = row[j];
            /* Strict inequality keeps the first argmax, even for ties below zero. */
            if (first || x > best[j]) {
                best[j] = x;
                if (idx) idx[j] = (int64_t)i;
                if (x > 0.0f) {
                    const double sd = diag ? diag[j] :
                        local_sd(sum[j], sq[j], counts[i], (double)width, fallback[j]);
                    ratio[j] = (double)x / (sd > FLT_EPSILON ? sd : FLT_EPSILON);
                } else {
                    ratio[j] = 0.0;
                }
            }
            if (last && best[j] <= 0.0f) best[j] = 0.0f;
        }
        if (last) ++k;
    }
}
