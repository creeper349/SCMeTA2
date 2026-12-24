/* Sequential Thermo centroid-cache matcher. Build with /fp:strict.
   The next scan may start 4 bytes off an 8-byte boundary. memcpy avoids
   unaligned dereferences and preserves the stored intensity bits. */
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

static inline double mass_at(const unsigned char *p, size_t pos)
{
    double v;
    memcpy(&v, p + pos * sizeof(double), sizeof(double));
    return v;
}

/* targets: positive, sorted float64; output: C-contiguous float32.
   Each scan contains count double masses followed by count float heights.
   All count arrays and the output buffer are owned by the Python caller. */
__declspec(dllexport) int native_match_v1(
    const unsigned char *buffer, size_t bytes, const size_t *lengths,
    size_t rows, const double *targets, size_t columns, double ppm, float *output)
{
    for (size_t i = 0; i < rows; ++i) {
        const size_t n = lengths[i];
        if (!n || n > bytes / (sizeof(double) + sizeof(float))) return 0;
        const unsigned char *heights = buffer + n * sizeof(double);
        /* Reject unsupported scans, allowing the caller to replay in NumPy. */
        double prev = mass_at(buffer, 0);
        if (!isfinite(prev)) return 0;
        for (size_t k = 1; k < n; ++k) {
            const double v = mass_at(buffer, k);
            if (!isfinite(v) || v < prev) return 0;
            prev = v;
        }

        size_t r = 0;
        for (size_t j = 0; j < columns; ++j) {
            const double t = targets[j];
            /* searchsorted(..., side='left'), including duplicate masses. */
            while (r < n && mass_at(buffer, r) < t) ++r;
            const size_t left = r ? r - 1 : 0;
            const size_t right = r < n ? r : n - 1;
            const double dl = fabs(mass_at(buffer, left) - t);
            const double dr = fabs(mass_at(buffer, right) - t);
            const size_t peak = dl <= dr ? left : right;
            const double distance = dl <= dr ? dl : dr;
            /* Keep the original rounded division, multiply and inclusive test. */
            if ((distance / t) * 1e6 <= ppm)
                memcpy(output + j, heights + peak * sizeof(float), sizeof(float));
            else
                output[j] = 0.0f;
        }
        output += columns;
        buffer = heights + n * sizeof(float);
        bytes -= n * (sizeof(double) + sizeof(float));
    }
    return bytes == 0;
}

