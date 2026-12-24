/* Strict binary64 hot loops for Orbitrap summation. See scripts/build_resample.cmd.
 * Caller provides a strictly increasing finite grid. Each worker owns its
 * accumulator. The compiler must not contract, reassociate, or use fast math.
 */
#include <math.h>
#include <stddef.h>
#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API
#endif

/* Return 0 for unsupported spacing, -1 for a full output buffer. */
API ptrdiff_t orbitrap_grid(double *out, ptrdiff_t capacity,
                            double low, double high, double res, double points) {
    double x = low;
    ptrdiff_t n = 1;
    out[0] = x;
    while (x < high) {
        double width = x / (res * sqrt(200.0 / x));
        double next = x + width / points;
        if (!(next > x) || !isfinite(next)) return 0;
        if (n == capacity) return -1;
        out[n++] = next;
        x = next;
    }
    out[n-1] = high;
    return n;
}

/* Gallop over a long zero baseline, then lower_bound within the gap. */
static size_t advance(const double *grid, size_t size, size_t pos, double x) {
    size_t step = 1;
    while (pos < size && grid[pos] < x) {
        size_t end = pos + step;
        if (end >= size || grid[end] >= x) {
            size_t hi = end < size ? end : size;
            ++pos;
            while (pos < hi) {
                size_t mid = pos + (hi-pos)/2;
                if (grid[mid] < x) pos = mid+1;
                else hi = mid;
            }
            break;
        }
        pos = end;
        step *= 2;
    }
    return pos;
}

/* -1 => caller must use original implementation; 0 => outside; 1 => added.
 * Validate BEFORE editing the accumulator. The bounds keep slopes finite
 * and avoid subnormal/exceptional arithmetic for unusual spectra. */
API int resample_add(const double *grid, size_t size, const double *mz,
                      const double *height, size_t n, double *acc) {
    if (size < 2 || n < 2) return -1;
    for (size_t i = 0; i < n; ++i) {
        if (!(mz[i] > 0.0 && mz[i] <= 1.0e9 &&
              height[i] >= 0.0 && height[i] <= 1.0e100)) return -1;
        if (i && !(mz[i]-mz[i-1] >= 1.0e-100)) return -1;
    }
    if (mz[0] > grid[size-1] || mz[n-1] < grid[0]) return 0;
    size_t j = advance(grid, size, 0, mz[0]);
    size_t i = 0;
    while (i+1 < n && j < size) {
        if (height[i] == 0.0 && height[i+1] == 0.0) {
            do { ++i; } while (i+1 < n && height[i+1] == 0.0);
            j = advance(grid, size, j, mz[i]);
            continue;
        }
        double right = mz[i+1];
        if (grid[j] < right) {
            double x = mz[i], y = height[i];
            /* Match the NumPy real-valued interp calculation in binary64.
             * Exact sample positions use the original sample directly. */
            double slope = (height[i+1]-y)/(right-x);
            if (grid[j] == x) { acc[j] += y; ++j; }
            while (j < size && grid[j] < right) {
                double value = slope*(grid[j]-x) + y;
                acc[j] += value;
                ++j;
            }
        }
        ++i;
    }
    if (j < size && grid[j] == mz[n-1]) acc[j] += height[n-1];
    return 1;
}

