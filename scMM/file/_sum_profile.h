#pragma once
#include <math.h>
#include <stddef.h>

/* Sorted profile scans can be accumulated without allocating an interpolated
   spectrum. Check before writing so unusual scans can use the Python path. */
static int profile_status(const double *x, const float *y, size_t n, double low, double high) {
    if (n < 2 || !isfinite(x[0]) || !isfinite(y[0])) return -1;
    for (size_t j = 1; j < n; ++j) {
        if (!(x[j] > x[j-1]) || !isfinite(x[j]) || !isfinite(y[j])) return -1;
    }
    return x[n-1] >= low && x[0] <= high;
}

/* A tile owns its output range and visits its scans in acquisition order. */
static void accumulate_tile(const double *x, const float *y, size_t n,
                            const double *grid, double *total, size_t count,
                            int zero_outside) {
    size_t i = 0;
    while (i < count && grid[i] < x[0]) {
        if (!zero_outside) total[i] += y[0];
        ++i;
    }
    size_t left_edge = 1, right_edge = n;
    if (grid[0] > x[0]) {
        while (left_edge < right_edge) {
            size_t mid = left_edge + (right_edge - left_edge) / 2;
            if (x[mid] <= grid[0]) left_edge = mid + 1;
            else right_edge = mid;
        }
    }
    for (size_t j = left_edge; j < n && i < count; ++j) {
        if (grid[i] >= x[j]) continue;
        if (y[j-1] == 0 && y[j] == 0) {
            while (i < count && grid[i] < x[j]) ++i;
            continue;
        }
        const double left = y[j-1];
        const double slope = ((double)y[j] - left) / (x[j] - x[j-1]);
        do {
            total[i] += grid[i] == x[j-1] ? left : left + slope * (grid[i] - x[j-1]);
            ++i;
        } while (i < count && grid[i] < x[j]);
    }
    if (!zero_outside || (i < count && grid[i] == x[n-1])) {
        if (zero_outside) total[i] += y[n-1];
        else while (i < count) total[i++] += y[n-1];
    }
}

static int accumulate_profile(const double *x, const float *y, size_t n,
                              const double *grid, double *total, size_t count,
                              int zero_outside) {
    int status = profile_status(x, y, n, grid[0], grid[count-1]);
    if (status > 0) accumulate_tile(x, y, n, grid, total, count, zero_outside);
    return status;
}
