# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
"""Native scan kernels. Each worker writes to a private spectrum or a distinct row."""
import numpy as np
from libc.math cimport INFINITY, exp, fabs, isfinite

include "_centroids.pxi"
include "_overlap.pxi"
include "_spectrum_mad.pxi"

cdef extern from "_sum_profile.h":
    int profile_status(const double*, const float*, size_t, double, double) noexcept nogil
    void accumulate_tile(const double*, const float*, size_t, const double*, double*, size_t, int) noexcept nogil
    int accumulate_profile(const double*, const float*, size_t, const double*,
                           double*, size_t, int) noexcept nogil


def add_profile(const double[::1] x, const float[::1] y,
                const double[::1] grid, double[::1] total, bint zero_outside):
    cdef int result
    if x.shape[0] < 2 or x.shape[0] != y.shape[0] or not grid.shape[0] or grid.shape[0] != total.shape[0]:
        return -1
    with nogil:
        result = accumulate_profile(&x[0], &y[0], x.shape[0], &grid[0], &total[0], grid.shape[0], zero_outside)
    return result


cdef inline Py_ssize_t _seek(const double* x, Py_ssize_t n, Py_ssize_t i,
                              double target, bint sparse) noexcept nogil:
    cdef Py_ssize_t mid, hi = n
    if sparse:
        while i < hi:
            mid = i + (hi - i) // 2
            if x[mid] < target:
                i = mid + 1
            else:
                hi = mid
    else:
        while i < n and x[i] < target:
            i += 1
    return i


def sorted_masses(const double[::1] x):
    cdef Py_ssize_t i
    cdef bint valid = True
    with nogil:
        for i in range(1, x.shape[0]):
            if not x[i] >= x[i-1]:
                valid = False
                break
    return valid


def prepare_centroid(const double[::1] mz, const float[::1] intensity):
    """Return double-precision peak input, or None for the general path."""
    cdef Py_ssize_t k, n = mz.shape[0]
    cdef double previous, mass, value
    cdef bint valid = True
    cdef double[::1] out
    if not n or n != intensity.shape[0] or mz[0] <= 0.:
        return None
    result = np.empty(n, dtype=np.float64)
    out = result
    previous = mz[0]
    with nogil:
        for k in range(n):
            mass, value = mz[k], intensity[k]
            if mass < previous or not isfinite(mass) or not isfinite(value) or value < 0.:
                valid = False
                break
            previous = mass
            out[k] = value
    return result if valid else None


cdef int _nearest(const double* x, const float* y, Py_ssize_t n, const double* targets,
                   const Py_ssize_t* order, Py_ssize_t m, double ppm, float* row) except -1 nogil:
    cdef Py_ssize_t i = 0, j, k
    cdef bint sparse = n > 32*m
    cdef double target
    for j in range(m):
        target = targets[j]
        i = _seek(&x[0], n, i, target, sparse)
        k = i
        if i == n or (i > 0 and target - x[i-1] <= x[i] - target):
            k = i - 1
        if order[j] < 0 or order[j] >= m:
            raise IndexError("Invalid EIC column.")
        if fabs(x[k] - target) / target * 1.e6 <= ppm:
            row[order[j]] = y[k]
    return 0


def nearest(const double[::1] x, const float[::1] y, const double[::1] targets,
            const Py_ssize_t[::1] order, double ppm, float[::1] row):
    """Match independently, preferring the lower mass for a tie."""
    cdef Py_ssize_t n = x.shape[0], m = targets.shape[0]
    if not n or n != y.shape[0] or m != row.shape[0] or m != order.shape[0]:
        raise ValueError("Invalid centroid array dimensions.")
    if m:
        with nogil:
            _nearest(&x[0], &y[0], n, &targets[0], &order[0], m, ppm, &row[0])


cdef int _legacy_max(const double* x, const float* y, Py_ssize_t n, const double* targets,
                      const Py_ssize_t* order, Py_ssize_t m, double ppm, float* row) except -1 nogil:
    cdef Py_ssize_t i, j = 0, selected, col
    cdef double mass, left, right
    for i in range(n):
        mass = x[i]
        if not isfinite(mass):
            continue
        if j and targets[j-1] >= mass:
            # Unsorted file peaks can move the lower bound backwards.
            j = _seek(targets, j, 0, mass, True)
        else:
            j = _seek(targets, m, j, mass, m > 32*n)
        left = fabs(mass - targets[j-1]) / targets[j-1] * 1.e6 if j else INFINITY
        right = fabs(mass - targets[j]) / targets[j] * 1.e6 if j < m else INFINITY
        selected = j - 1 if left <= right else j
        if selected < 0 or selected >= m or not (left <= ppm or right <= ppm):
            continue
        col = order[selected]
        if col < 0 or col >= m:
            raise IndexError("Invalid EIC column.")
        if y[i] >= row[col] or y[i] != y[i]:
            row[col] = y[i]
    return 0


def legacy_max(const double[::1] x, const float[::1] y, const double[::1] targets,
               const Py_ssize_t[::1] order, double ppm, float[::1] row):
    """Assign each peak to its closest target in ppm and retain each target's maximum."""
    cdef Py_ssize_t n = x.shape[0], m = targets.shape[0]
    if n != y.shape[0] or m != row.shape[0] or m != order.shape[0]:
        raise ValueError("Invalid centroid array dimensions.")
    if m and n:
        with nogil:
            _legacy_max(&x[0], &y[0], n, &targets[0], &order[0], m, ppm, &row[0])


cdef bint _sample(const double* x, const float* y, Py_ssize_t n, const double* targets,
                  const Py_ssize_t* order, Py_ssize_t m, double ppm, int mode, double sigma,
                  float* row) except -1 nogil:
    cdef Py_ssize_t i = 0, j, k
    cdef bint sparse = n > 32*m
    cdef double t, radius, value, sample, d, left, slope
    cdef double previous = x[0]
    cdef double tail[128]
    for k in range(n):
        if x[k] < previous or not isfinite(x[k]) or not isfinite(y[k]) or (mode == 4 and y[k] < 0):
            return False
        previous = x[k]
    for j in range(m):
        t = targets[j]
        if order[j] < 0 or order[j] >= m:
            raise IndexError("Invalid EIC column.")
        if mode == 0:
            i = _seek(&x[0], n, i, t, sparse)
            if i == n:
                break
            if x[i] == t:
                while i+1 < n and x[i+1] == t:
                    i += 1
                row[order[j]] = y[i]
            elif i > 0:
                left = y[i-1]
                slope = (y[i] - left) / (x[i] - x[i-1])
                row[order[j]] = left + slope * (t - x[i-1])
            continue
        radius = t * ppm * 1.e-6
        i = _seek(&x[0], n, i, t-radius, sparse)
        if i == n:
            break
        if x[i] > t+radius:
            continue
        value = y[i] if mode == 2 else 0.
        k = i
        while k < n and x[k] <= t+radius:
            sample = y[k]
            if mode == 2:
                if sample > value or sample != sample:
                    value = sample
            else:
                if mode >= 3:
                    d = fabs(x[k] - t) / radius
                    if mode == 3:
                        sample *= max(1. - d, 0.)
                    else:
                        d /= sigma
                        sample *= exp(-.5 * d * d)
                # np.add.reduceat keeps the first item separate from the pairwise sum.
                if k == i:
                    value = sample
                elif k - i <= 128:
                    tail[k-i-1] = sample
                else:
                    return False
            k += 1
        if mode != 2 and k > i + 1:
            value += _centroid_sum(tail, NULL, 0, k-i-1, 128)
        row[order[j]] = value
    return True


cpdef bint profile_eic(const double[::1] x, const float[::1] y, const double[::1] targets,
                const Py_ssize_t[::1] order, double ppm, int mode, double sigma,
                float[::1] row):
    """Sample sorted targets by linear interpolation or independent ppm windows."""
    cdef Py_ssize_t n = x.shape[0], m = targets.shape[0]
    if not n or n != y.shape[0] or m != row.shape[0] or m != order.shape[0]:
        raise ValueError("Invalid profile array dimensions.")
    if not m:
        return True
    with nogil:
        return _sample(&x[0], &y[0], n, &targets[0], &order[0], m, ppm, mode, sigma, &row[0])



cdef struct Scan:
    const double* x
    const float* y
    Py_ssize_t n


cdef class ScanBatch:
    """Hold references to the original contiguous arrays while native threads use them."""
    cdef tuple owners
    cdef Scan scans[128]
    cdef Py_ssize_t count

    def __cinit__(self, rows):
        cdef const double[::1] x
        cdef const float[::1] y
        cdef Py_ssize_t k
        self.owners = tuple(rows)
        self.count = len(self.owners)
        if self.count > 128:
            raise ValueError("A native scan batch holds up to 128 frames.")
        for k in range(self.count):
            self.scans[k].n = 0
            pair = self.owners[k]
            if pair is None:
                continue
            x, y = pair
            if x.shape[0] and x.shape[0] == y.shape[0]:
                self.scans[k].n = x.shape[0]
                self.scans[k].x = &x[0]
                self.scans[k].y = &y[0]

    def prepare_sum(self, const double[::1] grid):
        """Check each scan once against the entire mass grid before any tile writes."""
        cdef int status, used = 0
        cdef Py_ssize_t i
        cdef Scan s
        if not grid.shape[0]:
            return -1
        with nogil:
            for i in range(self.count):
                s = self.scans[i]
                status = profile_status(s.x, s.y, s.n, grid[0], grid[grid.shape[0]-1])
                if status < 0:
                    used = -1
                    break
                used += status
                if status == 0:
                    self.scans[i].n = 0
        return used

    def add_tile(self, const double[::1] grid, double[::1] total, bint zero_outside):
        cdef Py_ssize_t i
        cdef Scan s
        if not grid.shape[0] or grid.shape[0] != total.shape[0]:
            raise ValueError("Invalid tile dimensions.")
        with nogil:
            for i in range(self.count):
                s = self.scans[i]
                if s.n >= 2:
                    accumulate_tile(s.x, s.y, s.n, &grid[0], &total[0], grid.shape[0], zero_outside)

    def eic(self, const double[::1] targets, const Py_ssize_t[::1] order, double ppm,
            int mode, double sigma, float[:, ::1] out):
        """Mode -1 matches nearest centroids, -2 assigns peaks to targets by ppm."""
        cdef Py_ssize_t i, k, m = targets.shape[0]
        cdef Scan s
        cdef bint valid
        cdef list fallback = []
        if not m or m != order.shape[0] or out.shape[0] != self.count or m != out.shape[1]:
            raise ValueError("Invalid EIC batch dimensions.")
        with nogil:
            for i in range(self.count):
                s = self.scans[i]
                valid = s.n > 0
                if valid and mode == -2:
                    _legacy_max(s.x, s.y, s.n, &targets[0], &order[0], m, ppm, &out[i,0])
                elif valid and mode == -1:
                    for k in range(1, s.n):
                        if not s.x[k] >= s.x[k-1]:
                            valid = False
                            break
                    if valid:
                        _nearest(s.x, s.y, s.n, &targets[0], &order[0], m, ppm, &out[i,0])
                elif valid:
                    valid = _sample(s.x, s.y, s.n, &targets[0], &order[0], m, ppm, mode, sigma, &out[i,0])
                if not valid:
                    with gil:
                        fallback.append(i)
        return fallback
