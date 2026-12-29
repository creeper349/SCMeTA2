from libc.stdlib cimport qsort
from libc.string cimport memcpy, memmove


cdef int _mad_compare(const void *a, const void *b) noexcept nogil:
    cdef double x = (<const double *>a)[0], y = (<const double *>b)[0]
    return (x > y) - (x < y)


cdef inline Py_ssize_t _mad_position(const double *x, Py_ssize_t n, double value) noexcept nogil:
    cdef Py_ssize_t low = 0, mid
    while low < n:
        mid = (low + n) // 2
        if x[mid] < value:
            low = mid + 1
        else:
            n = mid
    return low


cdef inline double _mad_sorted(const double *x, Py_ssize_t n) noexcept nogil:
    cdef Py_ssize_t k = n // 2, lo = 0, hi = k, mid
    cdef double center = x[k] if n % 2 else 0.5 * (x[k - 1] + x[k])
    cdef double upper = INFINITY
    # The k nearest values to the median form a contiguous slice in sorted order.
    while lo < hi:
        mid = (lo + hi) // 2
        if center - x[mid] > x[mid + k] - center:
            lo = mid + 1
        else:
            hi = mid
    if lo > 0:
        upper = center - x[lo - 1]
    if lo + k < n:
        upper = min(upper, x[lo + k] - center)
    if n % 2:
        return upper
    return 0.5 * (upper + max(center - x[lo], x[lo + k - 1] - center))


def spectrum_mad(const double[::1] values, Py_ssize_t width, double[::1] result,
                 Py_ssize_t start, Py_ssize_t stop):
    """Rolling MAD of finite residuals, using one sorted buffer per output block."""
    cdef Py_ssize_t n = values.shape[0], radius = width // 2
    cdef Py_ssize_t i, left, count, pos, dest
    cdef double entering, leaving
    if width <= 0 or width % 2 == 0 or result.shape[0] != n or not 0 <= start < stop <= n:
        raise ValueError("Invalid rolling MAD window or output range.")
    cdef double[::1] workspace = np.empty(min(n, width), dtype=np.float64)
    cdef double *x = &workspace[0]
    with nogil:
        left = max(0, start - radius)
        count = min(n, start + radius + 1) - left
        memcpy(x, &values[left], count * sizeof(double))
        qsort(x, count, sizeof(double), _mad_compare)
        result[start] = _mad_sorted(x, count)
        for i in range(start + 1, stop):
            if i > radius:
                leaving = values[i - radius - 1]
                if i + radius < n:
                    entering = values[i + radius]
                    if entering == leaving:
                        result[i] = result[i - 1]
                        continue
                    pos = min(count - 1, _mad_position(x, count, leaving))
                    dest = _mad_position(x, count, entering)
                    if dest > pos:
                        dest -= 1
                        memmove(x + pos, x + pos + 1, (dest - pos) * sizeof(double))
                    elif dest < pos:
                        memmove(x + dest + 1, x + dest, (pos - dest) * sizeof(double))
                    x[dest] = entering
                else:
                    pos = min(count - 1, _mad_position(x, count, leaving))
                    count -= 1
                    memmove(x + pos, x + pos + 1, (count - pos) * sizeof(double))
            elif i + radius < n:
                entering = values[i + radius]
                pos = _mad_position(x, count, entering)
                memmove(x + pos + 1, x + pos, (count - pos) * sizeof(double))
                x[pos] = entering
                count += 1
            result[i] = _mad_sorted(x, count)
