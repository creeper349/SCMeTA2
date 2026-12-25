from libc.math cimport isfinite as overlap_finite
cimport cython

ctypedef fused overlap_signal:
    float
    double


@cython.boundscheck(True)
def overlap_windows(const double[:] mz, const overlap_signal[:] signal, groups,
                    const Py_ssize_t[:] starts, const Py_ssize_t[:] ends,
                    const Py_ssize_t[:] core_left, const Py_ssize_t[:] core_right):
    """Find windows needing a fit or an unresolved-area measurement."""
    cdef Py_ssize_t j, k, a, b, lo, hi, n = mz.shape[0]
    cdef bint finite, nonzero
    cdef list active = []
    for j in range(len(groups)):
        a, b = core_left[j], core_right[j]
        if a > 0 and b < n and signal[a-1] == 0 and signal[b] == 0:
            for k in range(a, b):
                if signal[k] != 0:
                    break
            else:
                continue
        lo, hi = starts[j], ends[j]
        finite, nonzero = True, False
        for k in range(lo, hi):
            if not overlap_finite(signal[k]):
                finite = False
                break
            if signal[k] != 0:
                nonzero = True
        if finite and not nonzero and lo < hi:
            centers = groups[j].centers
            if mz[lo] <= centers[0] and mz[hi-1] >= centers[len(centers)-1]:
                continue
        active.append((j, lo, hi, finite and hi - lo >= len(groups[j].centers)+2))
    return active
