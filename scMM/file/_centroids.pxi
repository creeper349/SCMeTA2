from libc.math cimport ceil, sqrt
cimport cython


cdef Py_ssize_t _centroid_boundary(const double* y, Py_ssize_t first, Py_ssize_t second) noexcept nogil:
    # Among equally low plateaus, choose the midpoint nearest the peak pair's
    # center. A strict comparison preserves the leftmost tie.
    cdef Py_ssize_t i = first + 1, best = i, best_distance = second - first
    cdef Py_ssize_t start, middle, distance
    while i < second:
        start = i
        i += 1
        if y[start] > y[best]:
            continue
        while i < second and y[i] == y[start]:
            i += 1
        middle = (start + i - 1) // 2
        distance = 2 * middle - first - second
        if distance < 0:
            distance = -distance
        if y[start] < y[best] or distance < best_distance:
            best = middle
            best_distance = distance
    return best + 1


def pulse_boundaries(const double[::1] score, const Py_ssize_t[::1] left,
                     const Py_ssize_t[::1] right):
    """Exclusive stops between pairs of reference EIC maxima in the same run."""
    cdef Py_ssize_t i, n = left.shape[0]
    if right.shape[0] != n:
        raise ValueError("Each left peak needs a right peak")
    result = np.empty(n, dtype=np.intp)
    cdef Py_ssize_t[::1] cuts = result
    with nogil:
        for i in range(n):
            if left[i] < 0 or right[i] >= score.shape[0] or left[i] >= right[i] or right[i] - left[i] < 2:
                with gil:
                    raise ValueError("Expected two peaks separated by at least one sample")
            cuts[i] = _centroid_boundary(&score[0], left[i], right[i])
    return result


cdef double _centroid_sum(const double* y, const double* mz, Py_ssize_t start,
                          Py_ssize_t end, Py_ssize_t block) noexcept nogil:
    # Match contiguous float64 np.sum for both y and mz*y without allocating
    # a product array. NumPy reduces eight lanes and splits above 128 samples.
    cdef Py_ssize_t n = end - start, i, split
    cdef double lanes[8]
    cdef double total = 0.
    if n > block:
        while start < end:
            split = min(start + block, end)
            total += _centroid_sum(y, mz, start, split, block)
            start = split
        return total
    if n > 128:
        split = start + (n // 16) * 8
        return (_centroid_sum(y, mz, start, split, block)
                + _centroid_sum(y, mz, split, end, block))
    if n >= 8:
        for i in range(8):
            lanes[i] = 0.
        for i in range(n - n % 8):
            lanes[i % 8] += y[start + i] if mz == NULL else mz[start + i] * y[start + i]
        total = (((lanes[0] + lanes[1]) + (lanes[2] + lanes[3]))
                 + ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7])))
        start = end - n % 8
    for i in range(start, end):
        total += y[i] if mz == NULL else mz[i] * y[i]
    return total


@cython.cdivision(True)
@cython.boundscheck(False)
@cython.wraparound(False)
def centroid_heights(const double[::1] mz, const double[::1] intensity,
                     const Py_ssize_t[::1] peaks, const Py_ssize_t[::1] positions,
                     double resolution, double window_factor, bint sum_heights):
    """Centroid selected peaks, retaining the full peak list for valley boundaries."""
    cdef Py_ssize_t n = mz.shape[0], count = positions.shape[0], block = np.getbufsize()
    cdef double[::1] centers = np.empty(count, dtype=np.float64)
    cdef double[::1] heights = np.empty(count, dtype=np.float64)
    cdef Py_ssize_t k, j, i, radius, left, right, previous = -1, boundary = 0
    cdef double spacing, fwhm, total
    if intensity.shape[0] != n:
        raise ValueError("Mass and intensity arrays must have equal lengths.")

    with nogil:
        for k in range(count):
            j = positions[k]
            if j < 0 or j >= peaks.shape[0]:
                raise IndexError("Invalid peak position.")
            i = peaks[j]
            if i < 1 or i >= n - 1:
                raise IndexError("Expected an interior peak.")
            spacing = (mz[i + 1] - mz[i - 1]) / 2.
            if spacing <= 0.:
                centers[k] = mz[i]
                heights[k] = intensity[i]
                continue
            fwhm = mz[i] / (resolution * sqrt(200. / mz[i]))
            radius = <Py_ssize_t>min(<double>n, max(1., ceil(window_factor * fwhm / spacing)))

            if j == previous + 1:
                left = boundary
            elif j == 0:
                left = 0
            else:
                if peaks[j - 1] < 0 or peaks[j - 1] >= i - 1:
                    raise IndexError("Invalid preceding peak.")
                left = _centroid_boundary(&intensity[0], peaks[j - 1], i)
            if j + 1 == peaks.shape[0]:
                boundary = n
            else:
                if peaks[j + 1] >= n or peaks[j + 1] <= i + 1:
                    raise IndexError("Invalid following peak.")
                boundary = _centroid_boundary(&intensity[0], i, peaks[j + 1])
            previous = j

            left = max(left, i - radius)
            right = min(boundary, i + radius + 1)
            total = _centroid_sum(&intensity[0], NULL, left, right, block)
            centers[k] = (_centroid_sum(&intensity[0], &mz[0], left, right, block) / total
                          if total > 0. else mz[i])
            heights[k] = total if sum_heights else intensity[i]
    return centers.base, heights.base
