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


ctypedef fused _CentroidHeight:
    double
    float


cdef Py_ssize_t _centroids(const double* mz, const double* intensity, Py_ssize_t n,
                           const Py_ssize_t* peaks, Py_ssize_t peak_count,
                           const Py_ssize_t* positions, Py_ssize_t count,
                           double resolution, double window_factor, bint sum_heights,
                           Py_ssize_t block, double* centers, _CentroidHeight* heights,
                           const double* lower, const double* upper, Py_ssize_t m) except -1 nogil:
    cdef Py_ssize_t k, j, i, radius, left, right, previous = -1, boundary = 0
    cdef Py_ssize_t cursor = 0, used = 0
    cdef double spacing, fwhm, total, low
    for k in range(count):
        j = positions[k] if positions != NULL else k
        if j < 0 or j >= peak_count:
            raise IndexError("Invalid peak position.")
        i = peaks[j]
        if i < 1 or i >= n - 1:
            raise IndexError("Expected an interior peak.")
        spacing = (mz[i + 1] - mz[i - 1]) / 2.
        if spacing <= 0.:
            centers[used] = mz[i]
            heights[used] = intensity[i]
            used += 1
            continue
        fwhm = mz[i] / (resolution * sqrt(200. / mz[i]))
        radius = <Py_ssize_t>min(<double>n, max(1., ceil(window_factor * fwhm / spacing)))

        if m:
            # One extra sample protects borderline ppm matches. The envelope
            # can move backwards on irregular grids when the radius increases.
            low = mz[max(0, i - radius - 1)]
            if cursor and upper[cursor - 1] >= low:
                cursor = _seek(upper, cursor, 0, low, True)
            else:
                cursor = _seek(upper, m, cursor, low, False)
            if cursor == m or lower[cursor] > mz[min(n - 1, i + radius + 1)]:
                continue

        if j == previous + 1:
            left = boundary
        elif j == 0:
            left = 0
        else:
            if peaks[j - 1] < 0 or peaks[j - 1] >= i - 1:
                raise IndexError("Invalid preceding peak.")
            left = _centroid_boundary(intensity, peaks[j - 1], i)
        if j + 1 == peak_count:
            boundary = n
        else:
            if peaks[j + 1] >= n or peaks[j + 1] <= i + 1:
                raise IndexError("Invalid following peak.")
            boundary = _centroid_boundary(intensity, i, peaks[j + 1])
        previous = j

        left = max(left, i - radius)
        right = min(boundary, i + radius + 1)
        total = _centroid_sum(intensity, NULL, left, right, block)
        centers[used] = (_centroid_sum(intensity, mz, left, right, block) / total
                      if total > 0. else mz[i])
        heights[used] = total if sum_heights else intensity[i]
        used += 1
    return used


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
    if intensity.shape[0] != n:
        raise ValueError("Mass and intensity arrays must have equal lengths.")
    if count:
        with nogil:
            _centroids(&mz[0], &intensity[0], n, &peaks[0], peaks.shape[0], &positions[0], count,
                       resolution, window_factor, sum_heights, block, &centers[0], &heights[0],
                       NULL, NULL, 0)
    return centers.base, heights.base


cdef struct _CentroidScan:
    const double* mz
    const double* intensity
    const Py_ssize_t* peaks
    Py_ssize_t length
    Py_ssize_t count


def centroid_eic(rows, const double[::1] targets_sorted, const Py_ssize_t[::1] order,
                 double ppm, double resolution, double window_factor,
                 bint sum_heights, bint legacy, float[:, ::1] out):
    """Match prevalidated profile scans into zeroed EIC rows. Return fallback row indices."""
    owners = tuple(rows)
    cdef Py_ssize_t size = len(owners), m = targets_sorted.shape[0], block = np.getbufsize()
    cdef Py_ssize_t k, j, count, capacity = 0, intervals
    cdef _CentroidScan scans[128]
    cdef _CentroidScan* scan
    cdef const double[::1] mz, intensity
    cdef const Py_ssize_t[::1] peaks
    if size > 128 or size != out.shape[0] or m != out.shape[1] or m != order.shape[0]:
        raise ValueError("Invalid centroid batch dimensions.")
    for k in range(size):
        scan = &scans[k]
        if owners[k] is None:
            scan.count = -1
            continue
        mz, intensity, peaks = owners[k]
        if mz.shape[0] != intensity.shape[0]:
            raise ValueError("Mass and intensity arrays must have equal lengths.")
        scan.length = mz.shape[0]
        scan.count = peaks.shape[0]
        if scan.count:
            scan.mz, scan.intensity, scan.peaks = &mz[0], &intensity[0], &peaks[0]
            capacity = max(capacity, scan.count)

    cdef double[::1] centers = np.empty(capacity, dtype=np.float64)
    cdef float[::1] heights = np.empty(capacity, dtype=np.float32)
    cdef double[::1] lower, upper
    # With many more targets than peaks, skipping the interval search is cheaper.
    intervals = m if m < capacity and ppm < 1.e6 else 0
    cdef const double* lo = NULL
    cdef const double* hi = NULL
    if intervals:
        targets = np.asarray(targets_sorted)
        padding = targets * ppm * 1.e-6 + 8 * np.spacing(targets)
        lower, upper = targets - padding, targets + padding
        lo, hi = &lower[0], &upper[0]
    with nogil:
        for k in range(size):
            scan = &scans[k]
            if scan.count <= 0 or not m:
                continue
            count = _centroids(scan.mz, scan.intensity, scan.length, scan.peaks, scan.count,
                               NULL, scan.count, resolution, window_factor, sum_heights, block,
                               &centers[0], &heights[0], lo, hi, intervals if m < scan.count else 0)
            if not count:
                continue
            if legacy:
                _legacy_max(&centers[0], &heights[0], count, &targets_sorted[0], &order[0],
                            m, ppm, &out[k, 0])
            else:
                for j in range(1, count):
                    if centers[j] < centers[j - 1]:
                        scan.count = -1
                        break
                else:
                    _nearest(&centers[0], &heights[0], count, &targets_sorted[0], &order[0],
                             m, ppm, &out[k, 0])
    return [k for k in range(size) if scans[k].count < 0]
