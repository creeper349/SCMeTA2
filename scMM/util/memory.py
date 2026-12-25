import ctypes
import gc


def _release_memory_to_os() -> None:
    """Release Python garbage and return releasable glibc heap pages on Linux.

    The call is best-effort and has no effect on the numerical workflow.  It is
    particularly useful after destroying large pyOpenMS/native objects between
    sequential raw-file processing steps.
    """
    gc.collect()
    try:
        libc = ctypes.CDLL("libc.so.6")
        libc.malloc_trim(0)
    except (OSError, AttributeError):
        pass
