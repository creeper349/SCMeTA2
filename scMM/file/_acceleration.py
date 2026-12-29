"""Optional native spectrum kernels. The Python path also serves as a reference."""
from os import getenv

try:
    from . import _spectra
except (ImportError, OSError):
    _spectra = None


def _supports_scan_batches(module):
    batch = getattr(module, "ScanBatch", None)
    required = ("legacy_max", "pulse_boundaries", "prepare_centroid", "centroid_eic", "spectrum_mad")
    return (all(hasattr(module, key) for key in required)
            and all(hasattr(batch, key) for key in ("eic", "prepare_sum", "add_tile")))


def native_kernels(backend="auto"):
    if backend == "auto":
        backend = getenv("SCMM_SPECTRA_BACKEND", "auto").lower()
    if backend == "python":
        return None
    if backend not in ("auto", "native"):
        raise ValueError("Spectrum backend must be 'auto', 'native' or 'python'.")
    if _supports_scan_batches(_spectra):
        return _spectra
    if backend == "native":
        raise RuntimeError(
            "Current C/Cython spectrum kernels are unavailable. Close SCMeTA and run setup_scmm.cmd, "
            "or extract the complete updated portable package."
        )
    return None


def require_gui_kernels():
    """Check the compiled components before a GUI extraction starts."""
    import sys

    native_kernels("native")
    if sys.platform == "win32":
        from ..util._denoise_fast import status
        if not status(backend="native")["enabled"]:
            raise RuntimeError("The native denoising library is missing or incompatible.")
