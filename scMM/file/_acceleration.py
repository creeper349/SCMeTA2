"""Optional native spectrum kernels. The Python path also serves as a reference."""
from os import getenv

try:
    from . import _spectra
except (ImportError, OSError):
    _spectra = None


def native_kernels(backend="auto"):
    if backend == "auto":
        backend = getenv("SCMM_SPECTRA_BACKEND", "auto").lower()
    if backend == "python":
        return None
    if backend == "native" and _spectra is None:
        raise RuntimeError("Native spectrum kernels are unavailable. Run scripts/build_spectra.py or select auto.")
    if backend not in ("auto", "native"):
        raise ValueError("Spectrum backend must be 'auto', 'native' or 'python'.")
    return _spectra
