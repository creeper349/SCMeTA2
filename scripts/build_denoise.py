"""Build the optional Windows x64 denoising DLL from C and AVX2 assembly."""
from argparse import ArgumentParser
from importlib.util import find_spec
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "scMM" / "util"
SOURCES = ("_denoise_native.c", "_denoise_step.S", "_denoise_median.h")


def _probe(binary, *, check=False):
    code = """import ctypes, sys
dll = ctypes.CDLL(sys.argv[1])
dll.has_avx2, dll.subtract_baseline, dll.measure_windows, dll.sum_positive_windows
sys.exit(dll.denoise_abi() != 1)
"""
    return subprocess.run([sys.executable, "-I", "-B", "-c", code, binary], check=check,
                          stderr=None if check else subprocess.DEVNULL).returncode == 0


def zig_path():
    if path := shutil.which("zig"):
        return Path(path)
    package = find_spec("ziglang")
    cache = ROOT / ".setup-cache" / "spectra"
    return (Path(package.origin).parent if package else cache / "ziglang") / "zig.exe"


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--zig", type=Path, help="Path to zig.exe")
    parser.add_argument("--ensure", action="store_true", help="Skip a current DLL")
    args = parser.parse_args()
    if sysconfig.get_platform() != "win-amd64":
        parser.error("Native denoising requires 64-bit Windows on x86.")
    sources = [SRC / "_denoise_native.c", SRC / "_denoise_step.S"]
    destination = SRC / "_denoise_native.dll"
    if args.ensure and destination.is_file():
        built = destination.stat().st_mtime_ns
        if all((SRC / name).stat().st_mtime_ns <= built for name in SOURCES) and _probe(destination):
            return
    zig = (args.zig or zig_path()).resolve()
    if args.ensure and not args.zig and not zig.is_file():
        cache = ROOT / ".setup-cache" / "spectra"
        subprocess.run([sys.executable, "-m", "pip", "install", "--target", str(cache),
                        "--only-binary=:all:", "--no-deps", "ziglang==0.14.1"], check=True)
        zig = cache / "ziglang" / "zig.exe"
    if not zig.is_file():
        parser.error("Install ziglang==0.14.1 or supply --zig <path to zig.exe>.")
    build = ROOT / "build" / "denoise"
    build.mkdir(parents=True, exist_ok=True)
    binary = build / destination.name
    subprocess.run([zig, "cc", "-shared", "-O3", "-mcpu=baseline", "-fno-fast-math",
                    "-ffp-contract=off", "-DNDEBUG", *sources, "-o", binary],
                   check=True, cwd=build)
    _probe(binary, check=True)
    binary.replace(destination)
    print(f"Installed {destination}")


if __name__ == "__main__":
    main()
