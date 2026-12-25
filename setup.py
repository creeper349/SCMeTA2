"""Include a matching spectrum binary or build the optional extension from source."""
from importlib.util import find_spec
import os
from pathlib import Path
import sysconfig

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


MODULE = "scMM.file._spectra"
PREBUILT = Path("scMM/file") / ("_spectra" + sysconfig.get_config_var("EXT_SUFFIX"))


class BuildSpectra(build_ext):
    def run(self):
        if PREBUILT.is_file():
            if not self.inplace:
                target = Path(self.get_ext_fullpath(MODULE))
                self.mkpath(str(target.parent))
                self.copy_file(str(PREBUILT), str(target))
            return
        self.cython_c_in_temp = True
        super().run()


extensions = []
if PREBUILT.is_file() or find_spec("Cython"):
    flags = ["/O2", "/fp:precise"] if os.name == "nt" else ["-O3", "-ffp-contract=off"]
    extensions.append(Extension(MODULE, ["scMM/file/_spectra.pyx"], include_dirs=["scMM/file"],
                                extra_compile_args=flags, optional=True))

setup(ext_modules=extensions, cmdclass={"build_ext": BuildSpectra})
