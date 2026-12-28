"""Compile the inner loops of the mode fit while the package is installed, if SOLOIST_FORTRAN=1 is set.

    SOLOIST_FORTRAN=1 pip install .

The compiler is $FC, else the gfortran of the MESA SDK ($MESASDK_ROOT), else the gfortran on the path. The library is made for
the machine that installs. Without the switch nothing is compiled, and the package runs in numpy.
"""

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from hatchling.builders.hooks.plugin.interface import BuildHookInterface

SOURCE, LIBRARY = "src/soloist/kernels.f90", "src/soloist/kernels.so"
# The kernels call no routine of the Fortran library, so the static flags leave nothing to look for at run time.
FLAGS = ("-O3 -march=native -fopenmp-simd -std=f2018 -shared -fPIC -static-libgfortran -static-libquadmath -static-libgcc").split()


def compiler():
    """The Fortran compiler to use."""
    sdk = Path(os.environ.get("MESASDK_ROOT", "")) / "bin" / "gfortran"
    found = os.environ.get("FC") or (str(sdk) if sdk.is_file() else shutil.which("gfortran"))
    if not found:
        raise SystemExit("SOLOIST_FORTRAN=1 needs gfortran, for example that of the MESA SDK: "
                         "set MESASDK_ROOT to its folder, or FC to a compiler")
    return found


def compile_kernels(library):
    """Compile the source into this library."""
    command = [compiler(), *FLAGS, "-J", str(library.parent), "-o", str(library), SOURCE]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode:
        raise SystemExit(f"gfortran failed:\n{' '.join(command)}\n{result.stderr}")


class CustomBuildHook(BuildHookInterface):
    """Called by hatchling for every installation. An editable one keeps the library beside the source."""

    def initialize(self, version, build_data):
        os.chdir(self.root)
        self.folder = Path(tempfile.mkdtemp())
        wanted, beside = os.environ.get("SOLOIST_FORTRAN") == "1", Path(LIBRARY)
        if version == "editable":
            beside.unlink(missing_ok=True)
        if wanted:
            made = self.folder / beside.name
            compile_kernels(made)
            if version == "editable":
                shutil.copy(made, beside)
            else:
                build_data["force_include"][str(made)] = "soloist/kernels.so"
            build_data.update(pure_python=False, infer_tag=True)

    def finalize(self, version, build_data, artifact_path):
        shutil.rmtree(self.folder)
