"""Run the inner loops of the mode fit in Fortran, if the package was installed with a compiler.

Workflow: no stage. modes/model/spectrum.py and explore/gpositions.py mark their loops with `compiled`.

Every such loop is a numpy function, which defines what is computed. An installation with SOLOIST_FORTRAN=1 also compiles
kernels.f90, which has a subroutine of the same name for each. The results differ by round-off only. Without the library, or
with SOLOIST_FORTRAN=0 in the environment of a run, the numpy functions run.
"""

import ctypes
import functools
import os
from pathlib import Path

import numpy as np

LIBRARY = Path(__file__).with_name("kernels.so")
FUNCTIONS = {}  # name -> the function in Fortran, for the tests


def _load():
    """The library, or None. One from another kind of machine does not load."""
    if os.environ.get("SOLOIST_FORTRAN") == "0" or not LIBRARY.exists():
        return None
    try:
        return ctypes.CDLL(str(LIBRARY))
    except OSError:
        return None


library = _load()


def _argument(value):
    """An argument as Fortran takes it: the address of an array, or a number."""
    if isinstance(value, np.ndarray):
        if not value.flags.c_contiguous or value.dtype not in (np.float64, np.int64):
            raise TypeError("compiled functions take contiguous arrays of float64 or int64")
        return ctypes.c_void_p(value.__array_interface__["data"][0])
    return ctypes.c_double(value) if isinstance(value, float) else ctypes.c_int64(value)


def compiled(sizes):
    """Decorator of a numpy function that has a subroutine of its name in kernels.f90.

    The function takes arrays and numbers, and writes its results into arrays. It may return one number. `sizes` names the arguments
    whose lengths the subroutine takes first, all other arguments follow in their order.
    """
    def replace(function):
        if library is None:
            return function
        names = function.__code__.co_varnames[: function.__code__.co_argcount]
        places = [names.index(name) for name in sizes.split()]
        routine = getattr(library, function.__name__)
        routine.restype = ctypes.c_double if function.__annotations__.get("return") is float else None

        @functools.wraps(function)
        def call(*args):
            return routine(*(ctypes.c_int64(len(args[i])) for i in places), *map(_argument, args))

        FUNCTIONS[function.__name__] = call
        return call

    return replace
