"""Level 2: further effects, tested on the finished fit: core magnetism, glitches, misaligned rotation.

Workflow: the stage extensions, after peakbag. It takes the adopted fit of Level 1 and leaves it as it is. The final fit goes to
summary.csv (final_*) and to the stage sampling. The effects are switched on in the inlist, [extensions.<name>].

    found = extend(result, ("buoyancy_glitch", HeliumGlitch(depths=(0.1, 0.4))))    # each alone, by name or with settings
    final = combine(result, found)                                          # the detected ones together

Each effect is one more term of the same model. The fit continues from the adopted one with everything else free. So the term
competes with the scatter of the frequencies that absorbed the effect before, and its score can be compared with that of the
regular fit. First every effect is tested alone. If more than one is detected, they go into one fit together (combined.py).

=======================  =============================================  =======================  ==================
name                     term                                           module                   needs
=======================  =============================================  =======================  ==================
magnetic_splitting       shifts of the dipole gravity modes, m = 0      magnetic_splitting       dense mixed dipoles
                         against m = +-1, falling as frequency^-3
helium_glitch            oscillation of the acoustic modes with the     acoustic_glitch          any fit
                         acoustic depth of the helium ionization zone
convection_glitch        the same for the base of the convection zone,  acoustic_glitch          any fit
                         tested beside the helium glitch
buoyancy_glitch          oscillation of the gravity-mode periods        buoyancy_glitch          dense mixed dipoles
core_env_misalignment    outer layers rotating about another axis than  core_env_misalignment    dense mixed dipoles
                         the core
=======================  =============================================  =======================  ==================

Files in the folder extensions/:

extensions_fits.csv           one row per star, every value under the name of its effect
modes/<star>.<effect>.modes.csv, components/ and covariance/
                              the same tables as those of Level 1, from the fit with that effect, only where it is detected
modes/<star>.final.modes.csv  the same from the fit with all detected effects
models/<star>/<effect>/       all outcomes, detected or not

Validation, on spectra drawn from the fits of real giants: no detection in 320 tests without an effect. The numbers of every
effect are in its module. The injected signals follow the fitted model exactly, so these are best cases.
"""

from .acoustic_glitch import ConvectionGlitch, HeliumGlitch  # noqa: F401
from .buoyancy_glitch import BuoyancyGlitch  # noqa: F401
from .combined import combine  # noqa: F401
from .core_env_misalignment import CoreEnvMisalignment, surface_rates  # noqa: F401
from .effect import Builder, Extension  # noqa: F401
from .magnetic_splitting import MagneticSplitting  # noqa: F401
from .single import EFFECTS, extend  # noqa: F401
from .store import columns, reopen, reopen_final, save  # noqa: F401
