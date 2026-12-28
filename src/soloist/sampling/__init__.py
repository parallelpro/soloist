"""Level 3: the full posterior of the final fit, by Hamiltonian Monte Carlo.

Workflow: the stage sampling, the last and optional one. It takes the final fit of the stage extensions, or that of peakbag if no
extension is switched on. Medians and intervals go to summary.csv (*_sampling).

    found = sample(result.best, {"incl": Density("isotropic")})    # result of fit_star, or result.final.candidate

Only the detected modes are in the sampled model (detected.py). Files in the folder sampling/:

sampling_fits.csv               one row per star: median, _p16 and _p84 of every parameter, and how the chains did
parameters/<star>.csv           one row per parameter: fit, median, p16, p84, rhat, ess
modes/<star>.modes.csv          the same quantiles of the frequency, amplitude, linewidth and splitting of every detected mode
samples/<star>.parquet          the draws of the parameters (save_samples)
mode_samples/<star>.parquet     the draws of the modes, in the order of samples (save_mode_samples)

Flags:

not_converged    the chains did not agree, or were too short within max_minutes. No quantiles are given
other_solution   without the undetected modes the maximum is more than 5 errors away from the fit in some parameter (column moved)
divergent        more than 1% of the trajectories ended at a wall or in a sharp corner
not_fitted       the fit lies outside of a prior or has no detected mode, or no chain could start

README.md in this folder is a map of the modules.
"""
from .priors import Density  # noqa: F401
from .sample import Samples, sample, sample_files  # noqa: F401
