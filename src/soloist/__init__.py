"""soloist: from the light curve of a star to a table of its oscillation modes.

A run goes through these stages. Each one reads files of the stages before it and writes its own. It has the same name in the
inlist, in the output and here, where it is a folder with stage.py (the function run), figures.py and its science:

    lightcurves   light curve from MAST, and its power spectrum
         |
    background    granulation background and νmax; spectrum / background
         |
         +---- collapse      Δν, ε and mode visibilities from the folded spectrum
         |         |
         |     evolution     red-giant branch or clump
         |
    explore       Level 0: starting patterns for the mode fit
         |
    peakbag       Level 1: the fit of all modes
         |
    extensions    Level 2, optional: magnetic field, glitches, tilted rotation
         |
    sampling      Level 3, optional: posterior distributions
         |
    summary.csv   one row per star, with checks and a verdict

The mode fit takes nothing from collapse and evolution, so these two are an independent check of it.

Start a run with `soloist run`, or from Python with soloist.pipeline.run. The settings are in soloist.config.
The fits also work alone on plain arrays, for example:

    from soloist import fit_star
    result = fit_star((frequency, snr), numax=120.0)

The four stages of the mode fit share the folder modes: the model of the spectrum, the fit, and the evidence of a mode. The folder
pipeline runs the stages. Files at this level serve all of them: folder (names of all files), batch (many stars in parallel),
sheet (layout of the figures), scaling and likelihood (usual values, and the optimizer of background and collapse), simulate (test
spectra), star (fit_star), config and cli (inlist and command line).

Every module docstring has a paragraph "Workflow" that says where the module stands in this scheme. README.md in this
folder is the place to start. The pages in guide/ explain the settings, the method and the files.
"""
__version__ = "0.2.0"


def __getattr__(name):
    """Load fit_star at its first use: a run sets the number of threads before numpy is imported."""
    if name == "fit_star":
        from .star import fit_star
        return fit_star
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
