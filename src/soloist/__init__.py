"""soloist: from the light curve of a star to a table of its oscillation modes.

A run goes through these stages. Each one reads files of the stages before it and writes its own:

    lightcurves   light curve from MAST, and its power spectrum                    folder data
         |
    background    granulation background and νmax; spectrum / background            folder envelope
         |
         +---- collapse      Δν, ε and mode visibilities from the folded spectrum  folder envelope
         |         |
         |     evolution     red-giant branch or clump                             folder envelope
         |
    explore       Level 0: starting patterns for the mode fit                      folder peakbag
         |
    peakbag       Level 1: the fit of all modes                                    folder peakbag
         |
    extensions    Level 2, optional: magnetic field, glitches, tilted rotation     folder peakbag/extensions
         |
    sampling      Level 3, optional: posterior distributions                       folder peakbag/sampling
         |
    summary.csv   one row per star, with checks and a verdict                      folder pipeline

The mode fit takes nothing from collapse and evolution, so these two are an independent check of it.

Start a run with `soloist run`, or from Python with soloist.pipeline.run. The settings are in soloist.config.
The fits also work alone on plain arrays, for example soloist.peakbag.fit_star.

Files at this level serve all stages: folder (names of all files), batch (many stars in parallel), sheet (layout of
the figures), simulate (test spectra), config and cli (inlist and command line).

Every module docstring has a paragraph "Workflow" that says where the module stands in this scheme. README.md in this
folder is the place to start. The pages in guide/ explain the settings, the method and the files.
"""
__version__ = "0.2.0"
