"""soloist: asteroseismology of solar-like oscillators, from a light curve to a table of fitted modes.

Modules, in pipeline order (import them directly; nothing heavy is loaded here). Each runs as
`python -m soloist.<module>` and has its model, outputs, flags and validation in its docstring:

    soloist.lightcurves      Kepler / TESS light curves from MAST (cached)
    soloist.spectrum         power density spectrum of a light curve (fourier())
    soloist.locate           νmax and Δν from the spectrum alone
    soloist.background       granulation background + νmax; the spectrum divided by the background (S/B)
    soloist.pmodes           p-mode pattern: Δν, ε_p, δν02, δν01, visibilities
    soloist.modeid           mode identification of every star: one table, one list of modes per star.
                             It runs one of two engines:
    soloist.gmodes             red giants: mixed-mode relation, ΔΠ1, q, ε_g, d01, core rotation, inclination
    soloist.crossings          main-sequence stars and subgiants: l=0 / l=2 ridge, l=1 with few or no g modes
    soloist.peakbag          peakbagging of the identified modes: frequencies, heights, linewidths, rotation

On top of a soloist.gmodes solution:

    soloist.gmodes_rot       core and envelope rotation, aligned or misaligned
    soloist.gmodes_mag       core magnetic field: asymmetric splittings and shifts
    soloist.gmodes_glitch    buoyancy glitches
    soloist.pmode_glitch     acoustic (He II) glitch from fitted mode frequencies

Whole catalogues and checks: soloist.catalog (pmodes + gmodes over a catalogue of spectra),
soloist.validate (gmodes against published catalogues).

Two ways to run the steps: folder mode (soloist.batch: folders of per-star files, ps/ -> bg/ -> pmodes/ ->
modeid/ -> peakbag/, given on the command line) and project mode (soloist.project: a folder with an overview.txt
table, used by background, pmodes and gmodes when no folders are given).

Helpers: soloist.seedfit (free fits of seeded modes, the first fit of crossings), soloist.simulate (test
spectra), soloist.stretching (echelle diagrams, stretched periods), soloist.spikes (removal of coherent
harmonic combs), soloist.echelle (quick-look plot).

README.md in this folder has the commands and the file formats.
"""
__version__ = "0.1.0"
