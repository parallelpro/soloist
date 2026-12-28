"""The names of all files of a run, and the starting values of a star.

Workflow: the link between the stages. Stages do not call each other: a stage finds the results of earlier ones through
this module and writes its own through it. No other module knows a file name.

Every stage is a function run(cfg, folder, targets), started by soloist.pipeline.stages:

    cfg        all settings (soloist.config.Config). A stage reads its own section
    folder     a Folder, which gives the paths
    targets    {star: Target}, the starting values

A stage writes its data to the folder <stage>, with one table <stage>_fits.csv, and its figures to
<stage>_plot/<star>.png:

    stage         table   files of a star
    ===========   =====   ================================================
    lightcurves   no      <star>.psd.parquet, .lc.parquet, .window.parquet
    background    yes     <star>.bg.parquet
    collapse      yes
    evolution     yes
    explore       yes     <star>/
    peakbag       yes     modes, lists, components, covariance, models
    extensions    yes     modes, components, covariance, models
    sampling      yes     parameters, modes, samples, mode_samples
"""
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Pipeline

STAGES = (*asdict(Pipeline()), "extensions", "sampling")
TABLE = {stage: Path(stage) / f"{stage}_fits.csv" for stage in STAGES if stage != "lightcurves"}
FILES = {
    "lightcurves": ("lightcurves/{}.psd.parquet",),
    "background": ("background/{}.bg.parquet",),
    "explore": ("explore/{}/starts.json", "explore/{}/trials.csv", "explore/{}/predictions.csv"),
    "peakbag": ("peakbag/modes/{}.modes.csv", "peakbag/lists/{}.list.csv", "peakbag/covariance/{}.npz",
                "peakbag/models/{}/comparison.csv", "peakbag/models/{}/spectra.npz"),
    "extensions": ("extensions/models/{}/summary.csv",),
    "sampling": ("sampling/parameters/{}.csv", "sampling/modes/{}.modes.csv"),
}


def star_name(value, mission="auto"):
    """The standard name of a star, like KIC757137, from any usual spelling. A bare number needs the mission, kepler or tess."""
    match = re.fullmatch(r"(KIC|TIC)?[ _-]*(\d+)", str(value).strip().upper())
    if match and not match[1] and mission == "auto":
        raise ValueError(f"{value} may be a KIC or a TIC number: write it like KIC{match[2]}, or set lightcurves.mission")
    if not match or not int(match[2]):
        raise ValueError(f"expected a KIC or TIC identifier, got {value!r}")
    prefix = match[1] or ("KIC" if mission == "kepler" else "TIC")
    if mission != "auto" and (mission == "kepler") != (prefix == "KIC"):
        raise ValueError(f"{value} conflicts with mission {mission}")
    return prefix + str(int(match[2]))


def files(stage, star):
    """The files that a stage leaves for every star that it could fit."""
    return [Path(name.format(star)) for name in FILES.get(stage, ())]


def required(stage, star, row):
    """The files that must exist for a row of the table of a stage. A star that was not fitted has none."""
    if row.get("flag") == "not_fitted":
        return []
    found = files(stage, star)
    if stage == "extensions":  # an effect has mode tables of its own once it is detected
        found += [Path(f"extensions/modes/{star}.{key.removesuffix('_detected')}.modes.csv")
                  for key, value in row.items() if key.endswith("_detected") and value == "True"]
    return found


@dataclass(frozen=True)
class Target:
    """Starting values of a star from the target table. NaN means unknown."""

    numax_start: float = np.nan  # μHz
    dnu_start: float = np.nan  # μHz
    teff: float = np.nan  # K
    dnu_scan_range: float = np.nan  # half-width of the scan around dnu_start, as a fraction


@dataclass(frozen=True)
class Folder:
    """The paths of a run. A stage reads earlier results below root and writes its own below out.

    out is a scratch folder during a run. The driver moves the files to root once a batch is complete.
    """

    root: Path
    out: Path
    spectra: Path  # power spectra and light curves, inside root or elsewhere
    plots: frozenset = frozenset()  # stages that save their figures
    current: frozenset = frozenset()  # stars whose stored results of this stage are right, only what is kept beside them changed

    @classmethod
    def of(cls, cfg, out=None, current=()):
        """The folder of an inlist. Without `out`, results go directly to root."""
        root = Path(cfg.project.output_dir)
        spectra = Path(cfg.project.spectra_dir) if cfg.project.spectra_dir else root / "lightcurves"
        return cls(root, Path(out or root), spectra, frozenset(s for s in STAGES if getattr(cfg, s).save_plots),
                   frozenset(current))

    def spectrum(self, star):
        """Power spectrum of a star, in ppm²/μHz."""
        return self.spectra / f"{star}.psd.parquet"

    def lightcurve(self, star):
        """Processed light curve of a star."""
        return self.spectra / f"{star}.lc.parquet"

    def window(self, star):
        """Spectral window of a light curve."""
        return self.spectra / f"{star}.window.parquet"

    def ratio(self, star):
        """Spectrum divided by the fitted background (S/B), the input of all fits of modes."""
        return self.root / "background" / f"{star}.bg.parquet"

    def table(self, stage):
        """Table of an earlier stage, indexed by star."""
        table = pd.read_csv(self.root / TABLE[stage], dtype={"flag": str}).set_index("star")
        return table.assign(flag=table.flag.fillna(""))

    def new(self, stage):
        """Folder for the results of this stage. It is made if needed."""
        path = self.out / stage
        path.mkdir(parents=True, exist_ok=True)
        return path

    def plot(self, stage, star):
        """Path for the figure of a star, or None if the stage is not to save figures."""
        if stage not in self.plots:
            return None
        path = self.out / f"{stage}_plot" / f"{star}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def write(self, stage, rows, columns=None, digits=None):
        """Write the table of a stage, with all digits or with `digits` significant ones."""
        self.new(stage)
        pd.DataFrame(rows, columns=columns).to_csv(self.out / TABLE[stage], index=False,
                                                   float_format=digits and f"%.{digits}g")


def observed_level(table, path):
    """Background level of a star in the observed spectrum, in ppm²/μHz.

    table is the content of <star>.bg.parquet and path the power spectrum. If the spectrum is there, the two must have the
    same frequencies and agree with each other. Older tables without the level get it from spectrum / (S/B). None if
    neither is available.
    """
    level = table["observed_background"].to_numpy() if "observed_background" in table else None
    if not path or not Path(path).exists():
        return level
    ps = pd.read_parquet(path)
    freq, power = ps.freq_uHz.to_numpy(), ps.psd.to_numpy()
    keep = np.isfinite(power) & (freq > 0)
    if not np.array_equal(freq[keep], table.freq_uHz.to_numpy()):
        raise ValueError(f"{path}: PSD and background frequency grids differ")
    snr = table.snr.to_numpy()
    if level is not None:
        if not np.allclose(level * snr, power[keep], rtol=1e-6, atol=0):
            raise ValueError(f"{path}: PSD and stored background are inconsistent")
        return level
    with np.errstate(divide="ignore", invalid="ignore"):
        return power[keep] / snr
