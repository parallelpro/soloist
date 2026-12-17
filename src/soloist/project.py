"""Project mode: where soloist.background, .pmodes and .gmodes read their inputs and write their results when
they are run on a project folder with a star list (the other way to run them is the folder mode: soloist.batch).

ROOT is the project directory: the folder that holds the star list(s) and the per-step output folders. It is
taken from the environment variable SOLOIST_PROJECT, or else the current working directory (when the module is
imported), so the commands are run from inside the project folder:

    cd /path/to/my-project
    python -m soloist.background --all
    python -m soloist.pmodes --all
    python -m soloist.gmodes --all

Layout of a project (all paths relative to ROOT):

    overview.txt, overview2.txt   star lists: star pds_file numax numax_err dnu dnu_err
    PDS/, PDS_batch2/             power density spectra named in the star lists (text: μHz, ppm²/μHz)
    psd_bg/                       background fits and S/B spectra (soloist.background)
    p_asymp/                      p-mode asymptotic fits (soloist.pmodes)
    mixed_asymp/                  mixed-mode fits (soloist.gmodes)

DB is the reference database (catalogues and the Kepler .seis spectra used by soloist.validate and
soloist.catalog): $SOLOIST_DB, default a folder database/ two levels above this package (next to src/ in a
source checkout; data only, not part of the package).
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("SOLOIST_PROJECT", os.getcwd())).resolve()
DB = Path(os.environ.get("SOLOIST_DB", Path(__file__).resolve().parents[2] / "database"))

OVERVIEW = ROOT / "overview.txt"
PDS_DIR = ROOT / "PDS"
# batch number -> (overview file, directory holding that batch's PDS files)
BATCHES = {
    1: (OVERVIEW, PDS_DIR),
    2: (ROOT / "overview2.txt", ROOT / "PDS_batch2"),
}


def load_overview(batches=None):
    """Load the overview files (all batches that exist by default) as one DataFrame,
    with extra columns `batch` and `pds_dir`."""
    batches = BATCHES if batches is None else {b: BATCHES[b] for b in batches}
    parts = [
        pd.read_csv(
            path,
            sep=r"\s+",
            comment="#",
            names=["star", "pds_file", "numax", "numax_err", "dnu", "dnu_err"],
        ).assign(batch=b, pds_dir=str(pds_dir))
        for b, (path, pds_dir) in batches.items()
        if Path(path).exists()
    ]
    if not parts:
        raise FileNotFoundError(f"no overview file found in {ROOT} (set SOLOIST_PROJECT or cd into the project)")
    return pd.concat(parts, ignore_index=True)


def load_star(star, overview=None):
    """Return (nu, ps, numax, dnu) for a star name such as 'KIC2017541'."""
    df = load_overview() if overview is None else overview
    row = df.loc[df["star"] == star]
    if row.empty:
        raise ValueError(f"{star} not found in the overview files")
    row = row.iloc[0]
    pds_dir = Path(row["pds_dir"]) if "pds_dir" in row else PDS_DIR
    nu, ps = np.loadtxt(pds_dir / row["pds_file"], unpack=True)
    return nu, ps, float(row["numax"]), float(row["dnu"])
