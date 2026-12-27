"""Read one light-curve file: FITS -> raw columns -> clean flux in ppm.

Workflow: stage lightcurves. lightcurves.py calls `unpack` on every downloaded file, stores the raw columns (store.py),
and calls `clean` when it builds the light curve.

The quality mask says which cadences are dropped:

    "default"   follows the default masks of lightkurve.
                Kepler: attitude tweak, safe mode, coarse point, Earth point, desaturation, manual exclude, detector
                anomaly, no data, thruster firing.
                SPOC and TESS-SPOC: the same, and argabrightening, impulsive outlier and bad calibration. The bits
                differ from those of Kepler.
                QLP and others: any flag.
    "none"      nothing is dropped
    "any"       every cadence with a flag is dropped
    a number    is used as the bitmask

Cadences whose time or flux is not finite are always dropped.
"""
import io
from pathlib import Path

import numpy as np
import pandas as pd

FLUXES = ("PDCSAP_FLUX", "KSPSAP_FLUX", "FLUX_CORR", "DET_FLUX", "FLUX", "SAP_FLUX")  # the first that a file has is its default
KEPLER_MASK = 1 | 2 | 4 | 8 | 32 | 256 | 16384 | 65536 | 1048576
TESS_MASK = 1 | 2 | 4 | 8 | 16 | 32 | 128 | 512 | 16384


def unpack(source, name):
    """Read a FITS file (bytes or a path). Returns its rows and a description.

    The rows have TIME, QUALITY and every flux with its error, exactly as the pipeline wrote them. The description has the
    segment (quarter or sector), kepler (True or False), the names of the fluxes and cadence_s.
    """
    from astropy.io import fits

    with fits.open(io.BytesIO(source) if isinstance(source, bytes) else source, memmap=False) as hdus:
        first, second, data = hdus[0].header, hdus[1].header, hdus[1].data
        there = data.columns.names
        quality = next((c for c in ("QUALITY", "SAP_QUALITY") if c in there), None)
        rows = {"TIME": np.asarray(data["TIME"], np.float64),
                "QUALITY": np.asarray(data[quality], np.int32) if quality else np.zeros(len(data), np.int32)}
        fluxes = [c for c in FLUXES if c in there]
        for c in fluxes + [f"{c}_ERR" for c in fluxes] + ["FLUX_ERR"]:
            if c in there and c not in rows:
                rows[c] = np.asarray(data[c], np.float32)
        kepler = str(first.get("TELESCOP", "")).strip().lower() == "kepler"
        names = ("QUARTER", "SECTOR") if kepler else ("SECTOR", "QUARTER")
        segment, cadence = int(next((first[k] for k in names if k in first), -1)), second.get("TIMEDEL")
    return (pd.DataFrame(rows).assign(segment=np.int16(segment), file=name),
            dict(segment=segment, kepler=kepler, fluxes=fluxes, cadence_s=None if cadence is None else round(cadence * 86400, 1)))


def _mask(quality, name, kepler):
    """Which cadences the quality mask keeps."""
    if quality == "default":
        return KEPLER_MASK if kepler else TESS_MASK if name.startswith(("tess", "hlsp_tess-spoc")) else ~0
    return {"none": 0, "any": ~0}[quality] if quality in ("none", "any") else int(quality)


def clean(rows, about, name, flux_column=None, quality="default"):
    """The usable cadences of a file: a table with time, flux, flux_err and segment, in ppm of the median flux."""
    column = flux_column or next(iter(about["fluxes"]), None)
    if column not in about["fluxes"]:
        raise KeyError(f"{name}: no flux column {flux_column or FLUXES} (has {about['fluxes']})")
    error = next((c for c in (f"{column}_ERR", "FLUX_ERR") if c in rows and rows[c].notna().any()), None)
    t, f = rows["TIME"].to_numpy(np.float64), rows[column].to_numpy(np.float64)
    e = rows[error].to_numpy(np.float64) if error else np.full_like(f, np.nan)
    good = np.isfinite(t) & np.isfinite(f) & (rows["QUALITY"].to_numpy(np.int64) & _mask(quality, name, about["kepler"]) == 0)
    level = np.median(f[good]) if good.any() else np.nan
    out = pd.DataFrame({"time": t[good], "flux": (f[good] / level - 1) * 1e6, "flux_err": e[good] / abs(level) * 1e6,
                        "segment": np.full(good.sum(), about["segment"])})
    out.attrs = dict(file=name, flux_column=column)
    return out


def read(path, flux_column=None, quality="default"):
    """Read and clean a FITS light curve on disk."""
    name = Path(path).name
    return clean(*unpack(path, name), name, flux_column, quality)
