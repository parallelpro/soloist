"""Keep the light curves of a star on disk: one parquet file with the raw columns of all its FITS files.

Workflow: stage lightcurves, between the download and the cleaning. A star that is complete on disk is not downloaded
again. Because the columns are raw, another flux column or quality mask needs no download either.

Each file also lists what MAST has of the star (`expected`) and describes what arrived (`files`), so it is known whether
it is complete. Old data are kept until everything that MAST lists has arrived.
"""
import json
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from .mast import AUTHORS, DEFAULT_CADENCE, target_name

CACHE = Path(os.environ.get("SOLOIST_LC_CACHE", Path.home() / ".cache" / "soloist" / "lightcurves"))


def store_path(mission, ident, cadence=None, authors=AUTHORS, cache=CACHE):
    """Path of the file of a star: <cache>/<mission>/<id>_<selection>.parquet."""
    selection = cadence or DEFAULT_CADENCE[mission]
    if mission == "tess":
        selection += "_" + "-".join(a.upper() for a in authors)
    return Path(cache) / mission / f"{ident}_{selection}.parquet"


def is_complete(path):
    """Whether the file of a star has everything that MAST listed. Reads only the metadata."""
    import pyarrow.parquet as pq

    if not path.exists():
        return False
    about = json.loads(pq.read_metadata(path).metadata.get(b"PANDAS_ATTRS", b"{}"))
    return bool(about.get("expected")) and set(about["expected"]) <= set(about.get("files", {}))


@dataclass
class Raw:
    """The raw data of a star: all rows, a description of every file, and the names listed by MAST (None if never asked)."""
    rows: pd.DataFrame | None = None
    files: dict = field(default_factory=dict)
    expected: list | None = None

    @classmethod
    def load(cls, path):
        """Read the file of a star, or start with nothing if there is none."""
        if path is None or not path.exists():
            return cls()
        rows = pd.read_parquet(path)
        return cls(rows, rows.attrs.get("files", {}), rows.attrs.get("expected"))

    def add(self, listed, arrived):
        """Add files that arrived, {name: (rows, description)}, and take over the present list of MAST."""
        self.expected = sorted(f["file"] for f in listed)
        for f in listed:
            if f["file"] in arrived:
                rows, about = arrived[f["file"]]
                self.rows = rows if self.rows is None else pd.concat([self.rows.astype({"file": str}), rows], ignore_index=True)
                self.files = self.files | {f["file"]: about | {"url": f["url"], "author": f["author"]}}
        if self.expected and set(self.expected) <= set(self.files):  # files that MAST has replaced
            self.files = {name: self.files[name] for name in self.expected}
            self.rows = self.rows[self.rows["file"].isin(self.expected)].reset_index(drop=True)

    def save(self, path, mission, ident):
        """Write the file of a star."""
        if self.rows is None:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        rows = self.rows.astype({"file": "category"})
        rows.attrs = dict(name=target_name(mission, ident), mission=mission, id=ident, files=self.files, expected=self.expected)
        temporary = path.with_name(f"{path.name}.part{os.getpid()}-{threading.get_ident()}")
        rows.to_parquet(temporary, index=False)
        temporary.replace(path)
