"""Record what every result was made from, and replace results safely.

Workflow: used by driver.py around every stage, and by project.py to check the results of earlier stages.

Records. Every star has one JSON file per stage, .checkpoints/<stage>/<star>.json. It holds the inputs (settings, starting
values, hashes of the files read, ids of the records of the earlier stages) and the products (rows and hashes of the files). A
result is valid as long as its products are unchanged, and up to date as long as its inputs are the same. As the id of a
record depends on its inputs, a change in an early stage shows in all later ones.

Safe replacement. While `publication` is active, the old files are kept in a backup, and a journal lists them. If the process
dies, `recover` puts them back at the start of the next run.
"""
import hashlib
import json
import os
import shutil
import tempfile
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

from ..config import after_fit, surface_rotation
from ..folder import TABLE, Folder
from .rows import read_rows


def digest(value):
    """Hash of a value that can be written as JSON."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def fingerprint(path):
    """Hash of the content of a file."""
    h = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def save(path, data):
    """Write a JSON file in one step, so that it is never half written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def tables(stage):
    """The result table of a stage, as a list. Empty for a stage without one."""
    return [TABLE[stage]] if stage in TABLE else []


def manifest(stage, star):
    """Path of the record of a star, relative to the output folder."""
    return Path(".checkpoints") / stage / (star + ".json")


def load(root, stage, star):
    """Read the record of a star, or {} if there is none. Refuses file names that do not belong to the star."""
    path = root / manifest(stage, star)
    if not path.exists():
        return {}
    record = json.loads(path.read_text())
    for rel in record["products"]["files"]:
        nested = stage == "peakbag" and Path(rel).parts[:3] == ("peakbag", "models", star)
        nested |= stage == "extensions" and Path(rel).parts[:3] == ("extensions", "models", star)
        nested |= stage == "explore" and Path(rel).parts[:2] == ("explore", star)
        if Path(rel).is_absolute() or ".." in Path(rel).parts or (not nested and star not in Path(rel).name):
            raise ValueError(f"invalid product name in {path}")
    return record


def dependencies(cfg):
    """The stages whose results each stage reads. Only the direct ones: their ids include all earlier ones."""
    spectra = ("lightcurves",) if cfg.pipeline.lightcurves else ()
    return {"lightcurves": (), "background": spectra, "collapse": ("background",), "evolution": ("collapse",), "explore": ("background",),
            "peakbag": ("explore",), "extensions": ("peakbag",), "sampling": ("extensions" if after_fit(cfg) else "peakbag",)}


def settings(cfg, stage):
    """The settings that the results of a stage depend on."""
    if stage == "extensions":
        return {name: asdict(section) for name, section in after_fit(cfg).items()}
    opts = {k: v for k, v in asdict(getattr(cfg, stage)).items() if not _beside(k)}
    if stage == "explore":
        opts["modes"] = asdict(cfg.modes)
    if stage == "background":
        opts["window"] = cfg.lightcurves.window
    if stage == "sampling":  # these select stars, as in eligible of the driver
        opts = {k: v for k, v in opts.items() if k not in ("enabled", "stars", "min_quality")}
    return opts


def _beside(name):
    """Whether a setting only decides which extra files or figures are kept."""
    return name.startswith("save_") or name == "corner"


def kept(cfg, stage):
    """The settings for the extra files and figures of a stage. A change repeats the stage, but its results stay valid."""
    return {k: v for k, v in asdict(getattr(cfg, stage)).items() if _beside(k)}


def cache_state(cfg, star):
    """Hash of the stored light curves of a star, to notice when they were refreshed. None for local light curves."""
    if cfg.lightcurves.input_dir:
        return None
    from ..lightcurves.mast import parse_target
    from ..lightcurves.store import store_path
    opt = cfg.lightcurves
    mission, ident = parse_target(star)
    store = store_path(mission, ident, None if opt.cadence == "auto" else opt.cadence, opt.pipelines)
    return {str(store): fingerprint(store)} if store.exists() else {}


def external(cfg, stage, star):
    """The files that a stage reads for a star and that no record of an earlier stage covers."""
    folder, package, files = Folder.of(cfg), Path(__file__).resolve().parents[1], []
    if stage == "explore":
        files.append(package / "explore/models.npz")
    if stage == "evolution":
        files.append(package / "evolution/evolution.npz")
        if cfg.evolution.model == "tess" or cfg.evolution.model == "auto" and star.startswith("TIC"):
            files.append(folder.spectrum(star))
            files.extend(f for f in [folder.lightcurve(star)] if f.is_file())
    if stage == "lightcurves" and cfg.lightcurves.input_dir:
        files.append(Path(cfg.lightcurves.input_dir) / f"{star}.lc.parquet")
    if stage in ("background", "collapse"):
        files.append(folder.spectrum(star))
    if stage == "background":
        if cfg.background.window_file:
            files.append(Path(cfg.background.window_file))
        if cfg.lightcurves.window:
            files.append(folder.window(star))
    if stage == "extensions" and (table := surface_rotation(cfg)):
        files.append(Path(table))
    return files


def parameters(stage, row):
    """The starting values of the target table that a stage uses."""
    keys = {"background": ["numax_start"], "collapse": ["dnu_start", "teff", "dnu_scan_range"]}
    return {k: row[k] for k in keys.get(stage, [])}


class Index:
    """Compares the records with the files on disk. Hashes and tables are read once, so make a new one after any change."""
    def __init__(self, cfg):
        self.cfg = cfg
        self.root = Path(cfg.project.output_dir)
        self.rows = {}
        self.hashes = {}
        self.checked = {}

    def stamp(self, path):
        """Hash of a file, computed once."""
        if path not in self.hashes:
            self.hashes[path] = fingerprint(path)
        return self.hashes[path]

    def products(self, stage, star, files):
        """The products of a stage for a star as they are now: its rows and the hashes of its files."""
        rows = {}
        for path in tables(stage):
            if path not in self.rows:
                file = self.root / path
                self.rows[path] = read_rows(file) if file.exists() else {}
            row = self.rows[path].get(star, {})
            rows[str(path)] = {k: v for k, v in row.items() if v}
        return dict(rows=rows, files={f: self.stamp(self.root / f) for f in files})

    def inputs(self, stage, star, row):
        """The inputs of a stage for a star as they are now."""
        return dict(settings=settings(self.cfg, stage), parameters=parameters(stage, row),
                    files={str(p): self.stamp(p) for p in external(self.cfg, stage, star)},
                    parents={s: load(self.root, s, star).get("id") for s in dependencies(self.cfg)[stage]})

    def valid(self, stage, star, record):
        """Whether the products in a record are still unchanged on disk."""
        if not record:
            return False
        try:
            if stage == "lightcurves" and record.get("cache") != cache_state(self.cfg, star):
                return False
            return record["products"] == self.products(stage, star, record["products"]["files"])
        except FileNotFoundError:
            return False

    def verify(self, stage, star, row):
        """Check that the results of a stage, and of all stages before it, are there, unchanged and up to date. Raises an error if not."""
        if (stage, star) in self.checked:
            return
        record = load(self.root, stage, star)
        if not record:
            raise ValueError(f"{star}: no results of {stage}, run this stage before")
        if not self.valid(stage, star, record):
            raise ValueError(f"{star}: missing or changed {stage} products or provenance, rerun {stage}")
        for dep in dependencies(self.cfg)[stage]:
            self.verify(dep, star, row)
        if record["status"] == "skipped":
            inputs = dict(skipped=True, settings=settings(self.cfg, stage),
                          parents={s: load(self.root, s, star).get("id") for s in dependencies(self.cfg)[stage]})
        else:
            inputs = self.inputs(stage, star, row)
        if digest(inputs) != digest(record["inputs"]):
            raise ValueError(f"{star}: stale {stage} inputs or settings, rerun {stage}")
        self.checked[stage, star] = True


def recover(root):
    """Put the old files back if an earlier run died while it was replacing them."""
    journal = root / ".publishing.json"
    if not journal.exists():
        return
    record = json.loads(journal.read_text())
    backup = root / record["backup"]
    for name in record["paths"]:
        old, dest = backup / name, root / name
        if old.exists():
            # Keep the backup until every file has been restored.
            tmp = dest.with_name(dest.name + ".recover")
            shutil.copyfile(old, tmp)
            tmp.replace(dest)
        else:
            dest.unlink(missing_ok=True)
    journal.unlink()
    shutil.rmtree(backup)


@contextmanager
def publication(root, paths):
    """Context in which the files `paths` may be replaced. After an error the old ones are put back.

    Files must be replaced or removed, never written in place: the backup consists of links to the old files.
    """
    backup = Path(tempfile.mkdtemp(dir=root, prefix=".rollback-"))
    journal = root / ".publishing.json"
    try:
        for rel in paths:
            if (root / rel).is_file():
                (backup / rel).parent.mkdir(parents=True, exist_ok=True)
                os.link(root / rel, backup / rel)
        save(journal, dict(backup=backup.name, paths=sorted(map(str, paths))))
        yield
        journal.unlink()
    except BaseException:
        recover(root)
        raise
    finally:
        if not journal.exists():
            shutil.rmtree(backup, ignore_errors=True)
