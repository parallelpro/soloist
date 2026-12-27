"""Work out what a run has to do, and check it before anything starts.

Workflow: the first step of a run. driver.py calls `resolve` for the settings and `plan` for the stages and stars. The
command `soloist check` stops after this step.
"""
from dataclasses import replace
import csv
import math
from pathlib import Path

from ..config import after_fit, load, surface_rotation
from ..folder import STAGES, TABLE, Folder, star_name
from .provenance import Index, dependencies


def resolve(path, overrides):
    """Read the settings of an inlist. Paths relative to the inlist become absolute."""
    cfg = load(path, overrides)
    base = Path(path).resolve().parent

    def absolute(s):
        return str((base / Path(s).expanduser()).resolve()) if s else ""

    p, tilt = cfg.project, cfg.extensions.core_env_misalignment
    return replace(cfg,
                   project=replace(p, targets=absolute(p.targets), output_dir=absolute(p.output_dir),
                                   spectra_dir=absolute(p.spectra_dir)),
                   lightcurves=replace(cfg.lightcurves, input_dir=absolute(cfg.lightcurves.input_dir)),
                   sampling=replace(cfg.sampling, stars=tuple(star_name(s, cfg.lightcurves.mission) for s in cfg.sampling.stars)),
                   background=replace(cfg.background, window_file=absolute(cfg.background.window_file)),
                   extensions=replace(cfg.extensions, core_env_misalignment=replace(tilt, rotation_csv=absolute(tilt.rotation_csv))))


def targets(cfg):
    """Read the target table: a row of starting values for every star, as text, empty where unknown."""
    path = Path(cfg.project.targets)
    if not path.is_file():
        raise ValueError(f"there is no target table {path}. It is a CSV with the columns star and numax_start (μHz), one row per star")
    mission, cadence = cfg.lightcurves.mission, cfg.lightcurves.cadence
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        columns = reader.fieldnames or []
        name = next((k for k in ("star", "KIC", "TIC") if k in columns), None)
        if not name:
            raise ValueError(f"the target table needs a column star, KIC or TIC. It has {', '.join(columns) or 'none'}")
        for old in ("numax", "dnu"):
            if old in columns and f"{old}_start" not in columns:
                raise ValueError(f"the column {old} of the target table is now called {old}_start")
        rows = {}
        for row in reader:
            ident = (row[name] or "").strip()
            star = star_name(name + ident if name != "star" and ident.isdigit() else ident, mission)
            if star in rows:
                raise ValueError(f"duplicate target {star}")
            if cadence != "auto" and cadence.startswith("fast") != star.startswith("TIC"):
                raise ValueError(f"{star} conflicts with cadence {cadence}")
            rows[star] = dict(star=star, **{key: _start(star, key, row.get(key)) for key in ("numax_start", "dnu_start", "teff", "dnu_range")})
            rows[star]["dnu_range"] = rows[star]["dnu_range"] or cfg.collapse.dnu_range
    if not rows:
        raise ValueError(f"no targets in {path}")
    return rows


def _start(star, key, text):
    """A value of the target table exactly as it is written there, or empty."""
    text = (text or "").strip()
    if not text or text.lower() == "nan":
        return ""
    limit, expected = (1, "a fraction below one") if key == "dnu_range" else (math.inf, "a positive number")
    try:
        good = 0 < float(text) < limit
    except ValueError:
        good = False
    if not good:
        raise ValueError(f"{star}: {key} is {text} in the target table, expected {expected}")
    return text


def plan(cfg, selected=(), only=None):
    """The stages of a run and the rows of its stars, after checking that everything they need is there."""
    stages, everyone = _stages(cfg, only), targets(cfg)
    names = [star_name(s, cfg.lightcurves.mission) for s in selected] or list(everyone)
    if unknown := {*names, *(cfg.sampling.stars if "sampling" in stages else ())} - everyone.keys():
        raise ValueError(f"not in the target table: {', '.join(sorted(unknown))}")
    rows = {s: everyone[s] for s in names}
    _check_starts(cfg, stages, rows)
    _check_output(cfg, stages)
    for path in _inputs(cfg, stages, rows):
        if not path.is_file():
            raise ValueError(f"missing input {path}")
    _check_earlier(cfg, stages, rows)
    return stages, rows


def _stages(cfg, only):
    """The stages that are switched on, or the only one asked for."""
    on = {s: getattr(cfg.pipeline, s, cfg.pipeline.peakbag) for s in STAGES}
    on["extensions"] &= bool(after_fit(cfg))  # Level 2 runs once any of its effects is switched on.
    on["sampling"] &= cfg.sampling.enabled
    if only == "extensions" and not after_fit(cfg):
        raise ValueError("switch on at least one effect, as in [extensions.acoustic_glitch] with enabled = true")
    if only == "sampling" and not cfg.sampling.enabled:
        raise ValueError("switch on [sampling] with enabled = true")
    stages = [s for s in STAGES if (s == only if only else on[s])]
    if not stages:
        raise ValueError(f"choose at least one stage of {', '.join(STAGES)}")
    return stages


def _check_starts(cfg, stages, rows):
    """Every star needs a starting νmax, unless locate finds it in the spectrum."""
    if "background" in stages and cfg.background.numax_start == "targets":
        if missing := [s for s, row in rows.items() if not row["numax_start"]]:
            raise ValueError('background needs numax_start in the target table, or background.numax_start = "locate". '
                             f"It is missing for {', '.join(missing[:5])}{' ...' if len(missing) > 5 else ''}")


def _check_output(cfg, stages):
    """A run must not overwrite its own input, or the results of a run that broke off."""
    root = Path(cfg.project.output_dir)
    if Path(cfg.project.targets) in {root / p for p in (*TABLE.values(), "summary.csv")}:
        raise ValueError("the target table would be overwritten, choose a separate output folder")
    if "lightcurves" in stages and cfg.lightcurves.input_dir and cfg.lightcurves.save_lightcurves:
        if Path(cfg.lightcurves.input_dir) == root / "lightcurves":
            raise ValueError("choose a separate output directory to preserve the input light curves")
    if (root / ".publishing.json").exists():
        raise ValueError("incomplete publication, resume to recover the previous products")


def _inputs(cfg, stages, stars):
    """The files from outside the run that its stages read."""
    folder = Folder.of(cfg)
    if "lightcurves" in stages:
        if cfg.lightcurves.input_dir:
            yield from (Path(cfg.lightcurves.input_dir) / f"{s}.lc.parquet" for s in stars)
    elif {"background", "collapse"}.intersection(stages):
        yield from map(folder.spectrum, stars)
        if "background" in stages and cfg.lightcurves.window:
            yield from map(folder.window, stars)
    if "background" in stages and cfg.background.window_file:
        yield Path(cfg.background.window_file)
    if "extensions" in stages and (table := surface_rotation(cfg)):
        yield Path(table)


def _check_earlier(cfg, stages, rows):
    """If a stage is not repeated, its results must be there and belong to the present settings."""
    index, parents = Index(cfg), dependencies(cfg)
    for stage in stages:
        for parent in parents[stage]:
            if parent in stages:
                continue
            before = parent
            while parents[before]:
                before, = parents[before]
                if before in stages:
                    raise ValueError(f"{stage} requires {parent} after {before}, enable intermediate stages")
            for star, row in rows.items():
                index.verify(parent, star, row)
