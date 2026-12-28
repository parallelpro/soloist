"""Run an inlist: every stage in batches of stars, with a record of what every result was made from.

Workflow: the top level of a run. soloist.cli calls `run`. project.py reads the inlist and checks it, stages.py runs a stage,
provenance.py keeps the records, summary.py makes the final table.

For every stage and batch, `checkpoint` does this:

    1. Pick the stars that the earlier stages could fit, and check that the earlier results are unchanged.
    2. On resume, leave out the stars whose results are still valid.
    3. Run the stage in a temporary folder.
    4. Check that every star has a row and all its files, and that no input changed meanwhile.
    5. Move the results into the output folder, remove the results of later stages that are now out of date, and write a
       record for every star.

So a run that breaks off leaves only complete results behind. Rows of other stars keep their exact digits.
"""
import hashlib
import json
import platform
import re
import shlex
import shutil
import tempfile
import time
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

from .. import __version__, compiled
from ..config import render
from ..folder import TABLE, files, required
from .project import plan, resolve
from .provenance import Index, cache_state, dependencies, digest, kept, load, manifest, publication, recover, save, settings, tables
from .rows import read_rows, write_rows
from .stages import execute
from .summary import QUALITIES, collect, outcome, summarize


def versions():
    """Versions of soloist, Python and the packages it needs, what runs the inner loops, and a hash of the source code."""
    info = dict(soloist=__version__, python=platform.python_version(), kernels="Fortran" if compiled.library else "numpy")
    for name in ("numpy", "scipy", "pandas", "pyarrow", "astropy", "matplotlib"):
        try:
            info[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    package = Path(__file__).resolve().parents[1]
    info["source"] = digest({str(f.relative_to(package)): hashlib.sha256(f.read_bytes()).hexdigest()
                             for pattern in ("*.py", "*.f90") for f in package.rglob(pattern)})
    return info


def eligible(stage, cfg, root, stars):
    """The stars that a stage can work on: those that the stage before could fit and that the inlist selects."""
    for before in dependencies(cfg)[stage]:
        if before in TABLE:
            rows = read_rows(root / TABLE[before]) if (root / TABLE[before]).exists() else {}
            stars = [s for s in stars if s in rows and rows[s].get("flag") != "not_fitted"]
    if stage == "peakbag" and stars:
        background, opt = read_rows(root / TABLE["background"]), cfg.peakbag
        stars = [s for s in stars if opt.numax_min <= float(background[s]["numax"]) <= (opt.numax_max or float("inf"))]
    if stage == "sampling" and stars:
        opt = cfg.sampling
        good = opt.stars or collect(root).query("quality in @enough", local_dict=dict(enough=QUALITIES[opt.min_quality])).index
        stars = [s for s in stars if s in good]
    return stars


def old_files(root, stage, star):
    """Files of a star from an earlier run, even if that run left no record."""
    previous = load(root, stage, star).get("products", {}).get("files", {})
    return {*files(stage, star), *map(Path, previous)}


def complete(work, stage, stars):
    """Check that a stage left a row and all files for each of these stars."""
    if stage in TABLE:
        rows = read_rows(work / TABLE[stage]) if (work / TABLE[stage]).exists() else {}
    else:
        rows = dict.fromkeys(stars, {})
    if set(rows) - set(stars):
        raise RuntimeError(f"{stage}: unexpected output stars")
    if missing := [s for s in stars if s not in rows]:
        raise RuntimeError(f"{stage}: {len(missing)} missing results, including {missing[:5]}")
    for s in stars:
        for path in required(stage, s, rows[s]):
            if not (work / path).is_file():
                raise RuntimeError(f"missing {path.name}")


def publish(root, work, stage, group, active):
    """Move the results of a batch into the output folder. Returns the names of the files, without the tables.

    The rows of other stars stay as they are, digit by digit. Old files and rows of this batch that have no successor go to
    .runs/retired-*, so that nobody takes them for current results.
    """
    complete(work, stage, active)
    # A changed model or selection can leave old mode lists.
    # Retire those files with their old rows so they cannot be mistaken for current fits.
    retired = root / ".runs" / ("retired-" + work.parent.name)
    for s in group:
        for rel in old_files(root, stage, s):
            if (root / rel).exists() and not (work / rel).exists():
                (retired / rel).parent.mkdir(parents=True, exist_ok=True)
                (root / rel).replace(retired / rel)
                if not any((root / rel).parent.iterdir()):
                    (root / rel).parent.rmdir()
    pending = []
    for rel in tables(stage):
        old, new = root / rel, work / rel
        if not old.exists() and not new.exists():
            continue
        rows = read_rows(old) if old.exists() else {}
        incoming = read_rows(new) if new.exists() else {}
        if set(incoming) - set(active):
            raise RuntimeError(f"unexpected stars in {rel}")
        removed = [rows[s] for s in group if s in rows and s not in incoming]
        if removed:
            write_rows(retired / rel, removed)
        for s in group:
            rows.pop(s, None)
        rows.update(incoming)
        if rows:
            write_rows(new, list(rows.values()))
        else:
            pending.append(old)
    published = []
    for f in work.rglob("*"):
        if f.is_file():
            rel = f.relative_to(work)
            dest = root / rel
            dest.parent.mkdir(exist_ok=True, parents=True)
            f.replace(dest)
            if rel not in tables(stage):
                published.append(str(rel))
    for path in pending:
        path.unlink(missing_ok=True)
    return published


def affected(cfg, stage):
    """A stage and all later stages whose results become out of date when it is repeated."""
    result = [stage]
    for name, parents in dependencies(cfg).items():
        if (stage == "lightcurves" and name == "background") or set(parents).intersection(result):
            result.append(name)
    return result


def coverage_of(path):
    """Which files of a light curve were expected and received, from the metadata of its spectrum."""
    import pyarrow.parquet as pq
    attrs = json.loads(pq.read_metadata(path).metadata.get(b"PANDAS_ATTRS", b"{}"))
    return attrs.get("coverage", {})


def checkpoint(root, cfg, stage, group, rows, resume, software, log, history):
    """Run one stage on one batch of stars, see the top of this file.

    Returns the stars that were run, those whose results were reused, and the record of every star.
    """
    active = eligible(stage, cfg, root, [s for s in group if s in rows])
    index = Index(cfg)
    inputs, keys, results, reused, current, records = {}, {}, {}, [], [], {}
    for s in group:
        if s in active:
            inputs[s] = index.inputs(stage, s, rows[s])
            for parent, identity in inputs[s]["parents"].items():
                if not identity or not index.valid(parent, s, load(root, parent, s)):
                    raise ValueError(f"{s}: missing or changed {parent} prerequisites")
        else:
            inputs[s] = dict(skipped=True, settings=settings(cfg, stage),
                             parents={dep: load(root, dep, s).get("id") for dep in dependencies(cfg)[stage]})
        keys[s] = digest([software, inputs[s], kept(cfg, stage)])
        results[s] = digest([software, inputs[s]])
        old = load(root, stage, s)
        coverage = old.get("coverage", {})
        incomplete = coverage and not (coverage.get("complete") and coverage.get("verified"))
        refresh = stage == "lightcurves" and (cfg.lightcurves.refresh or incomplete and not cfg.lightcurves.offline)
        if resume and not refresh and old.get("results") == results[s] and index.valid(stage, s, old):
            if old["key"] == keys[s]:
                reused.append(s)
                records[s] = old
            else:
                current.append(s)
    changed = [s for s in group if s not in reused]
    todo = [s for s in active if s not in reused]
    if changed:
        with tempfile.TemporaryDirectory(dir=root, prefix=".batch-") as tmp:
            scratch = Path(tmp)
            work = scratch / "out"
            work.mkdir()
            if todo:
                execute(stage, cfg, {s: rows[s] for s in todo}, work, scratch, log, current)
            # Reject a spectrum swapped while a fit was running.
            after = Index(cfg)
            for s in todo:
                intact = all(after.valid(parent, s, load(root, parent, s)) for parent in inputs[s]["parents"])
                if not intact or digest(inputs[s]) != digest(after.inputs(stage, s, rows[s])):
                    raise RuntimeError(f"{s}: {stage} inputs changed during execution")
            stages = affected(cfg, stage)
            paths = {f.relative_to(work) for f in work.rglob("*") if f.is_file()}
            for name in stages:
                paths.update(tables(name))
                for s in changed:
                    paths.add(manifest(name, s))
                    paths.update(old_files(root, name, s))
            with publication(root, paths):
                published = publish(root, work, stage, changed, todo)
                for name in stages[1:]:
                    empty = scratch / name
                    empty.mkdir()
                    publish(root, empty, name, changed, [])
                    for s in changed:
                        (root / manifest(name, s)).unlink(missing_ok=True)
                result = Index(cfg)
                for s in changed:
                    owned = [f for f in published if re.search(rf"{s}(?![0-9])", str(f))]
                    products = result.products(stage, s, owned)
                    record = dict(star=s, stage=stage, key=keys[s], results=results[s], inputs=inputs[s], products=products,
                                  history=str(history), status="complete" if s in todo else "skipped",
                                  id=digest([keys[s], products, history.name]))
                    if stage == "lightcurves" and s in todo:
                        record["cache"] = cache_state(cfg, s)
                        record["coverage"] = coverage_of(root / files(stage, s)[0])
                    save(root / manifest(stage, s), record)
                    records[s] = record
    # Archive per-star settings and parent IDs even for a run that reused some fits.
    for star, record in records.items():
        save(history / stage / (star + ".json"), record)
    return todo, [s for s in active if s in reused], records


def run(path="inlist.toml", *, overrides=(), selected=(), only=None, resume=False):
    """Run the stages of an inlist. The command line is a thin layer over this function.

    overrides are settings that replace those of the inlist ("section.name=value"), selected the names of the stars to run, only
    the one stage to run. resume keeps the results that are still valid.
    """
    path = Path(path).resolve()
    cfg = resolve(path, overrides)
    root = Path(cfg.project.output_dir)
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".run.lock").open("a") as lock:
        import fcntl
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"another run is writing {root}") from None
        recover(root)
        stages, rows = plan(cfg, selected, only)
        return _run(path, cfg, root, stages, rows, resume, overrides, selected, only)


def _run(path, cfg, root, stages, rows, resume, overrides, selected, only):
    """The run itself, once the settings are checked and the output folder is locked."""
    start = datetime.now(timezone.utc)
    history = root / ".runs" / start.strftime("%Y%m%dT%H%M%S.%fZ")
    history.mkdir(parents=True)
    (root / ".checkpoints").mkdir(exist_ok=True)
    original = history / "inlist.original.toml"
    shutil.copyfile(path, original)
    resolved = history / "inlist.resolved.toml"
    resolved.write_text(render(cfg), encoding="utf-8")
    shutil.copyfile(cfg.project.targets, history / "targets.csv")
    for f in (original, resolved):
        if root / f.name != path:
            shutil.copyfile(f, root / f.name)
    stars = list(rows)
    (root / "summary.csv").unlink(missing_ok=True)  # rebuilt from the tables when the run completes
    # Replay from the archived target table even after the project CSV changes.
    replay = ["soloist", "run", str(resolved), "--set", "project.targets=" + json.dumps(str(history / "targets.csv"))]
    if only:
        replay += ["--only", only]
    if selected:
        for star in stars:
            replay += ["--star", star]
    state = dict(name=cfg.project.name, start=start.isoformat(), versions=versions(), inlist=str(path),
                 replay=shlex.join(replay),
                 history=str(history), overrides=list(overrides), resume=resume, targets=stars,
                 status="running", stages={s: dict(status="pending") for s in stages})

    def update():
        save(history / "run_info.json", state)
        save(root / "run_info.json", state)

    size = cfg.project.batch_size
    with (root / "run.log").open("a", encoding="utf-8") as log:
        def report(msg):
            print(msg, flush=True)
            print(msg, file=log, flush=True)

        report(f"{start.isoformat()} {cfg.project.name} ({len(stars)} targets), {history}")
        print("Replay:", state["replay"], file=log, flush=True)
        update()
        try:
            for stage in stages:
                t0 = time.monotonic()
                entry = state["stages"][stage]
                entry.update(status="running", processed=0, reused=0, skipped=[])
                update()
                report(f"{stage} started")
                for i in range(0, len(stars), size):
                    group = stars[i:i+size]
                    todo, reused, records = checkpoint(root, cfg, stage, group, rows, resume,
                                                       state["versions"], log, history)
                    entry["processed"] += len(todo)
                    entry["reused"] += len(reused)
                    entry["skipped"].extend(sorted(set(group) - set(todo) - set(reused)))
                    if stage == "lightcurves":
                        entry.setdefault("partial", []).extend(s for s, r in records.items()
                                                               if r.get("coverage", {}).get("complete") is False)
                    update()
                seconds = time.monotonic() - t0
                entry.update(status="complete", seconds=seconds)
                cost = f", {seconds / entry['processed']:.2f} s/star" if entry["processed"] else ""
                report(f"{stage} completed in {seconds:.1f} s{cost}, {entry['processed']} processed, "
                       f"{entry['reused']} reused, {len(entry['skipped'])} skipped")
                update()
            state["summary"] = outcome(root, summarize(root))
            state["status"] = "complete"
            report(state["summary"])
        except BaseException as e:
            state.update(status="failed", error=repr(e))
            entry.update(status="failed")
            report(f"{stage} failed: {e}. See {log.name}")
            raise
        finally:
            state["end"] = datetime.now(timezone.utc).isoformat()
            update()
    return state
