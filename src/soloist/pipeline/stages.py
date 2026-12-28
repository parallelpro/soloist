"""How a stage is started.

Workflow: driver.py calls `execute` for every stage and batch of stars. Every stage has a folder with its name,
and in it stage.py with a function run(cfg, folder, targets). It gets the settings, the folder that knows all file names
(soloist.folder), and the stars with their starting values.
"""
import pickle
import subprocess
import sys
from dataclasses import fields
from importlib import import_module
from pathlib import Path

from ..folder import Folder, Target


def call(stage, cfg, folder, targets):
    """Run a stage in this process."""
    import_module(f"soloist.{stage}.stage").run(cfg, folder, targets)


def call_pickled(path):
    """Run a stage with arguments from a file. This is what the new process of `execute` does."""
    call(*pickle.loads(Path(path).read_bytes()))


def execute(stage, cfg, rows, out, scratch, log, current=()):
    """Run a stage for the stars in rows. Its results go below out. For current see soloist.folder.Folder.

    The fits run in a new Python process, which gives its memory back at the end and does no harm if it fails. The light curves are
    made in this process, so that the user sees their errors directly.
    """
    number = lambda value: float(value or "nan")
    targets = {star: Target(**{f.name: number(row[f.name]) for f in fields(Target)}) for star, row in rows.items()}
    job = stage, cfg, Folder.of(cfg, out, current), targets
    if stage == "lightcurves":
        call(*job)
        return
    path = scratch / "job.pkl"
    path.write_bytes(pickle.dumps(job))
    code = f"from soloist.pipeline.stages import call_pickled; call_pickled({str(path)!r})"
    print(f"{stage}: {len(targets)} stars", file=log, flush=True)
    result = subprocess.run([sys.executable, "-c", code], stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"{stage} exited with code {result.returncode}, see {log.name}")
