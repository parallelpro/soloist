"""Shared pieces of the folder mode of soloist.background, .pmodes, .gmodes and the steps after them.

Each step reads the folder of the step before and writes its own, one file per star plus a summary CSV:

    ps/<star>.psd.parquet --background--> bg/<star>.bg.parquet, bg/background_fits.csv, bg_plot/
                          --pmodes------> pmodes/pmodes_fits.csv, pmodes_plot/
                          --gmodes------> gmodes/gmodes_fits.csv, gmodes/modes/, gmodes_plot/

Common behaviour: star names like KIC757137 (a bare number gets the KIC prefix), --all = every
star in the input folder, -j N worker processes with one thread each, --skip-done to resume,
spectra loaded inside the workers (never all at once), the summary CSV rewritten every few
stars (rows of stars not refitted are kept), and the time per star reported at the end.
"""
import os
import time
from pathlib import Path

import pandas as pd


def star_name(s):
    """'757137' -> 'KIC757137'; names with a KIC / TIC prefix are kept."""
    s = str(s).strip()
    return s if s.upper().startswith(("KIC", "TIC")) else f"KIC{s}"


def stars_in(folder, suffix):
    """Star names of the files <folder>/<star><suffix>, sorted."""
    return sorted(f.name[: -len(suffix)] for f in Path(folder).glob(f"*{suffix}"))


def single_thread_env():
    """One thread per worker process (set before the pool is created; inherited by spawn).
    PJRT_NPROC sizes jax's CPU thread pool: without it XLA still spreads some compiled programs over several
    threads whatever XLA_FLAGS says (jax 0.12, soloist.background: CPU time 1.2-1.4x the wall time per worker,
    and slower fits with 8 workers)."""
    for k, v in (("OMP_NUM_THREADS", "1"), ("OPENBLAS_NUM_THREADS", "1"), ("MKL_NUM_THREADS", "1"),
                 ("VECLIB_MAXIMUM_THREADS", "1"), ("PJRT_NPROC", "1"),
                 ("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")):
        os.environ[k] = v


def merge_csv(path, rows, cols=None, key="star", sort=None, float_format="%.6g"):
    """Write rows into the CSV at path, replacing earlier rows of the same stars and keeping the
    others. Returns the path."""
    path = Path(path)
    new = pd.DataFrame(rows, columns=cols)
    if path.exists():
        old = pd.read_csv(path)
        if cols is not None:
            old = old.reindex(columns=cols)
        if len(new):
            old = old[~old[key].isin(new[key])]
        new = pd.concat([old, new], ignore_index=True) if len(new) else old
    if sort is not None and sort in new.columns:
        new = new.sort_values(sort)
    path.parent.mkdir(parents=True, exist_ok=True)
    new.to_csv(path, index=False, float_format=float_format)
    return path


CLEAR_EVERY = 20        # tasks between two clean-ups of a worker's jax compilation cache
STALL_S = float(os.environ.get("SOLOIST_STALL_S", 1800))   # no result from any worker for this long: give up on the rest
_n_tasks = 0


def _call(packed):
    """Worker side of run(): (index, fn, job) -> (index, fn(job)), with the jax compilation cache emptied every
    CLEAR_EVERY tasks. The jitted fit functions are recompiled for every new array shape (each star's number of
    peaks / bins) and jax keeps every compiled program: 6-10 MB per star in soloist.gmodes, which made a 10-worker
    run of 11,467 stars reach 24 GB after 3,400 stars. With the clean-up a worker stays at
    ~0.7 GB; results are unchanged (the next star with a known shape is compiled again, ~no extra time)."""
    global _n_tasks
    i, fn, job = packed
    out = fn(job)
    _n_tasks += 1
    if _n_tasks % CLEAR_EVERY == 0:
        import gc
        import sys
        if "jax" in sys.modules:
            sys.modules["jax"].clear_caches()
        gc.collect()
    return i, out


def _job_name(job, i):
    return job.get("star", f"job {i}") if isinstance(job, dict) else f"job {i}"


def run(fn, jobs, n_jobs=1, save=None, every=50, stall=None):
    """Apply fn to every job, serially or in a spawn pool of n_jobs single-threaded workers.

    fn(job) returns (row or None, message); the message is printed with a progress counter,
    rows are collected and save(rows) is called every `every` results and at the end.
    Returns (rows, failure messages, seconds).

    If no worker returns anything for `stall` seconds (default STALL_S = 30 min, or $SOLOIST_STALL_S) the jobs
    still out are given up and reported as failed, and the pool is terminated: a worker that hangs or dies never
    returns its job, and the pool would wait for it for ever (two of 3,431 gmodes fits hung in one run; both
    stars fit in seconds when run again). A rerun with --skip-done fits them."""
    t0 = time.time()
    rows, failed = [], []
    stall = STALL_S if stall is None else stall

    def take(k, row, msg):
        print(f"[{k}/{len(jobs)}] {msg}", flush=True)
        if row is None:
            failed.append(msg)
        else:
            rows.append(row)
        if save is not None and rows and k % every == 0:
            save(rows)

    if n_jobs > 1 and len(jobs) > 1:
        import multiprocessing as mp
        single_thread_env()
        out = set(range(len(jobs)))
        with mp.get_context("spawn").Pool(min(n_jobs, len(jobs))) as pool:
            results = pool.imap_unordered(_call, [(i, fn, job) for i, job in enumerate(jobs)])
            for k in range(1, len(jobs) + 1):
                try:
                    i, (row, msg) = results.next(timeout=stall)
                except mp.TimeoutError:
                    break
                out.discard(i)
                take(k, row, msg)
        for i in sorted(out):                               # the pool is terminated here (stuck workers killed)
            msg = f"{_job_name(jobs[i], i)} FAILED: no result (worker hung or died; nothing returned for {stall:.0f} s)"
            print(msg, flush=True)
            failed.append(msg)
    else:
        for k, job in enumerate(jobs, 1):
            take(k, *_call((k, fn, job))[1])
    if save is not None:
        save(rows)
    return rows, failed, time.time() - t0


def report(n_jobs_total, rows, failed, seconds, n_workers, out):
    print(f"\n{len(rows)} stars -> {out} in {seconds:.0f} s "
          f"({seconds / max(n_jobs_total, 1):.2f} s per star, {n_workers} worker(s))")
    if failed:
        print(f"{len(failed)} star(s) failed:")
        for msg in failed:
            print(f"  {msg}")
