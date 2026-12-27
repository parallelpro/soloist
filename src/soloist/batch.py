"""Run one function on many stars, in parallel worker processes.

Workflow: used inside every stage. The stage prepares one job per star, this module runs the jobs, and the stage writes
the returned rows as its table.
"""
import multiprocessing as mp
import os
import time
import traceback


STALL_S = float(os.environ.get("SOLOIST_STALL_S", 1800))   # no result from any worker for this long: give up on the rest


def single_thread_env():
    """Limit numerical libraries to one thread. Called before the workers start, which inherit it."""
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[name] = "1"


def _call(packed):
    """Run one job in a worker. Returns its index, its row (None after an error) and a message."""
    i, fn, job = packed
    try:
        row, message = fn(job)
    except Exception as error:
        traceback.print_exc()
        row, message = None, f"{job['star']} FAILED: {error!r}"
    return i, row, message


def run(fn, jobs, workers=1, stall=STALL_S):
    """Run fn on every job and return the rows of those that worked, in the order of the jobs.

    fn(job) returns (row, message). A job is a dictionary with at least the name of the star. With one worker the jobs run
    in this process, otherwise in a pool of new processes with one thread each. A job that raises an error is reported and
    gets no row.

    A worker that hangs or dies never returns its job. If no worker returns anything for `stall` seconds (default 30 min,
    or $SOLOIST_STALL_S), the pool is stopped and the open jobs are reported as failed. This happened in 2 of 3,431 fits in
    one run, and both stars worked when they were run again.
    """
    if not jobs:
        return []
    start = time.time()
    rows, out = {}, set(range(len(jobs)))

    def take(i, row, message):
        out.discard(i)
        print(f"[{len(jobs) - len(out)}/{len(jobs)}] {message}", flush=True)
        if row is not None:
            rows[i] = row

    tasks = [(i, fn, job) for i, job in enumerate(jobs)]
    if workers > 1 and len(jobs) > 1:
        single_thread_env()
        with mp.get_context("spawn").Pool(min(workers, len(jobs))) as pool:
            results = pool.imap_unordered(_call, tasks)
            try:
                while out:
                    take(*results.next(timeout=stall))
            except mp.TimeoutError:                         # leaving the block terminates the stuck workers
                for i in sorted(out):
                    print(f"{jobs[i]['star']} FAILED: no result (worker hung or died; nothing returned for {stall:.0f} s)")
    else:
        for task in tasks:
            take(*_call(task))
    seconds = time.time() - start
    print(f"{len(rows)} of {len(jobs)} stars in {seconds:.1f} s ({seconds / len(jobs):.2f} s per star, {workers} workers)",
          flush=True)
    return [rows[i] for i in sorted(rows)]
