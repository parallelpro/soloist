"""Mixed-mode asymptotic fits for a whole catalogue of Kepler red giants.

For every star of the catalogue that has a background-normalised spectrum <KIC>.seis, run soloist.pmodes (Δν, ε,
δν02) and soloist.gmodes (ΔΠ1, ε_g, q, d01, δν_rot) and collect one row per star.

    python -m soloist.catalog -j 8                 # Yu et al. (2018), all stars
    python -m soloist.catalog --n 200              # a random 200 first
    python -m soloist.catalog --stars 757137 892010
    python -m soloist.catalog --retry-failed       # redo the stars that failed

The run can be stopped and restarted: stars already in the output table are skipped (--force redoes them), and
the table is rewritten every --save-every stars. The p-mode results are taken from the output table or from the
cache of soloist.validate when they exist, so a rerun of the mixed-mode fits alone is much faster.

Default input: catalog/yu+2018.csv (columns KIC, numax, Delnu, Phase, ...) and Spectra16000/ under $SOLOIST_DB
(see soloist.project). Output: mixed_asymp_yu18/yu18_fits.csv in the project folder, with the columns of
soloist.gmodes (see its docstring for the flags), the p-mode values (columns *_step3), the catalogue's own numax,
Δν, evolutionary phase and mass, and the published ΔΠ1 of Vrard et al. (2016), Mosser et al. (2024) and Li et al.
(2024) where the star has one.
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import validate as va
from .project import ROOT, DB

CATALOG = DB / "catalog" / "yu+2018.csv"
OUT = ROOT / "mixed_asymp_yu18"
STEP3_CACHE = ROOT / "mixed_asymp_validation" / "step3_cache.csv"


def load_catalog(path):
    """KIC, numax, delta_nu and whatever else the table has (kept with a cat_ prefix)."""
    t = pd.read_csv(path)
    ren = {"Delnu": "delta_nu", "Dnu": "delta_nu", "dnu": "delta_nu"}
    t = t.rename(columns={k: v for k, v in ren.items() if k in t.columns})
    for col in ("delta_Pi", "q", "eps_g_ref", "d01_ref", "rot_ref", "inclination"):
        t[col] = np.nan                                              # no reference values: run_one only reads them for figures
    return t


def references():
    """Published ΔΠ1 per KIC from the three catalogues used for validation."""
    c = DB / "catalog"
    out = None
    for name, file, col, kw in (("vrard16", "vrard+16.csv", "DPi1", {}), ("mosser24", "mosser24-rot-rc.csv", "DPi1", {}),
                                ("li24", "lig2024.csv", "delta_Pi", dict(sep=";"))):
        if not (c / file).exists():
            continue
        t = pd.read_csv(c / file, **kw)
        kic = [k for k in t.columns if k.upper() == "KIC"][0]
        t = t[[kic, col]].rename(columns={kic: "KIC", col: f"dpi_{name}"}).replace(9999.0, np.nan).drop_duplicates("KIC")
        out = t if out is None else out.merge(t, on="KIC", how="outer")
    return out


def save(rows, cat, path):
    df = pd.DataFrame(rows)
    keep = [c for c in ("KIC", "Phase", "NoCorM", "Kpmag", "QLen", "numax", "delta_nu") if c in cat.columns]
    extra = cat[keep].rename(columns={"numax": "numax_cat", "delta_nu": "dnu_cat", "Phase": "phase_cat", "NoCorM": "mass_cat"})
    df = df.drop(columns=[c for c in extra.columns if c != "KIC" and c in df.columns]).merge(extra, on="KIC", how="left")
    ref = references()
    if ref is not None:
        df = df.drop(columns=[c for c in ref.columns if c != "KIC" and c in df.columns]).merge(ref, on="KIC", how="left")
    tmp = path.with_suffix(".tmp.csv")
    df.sort_values("KIC").to_csv(tmp, index=False)
    os.replace(tmp, path)                                            # never leave a half-written table


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--catalog", default=str(CATALOG))
    p.add_argument("--spectra", default=str(va.SPECTRA))
    p.add_argument("--tag", default="yu18", help="output file prefix")
    p.add_argument("--out", default=str(OUT), help="output folder")
    p.add_argument("--n", type=int, default=None, help="only this many stars (random)")
    p.add_argument("--stars", nargs="+", default=None, help="specific KIC numbers")
    p.add_argument("--seed", type=int, default=1, help="order of the stars")
    p.add_argument("-j", "--jobs", type=int, default=8)
    p.add_argument("--force", action="store_true", help="redo stars already in the table")
    p.add_argument("--retry-failed", action="store_true", help="redo the stars whose fit failed")
    p.add_argument("--save-every", type=int, default=100)
    args = p.parse_args()

    out_dir = Path(args.out); out_dir.mkdir(exist_ok=True)
    path = out_dir / f"{args.tag}_fits.csv"
    cat = load_catalog(args.catalog)
    cat = cat[[os.path.exists(Path(args.spectra) / f"{k}.seis") for k in cat["KIC"]]]
    cat = cat.sample(frac=1.0, random_state=args.seed)               # random order: a partial table is representative
    if args.stars:
        cat = cat[cat["KIC"].isin([int(s) for s in args.stars])]
    elif args.n:
        cat = cat.iloc[:args.n]

    done = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=["KIC"])
    failed = done["KIC"][done["error"].notna()] if "error" in done else pd.Series([], dtype=int)
    skip = set() if args.force else set(done["KIC"]) - (set(failed) if args.retry_failed else set())
    todo = cat[~cat["KIC"].isin(skip)]
    rows = done[~done["KIC"].isin(todo["KIC"])].to_dict("records")
    print(f"{len(cat)} stars with spectra, {len(cat) - len(todo)} already done, {len(todo)} to do")
    if not len(todo):
        return

    # step-3 results: from this table first, then from the validation cache
    cache = {}
    if STEP3_CACHE.exists():
        cache.update(pd.read_csv(STEP3_CACHE).set_index("KIC").to_dict("index"))
    if "dnu_step3" in done:
        ok = done[done["dnu_step3"].notna()].set_index("KIC")
        cache.update(ok[["dnu_step3", "eps_step3", "d02_step3", "flag_step3"]].to_dict("index"))

    def cached(kic):
        c = cache.get(kic)
        if c is None or not np.isfinite(c["dnu_step3"]):
            return None
        return dict(dnu=c["dnu_step3"], eps=c["eps_step3"], d02=c["d02_step3"],
                    flag=c["flag_step3"] if isinstance(c["flag_step3"], str) else "")

    jobs = [(row, args.spectra, None, "step3", {}, cached(int(row["KIC"]))) for _, row in todo.iterrows()]
    t0 = time.time()
    n_fail = 0

    def take(k, out):
        nonlocal n_fail
        rows.append(out)
        n_fail += "error" in out
        if (k + 1) % args.save_every == 0 or k + 1 == len(jobs):
            save(rows, cat, path)
            el = time.time() - t0
            print(f"  {k + 1}/{len(jobs)}  {el / 60:.0f} min, {el / (k + 1):.2f} s per star, {n_fail} failed, "
                  f"about {el / (k + 1) * (len(jobs) - k - 1) / 60:.0f} min left", flush=True)

    if args.jobs > 1 and len(jobs) > 1:
        import multiprocessing as mp
        for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
            os.environ[v] = "1"
        os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
        with mp.get_context("spawn").Pool(args.jobs) as pool:
            for k, out in enumerate(pool.imap_unordered(va.run_one, jobs)):
                take(k, out)
    else:
        for k, job in enumerate(jobs):
            take(k, va.run_one(job))
    print(f"wrote {path}  ({(time.time() - t0) / 60:.0f} min)")


if __name__ == "__main__":
    main()
