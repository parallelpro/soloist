"""Validate soloist.gmodes against published mixed-mode parameters.

    python -m soloist.validate --n 100            # random subset of Li+2024
    python -m soloist.validate --all -j 8         # whole catalogue
    python -m soloist.validate --plots-only       # redo report + summary figure
    python -m soloist.validate --stars 7948268 --figs
    python -m soloist.validate --ref mosser24 --n 300 --tag mosser24   # clump stars
    python -m soloist.validate --ref vrard16 --status 1 --n 300 --tag vrard16_rc
    python -m soloist.validate --n 300 --p-source step3 --tag li2024_step3

Reference catalogues (--ref):
    li2024    Li, Deheuvels & Ballot (2024): ~2500 RGB stars with ΔΠ1, q, ε_g and
              core rotation from a full asymptotic fit.
    mosser24  Mosser et al. (2024): ~1500 clump stars with ΔΠ1, q and δν_rot.
    vrard16   Vrard et al. (2016): ~6100 stars with ΔΠ1 and q; --status selects
              0 RGB, 1 clump, 2 secondary clump. Rows flagged as possible aliases
              there are dropped. numax is read from the header of the spectrum file.

Spectra: <spectra>/<KIC>.seis (background-divided power, Yu et al. 2018 sample).
p-mode inputs (--p-source):
    catalog   numax, Δν, ε, α, δν02 = 6 D from the Li+2024 catalogue; the l=0
              pattern is then re-read from the spectrum by the module itself.
    step3     only numax and Δν from the catalogue; Δν, ε, δν02 from soloist.pmodes,
              i.e. the pipeline end to end (always used for
              mosser24 and vrard16, which have no ε).

"ΔΠ1 ok" means within --tol (default 1%) of the reference; the clump references
quote 1-3 s (0.3-1%) uncertainties, so --tol 0.03 is the fairer number there.

Conventions when comparing:
    δν_rot  = Omega_g / (4π)                 (Omega_g is in rad μHz)
    ε_g     = epsilon_g + 1/2  (mod 1)       (the convention of soloist.stretching)
    d01     = (f_shift - 2 D) / Δν

Outputs in mixed_asymp_validation/: li2024_fits.csv (fit + catalogue columns),
li2024_summary.png, and figs/<KIC>.png for --figs / outliers.
"""
import argparse
import importlib
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .project import ROOT, DB

OUT = ROOT / "mixed_asymp_validation"
CATALOG = DB / "catalog" / "lig2024.csv"
SPECTRA = DB / "Spectra16000"


def load_module(name="gmodes"):
    return importlib.import_module(f"soloist.{name}")


def read_seis(path):
    with open(path) as f:
        for i, line in enumerate(f):
            if line.startswith("#Frequency"):
                break
    return np.loadtxt(path, skiprows=i + 1, unpack=True)


def seis_numax(path):
    """numax from the header of a .seis file (the fitted value, line 8)."""
    with open(path) as f:
        lines = [next(f) for _ in range(8)]
    return float(lines[7].split()[1])


def load_catalog(path=CATALOG, ref="li2024", status=None, spectra=SPECTRA):
    """Reference table with common columns: KIC, numax, delta_nu, delta_Pi, q,
    rot_ref [μHz], eps_g_ref, d01_ref, inclination (nan where not published)."""
    if ref == "vrard16":
        t = pd.read_csv(path).rename(columns={"Dnu": "delta_nu", "DPi1": "delta_Pi", "e_DPi1": "e_delta_Pi"})
        t = t[t["Alias"] == 0]
        if status is not None:
            t = t[t["Status"].isin(status)]
        t = t[[os.path.exists(Path(spectra) / f"{k}.seis") for k in t["KIC"]]].copy()
        for col in ("rot_ref", "e_rot_ref", "eps_g_ref", "d01_ref", "inclination", "linewidth0", "numax"):
            t[col] = np.nan
        return t
    if ref == "mosser24":
        t = pd.read_csv(path).rename(columns={"Dnu": "delta_nu", "DPi1": "delta_Pi", "e_DPi1": "e_delta_Pi"})
        t["rot_ref"], t["e_rot_ref"] = t["dnurot"] / 1e3, t["e_dnurot"] / 1e3      # nHz -> μHz
        for col in ("eps_g_ref", "d01_ref", "inclination", "linewidth0"):
            t[col] = np.nan
        return t
    t = pd.read_csv(path, sep=";")
    t = t.replace(9999.0, np.nan)
    t["rot_ref"] = t["Omega_g"] / (4 * np.pi)
    t["e_rot_ref"] = t["e_Omega_g"] / (4 * np.pi)
    t["eps_g_ref"] = (t["epsilon_g"] + 0.5) % 1.0
    t["d01_ref"] = (t["f_shift"] - 2 * t["D"]) / t["delta_nu"]
    return t


_MOD = _STEP3 = None


def run_one(job):
    """Worker: fit one catalogue row. Returns a dict (with 'error' on failure)."""
    global _MOD, _STEP3
    row, spectra, figdir, p_source, kwargs, cached = job
    if _MOD is None:
        _MOD = load_module()
    kic = int(row["KIC"])
    out = dict(KIC=kic)
    t0 = time.time()
    try:
        nu, snr = read_seis(Path(spectra) / f"{kic}.seis")
        if not np.isfinite(row["numax"]):
            row = row.copy()
            row["numax"] = seis_numax(Path(spectra) / f"{kic}.seis")
        out["numax_in"] = row["numax"]
        if p_source == "step3":
            if cached is not None:
                pa = cached
            else:
                if _STEP3 is None:
                    _STEP3 = load_module("pmodes")
                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    pa = _STEP3.fit_star(f"KIC{kic}", data=(nu, snr, row["numax"], row["delta_nu"]))
            out.update(dnu_step3=pa["dnu"], eps_step3=pa["eps"], d02_step3=pa["d02"], flag_step3=pa["flag"],
                       time_step3=time.time() - t0)
            t0 = time.time()                                 # "time" below is the gmodes fit alone
            r = _MOD.fit_mixed(nu, snr, row["numax"], pa["dnu"], pa["eps"], pa["d02"], star=f"KIC{kic}",
                               **kwargs)
        else:
            r = _MOD.fit_mixed(nu, snr, row["numax"], row["delta_nu"], row["epsilon"], 6 * row["D"],
                               alpha=row["alpha"], star=f"KIC{kic}", **kwargs)
        out.update(_MOD.summary_row(r))
        out["cands"] = ";".join(f"{th[0]:.3f}/{th[4]:.3f}/{v - r['fits'][0][0]:.0f}" for v, th, c in r["fits"])
        if figdir:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            truth = dict(dpi=row["delta_Pi"], q=row["q"], eps_g=row["eps_g_ref"], d01=row["d01_ref"],
                         rot=row["rot_ref"], incl=row["inclination"])
            truth = {k: v for k, v in truth.items() if np.isfinite(v)}
            fig = _MOD.plot_fit(r, truth=truth)
            fig.savefig(Path(figdir) / f"{kic}.png", dpi=90, bbox_inches="tight")
            plt.close(fig)
    except Exception as e:                                   # keep the batch going
        out["error"] = repr(e)
    out["time"] = time.time() - t0
    return out


def compare(df, tol=0.01):
    """Add difference columns and success flags."""
    df = df.copy()
    df["d_dpi"] = df["dpi"] - df["delta_Pi"]
    df["ok_dpi"] = np.abs(df["d_dpi"]) < tol * df["delta_Pi"]
    df["d_q"] = df["q"] - df["q_ref"]
    df["d_rot"] = df["rot"] - df["rot_ref"]
    df["d_eps_g"] = (df["eps_g"] - df["eps_g_ref"] + 0.5) % 1.0 - 0.5
    df["d_d01"] = df["d01"] - df["d01_ref"]
    has_rot = df["rot_ref"].notna()
    df["ok_rot"] = np.where(has_rot, np.abs(df["d_rot"]) < np.maximum(0.03, 0.1 * df["rot_ref"]), np.nan)
    return df


def report(df):
    n = len(df)
    fit = df[df["dpi"].notna()]
    print(f"\n{n} stars, {len(fit)} fitted, {n - len(fit)} failed")
    ok = fit["ok_dpi"]
    print(f"ΔΠ1 ok: {ok.sum()}/{len(fit)} = {ok.mean():.1%}")
    clean = fit[fit["flag"].fillna("").isin(["", "no_rot"])]
    print(f"  no quality flag (no_rot allowed): {len(clean)} stars, ΔΠ1 ok: {clean['ok_dpi'].mean():.1%}")
    rel = np.abs(fit["d_dpi"] / fit["delta_Pi"])
    print("  |ΔΠ1 - ref| within 0.5 / 1 / 3 / 5 %: " + " / ".join(f"{(rel < t).mean():.1%}" for t in (0.005, 0.01, 0.03, 0.05)))
    g = fit[ok]
    mad = lambda x: 1.4826 * np.nanmedian(np.abs(x - np.nanmedian(x)))
    for col, unit in (("d_dpi", "s"), ("d_q", ""), ("d_eps_g", ""), ("d_d01", "Δν"), ("d_rot", "μHz")):
        print(f"  {col:8s} (ΔΠ1 ok): median {np.nanmedian(g[col]):+.4f}, robust σ {mad(g[col]):.4f} {unit}")
    r = g[g["rot_ref"].notna()]
    print(f"δν_rot within max(0.03, 10%) | ΔΠ1 ok, catalogue has rotation: "
          f"{int(r['ok_rot'].sum())}/{len(r)} = {r['ok_rot'].mean():.1%}")
    norot = g[g["rot_ref"].isna()]
    if len(norot):
        print(f"catalogue without rotation: {len(norot)} stars; flagged no_rot here: "
              f"{norot['flag'].fillna('').str.contains('no_rot').mean():.1%}")
    if "time" in df:
        print(f"median time per star: {df['time'].median():.1f} s")
    for flag in ("low_snr", "no_comb", "broad", "eps_g_odd", "alias", "rot_alias", "no_rot", "few_peaks", "dpi_edge",
                 "q_bound", "d01_bound"):
        m = fit["flag"].fillna("").str.contains(flag)
        if m.any():
            print(f"  flag {flag:10s}: {m.sum():4d} stars, ΔΠ1 ok {fit.loc[m, 'ok_dpi'].mean():.1%}")


def summary_plot(df, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fit = df[df["dpi"].notna()]
    ok = fit["ok_dpi"].to_numpy(bool)
    fig, ax = plt.subplots(2, 4, figsize=(19, 9), constrained_layout=True)
    pairs = [("delta_Pi", "dpi", "ΔΠ1 [s]"), ("q_ref", "q", "q"), ("eps_g_ref", "eps_g", "ε_g"),
             ("rot_ref", "rot", "δν_rot [μHz]")]
    for j, (xr, yf, label) in enumerate(pairs):
        a = ax[0, j]
        a.plot(fit.loc[~ok, xr], fit.loc[~ok, yf], ".", color="C3", ms=3, alpha=0.6, label="ΔΠ1 off")
        a.plot(fit.loc[ok, xr], fit.loc[ok, yf], ".", color="k", ms=2, alpha=0.5, label="ΔΠ1 ok")
        lim = np.nanpercentile(np.r_[fit[xr], fit[yf]], [0.5, 99.5])
        a.plot(lim, lim, color="C0", lw=0.8)
        a.set_xlim(lim); a.set_ylim(lim)
        a.set_xlabel(f"reference {label}"); a.set_ylabel(f"this work {label}")
        if j == 0:
            a.legend(fontsize=8)
    g = fit[ok]
    for j, (col, label, rng) in enumerate([("d_dpi", "ΔΠ1 - ref [s]", 0.5), ("d_q", "q - ref", 0.05),
                                           ("d_eps_g", "ε_g - ref", 0.5), ("d_rot", "δν_rot - ref [μHz]", 0.1)]):
        a = ax[1, j]
        a.hist(g[col].dropna(), bins=np.linspace(-rng, rng, 81), color="0.4")
        a.axvline(0, color="C0", lw=0.8)
        med = np.nanmedian(g[col]); sig = 1.4826 * np.nanmedian(np.abs(g[col] - med))
        a.set_title(f"median {med:+.4f}, robust σ {sig:.4f}", fontsize=10)
        a.set_xlabel(label)
    fig.suptitle(f"soloist.gmodes vs reference ({Path(path).stem}): {len(fit)} stars, "
                 f"ΔΠ1 ok for {ok.mean():.1%}")
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, default=60, help="random subset size (default 60)")
    p.add_argument("--all", action="store_true", help="whole catalogue")
    p.add_argument("--stars", nargs="+", default=None, help="specific KIC numbers")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("-j", "--jobs", type=int, default=8)
    p.add_argument("--figs", action="store_true", help="save a figure per star")
    p.add_argument("--tag", default="li2024", help="output file prefix")
    p.add_argument("--plots-only", action="store_true")
    p.add_argument("--ref", choices=["li2024", "mosser24", "vrard16"], default="li2024", help="reference catalogue")
    p.add_argument("--status", type=int, nargs="+", default=None, help="vrard16: evolutionary status codes to keep")
    p.add_argument("--tol", type=float, default=0.01, help="relative ΔΠ1 tolerance counted as agreement")
    p.add_argument("--p-source", choices=["catalog", "step3"], default="catalog",
                   help="where Δν, ε, δν02 come from (see above)")
    p.add_argument("--eps-g-sigma", type=float, default=None,
                   help="rank solutions with an ε_g prior of this σ (default: none)")
    p.add_argument("--kic-file", default=None, help="text file with KIC numbers to run")
    p.add_argument("--catalog", default=None, help="path of the reference table")
    p.add_argument("--spectra", default=str(SPECTRA))
    args = p.parse_args()
    if args.catalog is None:
        args.catalog = str({"li2024": CATALOG, "mosser24": CATALOG.with_name("mosser24-rot-rc.csv"),
                            "vrard16": CATALOG.with_name("vrard+16.csv")}[args.ref])
    if args.ref != "li2024":
        args.p_source = "step3"

    OUT.mkdir(exist_ok=True)
    csv_path = OUT / f"{args.tag}_fits.csv"
    if args.plots_only:
        df = compare(pd.read_csv(csv_path), args.tol)
        report(df); summary_plot(df, OUT / f"{args.tag}_summary.png")
        return

    cat = load_catalog(args.catalog, args.ref, args.status, args.spectra)
    cat = cat[[os.path.exists(Path(args.spectra) / f"{k}.seis") for k in cat["KIC"]]]
    if args.kic_file:
        args.stars = open(args.kic_file).read().split()
    if args.stars:
        cat = cat[cat["KIC"].isin([int(s) for s in args.stars])]
    elif not args.all:
        cat = cat.sample(n=min(args.n, len(cat)), random_state=args.seed)
    figdir = None
    if args.figs:
        figdir = OUT / "figs"; figdir.mkdir(exist_ok=True)
    kwargs = {}
    if args.eps_g_sigma:
        kwargs["eps_g_sigma"] = args.eps_g_sigma
    # pmodes results are cached between runs (they do not depend on the gmodes fit)
    cache_path = OUT / "step3_cache.csv"
    cache = pd.read_csv(cache_path).set_index("KIC") if cache_path.exists() else pd.DataFrame()
    def cached(kic):
        if args.p_source != "step3" or kic not in cache.index:
            return None
        c = cache.loc[kic]
        return dict(dnu=c["dnu_step3"], eps=c["eps_step3"], d02=c["d02_step3"],
                    flag=c["flag_step3"] if isinstance(c["flag_step3"], str) else "")
    jobs = [(row, args.spectra, str(figdir) if figdir else None, args.p_source, kwargs, cached(int(row["KIC"])))
            for _, row in cat.iterrows()]

    t0 = time.time()
    rows = []
    if args.jobs > 1 and len(jobs) > 1:
        import multiprocessing as mp
        for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
            os.environ[v] = "1"
        os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
        with mp.get_context("spawn").Pool(args.jobs) as pool:
            for k, out in enumerate(pool.imap_unordered(run_one, jobs)):
                rows.append(out)
                if (k + 1) % 25 == 0 or k + 1 == len(jobs):
                    print(f"  {k + 1}/{len(jobs)}  ({time.time() - t0:.0f} s)", flush=True)
                    pd.DataFrame(rows).to_csv(csv_path.with_suffix(".partial.csv"), index=False)
    else:
        rows = [run_one(j) for j in jobs]
    res = pd.DataFrame(rows)
    if "dnu_step3" in res:
        new = res.loc[res["dnu_step3"].notna(), ["KIC", "dnu_step3", "eps_step3", "d02_step3", "flag_step3"]]
        old = cache.reset_index() if len(cache) else new.iloc[:0]
        pd.concat([old[~old["KIC"].isin(new["KIC"])], new]).to_csv(cache_path, index=False)
    if "dpi" not in res:
        print(res.to_string()); sys.exit("all fits failed")
    ref = cat.rename(columns={"q": "q_ref", "numax": "numax_ref"})[
        ["KIC", "numax_ref", "delta_nu", "delta_Pi", "e_delta_Pi", "q_ref", "eps_g_ref", "d01_ref",
         "rot_ref", "e_rot_ref", "inclination", "linewidth0"]]
    df = compare(res.merge(ref, on="KIC", how="left"), args.tol)
    df.to_csv(csv_path, index=False)
    part = csv_path.with_suffix(".partial.csv")
    if part.exists():
        part.unlink()
    print(f"wrote {csv_path}  ({time.time() - t0:.0f} s)")
    if "error" in df and df["error"].notna().any():
        print(df.loc[df["error"].notna(), ["KIC", "error"]].to_string())
    report(df); summary_plot(df, OUT / f"{args.tag}_summary.png")


if __name__ == "__main__":
    main()
