"""The command of soloist.peakbag: folder mode (see soloist.batch), figures, tables."""
import argparse
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from .constants import LAW_COLS, N_DNU, STAR_COLS
from .fit import fit_star


def plot_star(r, nu, snr, path):
    """Echelle of the S/B spectrum with the modes (open: detected, cross: not detected) and the orders with the model."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    F, m, row, modes = r["F"], r["model"], r["row"], r["modes"]
    dnu, res = F.dnu, F.res
    col = {0: "#4C72B0", 1: "#C44E52", 2: "#55A868", 3: "#8172B3"}
    mk = {0: "o", 1: "^", 2: "s", 3: "D"}
    n_o = F.n_grp
    fig = plt.figure(figsize=(17, max(1.25 * n_o, 7)))
    gs = fig.add_gridspec(n_o, 2, width_ratios=[1, 2.2], wspace=0.12, hspace=0.25)
    ax = fig.add_subplot(gs[:, 0])
    kb = max(int(0.006 * dnu / res), 1)
    sm = np.convolve(snr, np.ones(kb) / kb, mode="same")
    off = (F.edges[0]) % dnu
    j0, j1 = int(np.floor((F.edges[0] - off) / dnu)), int(np.ceil((F.edges[-1] - off) / dnu))
    xg = (np.arange(300) + 0.5) / 300 * dnu
    img = np.array([np.interp(off + j * dnu + xg, nu, sm, left=1.0, right=1.0) for j in range(j0, j1)])
    win = (nu > F.edges[0]) & (nu < F.edges[-1])
    ax.imshow(img, origin="lower", aspect="auto", cmap="Greys", vmin=0.6, vmax=max(np.percentile(sm[win], 99.3), 2.5),
              extent=(0, dnu, off + j0 * dnu, off + j1 * dnu), interpolation="nearest")
    rowc = lambda f: off + (np.floor((np.asarray(f) - off) / dnu) + 0.5) * dnu
    for l in (0, 1, 2, 3):
        d = modes[(modes["l"] == l) & modes["detected"]]["fc"].to_numpy()
        u = modes[(modes["l"] == l) & ~modes["detected"]]["fc"].to_numpy()
        ax.scatter((d - off) % dnu, rowc(d), s=70, facecolors="none", edgecolors=col[l], marker=mk[l], lw=1.1, label=f"$l={l}$, detected")
        if len(u):
            ax.scatter((u - off) % dnu, rowc(u), s=28, color=col[l], marker="x", lw=0.9, label=f"$l={l}$, not detected")
    ax.set_xlabel(r"$\nu$ mod $\Delta\nu$ ($\mu$Hz)")
    ax.set_ylabel(r"$\nu$ ($\mu$Hz)")
    ax.legend(fontsize=7, ncol=2, loc="upper right")
    ks = max(int(0.004 * dnu / res), 1)
    ss = np.convolve(snr, np.ones(ks) / ks, mode="same")
    for g in range(n_o):
        a = fig.add_subplot(gs[n_o - 1 - g, 1])
        sl = slice(F.ie[g], F.ie[g + 1])
        a.plot(nu[sl], ss[sl], color="0.55", lw=0.5)
        a.plot(nu[sl], m[sl], color="#C44E52", lw=0.9)
        top = max(float(np.max(m[sl])) * 1.25, 4.0)
        for _, q in modes[(modes["fc"] >= nu[sl][0]) & (modes["fc"] <= nu[sl][-1])].iterrows():
            a.plot([q["fc"]] * 2, [0.9 * top, top], color=col[int(q["l"])], lw=2.0 if q["detected"] else 0.7, ls="-" if q["detected"] else ":")
        a.set_ylim(0, top)
        a.set_xlim(nu[sl][0], nu[sl][-1])
        a.tick_params(labelsize=6)
    fig.suptitle(f"{row['star']}   {row['route']}   {row['n_detected']}/{row['n_modes']} modes detected   rotation: {row['rot']}   $i$ = {row['incl']:.0f}$^\\circ$   "
                 f"$\\delta\\nu_{{\\rm core}}$ {row['split_core']:.3f}, $\\delta\\nu_{{\\rm env}}$ {row['split_env']:.3f} $\\mu$Hz   "
                 f"residual peaks {row['n_resid']}   {row['flag']}", fontsize=10, y=0.995)
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def fit_folder_one(job):
    """Worker of the command: one star, its tables and figure. Returns (row, message)."""
    from ..spikes import clean_spikes
    star = job["star"]
    try:
        d = pd.read_parquet(job["path"])
        nu = d["freq_uHz"].to_numpy()
        snr, _ = clean_spikes(nu, d["snr"].to_numpy(), job["numax"], job["dnu"])
        snr = np.nan_to_num(snr, nan=1.0)
        if job.get("null") is not None:                        # false-alarm test: the same list on pure noise
            snr = np.random.default_rng(job["null"] + sum(map(ord, star))).exponential(1.0, len(nu))
        bkg = None
        if job.get("ps_path") and Path(job["ps_path"]).exists():
            ps = pd.read_parquet(job["ps_path"])
            if len(ps) == len(d) and np.allclose(ps["freq_uHz"].to_numpy()[[0, -1]], nu[[0, -1]]):
                with np.errstate(divide="ignore", invalid="ignore"):
                    bkg = ps["psd"].to_numpy() / d["snr"].to_numpy()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = fit_star(nu, snr, job["numax"], job["dnu"], job, job["kw"]["n_dnu"], bkg=bkg, nyquist=job["nyquist"],
                          free_splittings=job["kw"].get("free", False), smooth=True if job["kw"].get("smooth") else None)
        out = Path(job["out"])
        for sub, df, name in (("modes", r["modes"], f"{star}.modes.csv"), ("lists", r["list"], f"{star}.list.csv")):
            (out / sub).mkdir(parents=True, exist_ok=True)
            df.to_csv(out / sub / name, index=False, float_format="%.6g")
        post = r.get("rot_post")
        if post is not None:                                   # the likelihood grid of a star with rot = grid
            (out / "rot").mkdir(parents=True, exist_ok=True)
            np.savez(out / "rot" / f"{star}.rot.npz", **post["grid"])
        if job["plot_path"]:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                plot_star(r, nu, snr, job["plot_path"])
                if post is not None:
                    import matplotlib.pyplot as plt
                    from .rotgrid import plot_rotation
                    plt.close(plot_rotation(dict(post, rot_grid=post["grid"], star=star), Path(job["plot_path"]).with_suffix(".rot.png")))
        w = r["row"]
        return w, (f"{star}  {w['route']}  {w['n_detected']}/{w['n_modes']} modes  l=1: {w['n_l1_det']}/{w['n_l1']} (listed {w['n_listed_l1']})  "
                   f"l=3: {w['n_l3_det']}  i={w['incl']:.0f}  core {w['split_core']:.3f} env {w['split_env']:.3f}  resid {w['n_resid']}  "
                   f"{w['flag']}  [{w['time']:.1f} s]")
    except Exception as e:
        import traceback
        return None, f"{star} FAILED: {e!r} {traceback.format_exc().splitlines()[-3].strip()}"


def _modes_path(csv_path, modes_dir, star, row):
    """Where the predicted mode list of a star is: --modes-dir, or modes/ next to the gmodes table, or -- for a
    table with a `model` column (gmodes_adopted.csv) -- the modes/ folder of the adopted model next to it."""
    if modes_dir:
        return Path(modes_dir) / f"{star}_modes.csv"
    here = Path(csv_path).parent
    if "model" in row.index and isinstance(row["model"], str):
        sub = {"base": "gmodes", "mag": "gmodes_mag", "magnetic": "gmodes_mag", "glitch": "gmodes_glitch"}.get(row["model"])
        if sub and (here / sub / "modes" / f"{star}_modes.csv").exists():
            return here / sub / "modes" / f"{star}_modes.csv"
        if (here / "gmodes" / "modes").is_dir():
            return here / "gmodes" / "modes" / f"{star}_modes.csv"
    return here / "modes" / f"{star}_modes.csv"


def run_folder(args):
    from .. import batch
    bg_dir, out = Path(args.bg_dir), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.plot_dir:
        Path(args.plot_dir).mkdir(parents=True, exist_ok=True)
    bg = pd.read_csv(args.bg_fits or bg_dir / "background_fits.csv").set_index("star")
    pm = pd.read_csv(args.pmodes_csv).set_index("star")
    gm = pd.read_csv(args.gmodes_csv).set_index("star") if args.gmodes_csv else None
    cr = pd.read_csv(args.crossings_csv).set_index("star") if args.crossings_csv else None
    mid = pd.read_csv(args.modeid_csv).set_index("star") if args.modeid_csv else None
    ps_dir = Path(args.ps_dir) if args.ps_dir else bg_dir.parent / "ps"
    if not ps_dir.is_dir():
        print(f"no power spectra in {ps_dir}: amplitudes will be empty (--ps-dir)")
        ps_dir = None
    stars = list(pm.index) if args.all else [batch.star_name(s) for s in args.stars]
    csv_path = out / "peakbag_fits.csv"
    skip_flags = set(args.skip_flags.split(",")) - {""} if args.skip_flags else set()
    done = set(pd.read_csv(csv_path)["star"]) if args.skip_done and csv_path.exists() else set()
    kw = dict(n_dnu=args.n_dnu, free=args.free_splittings, smooth=args.smooth)
    cols = STAR_COLS + LAW_COLS if (args.smooth or os.environ.get("SOLOIST_PEAKBAG_SMOOTH", "0") not in ("", "0")) else STAR_COLS
    jobs, skipped = [], []
    for star in stars:
        if star in done:
            continue
        f = bg_dir / f"{star}.bg.parquet"
        if not f.exists() or star not in bg.index or star not in pm.index:
            skipped.append((star, "no S/B spectrum" if not f.exists() else
                            "no background fit" if star not in bg.index else "no p-mode fit"))
            continue
        p = pm.loc[star]
        if not np.all(np.isfinite([p["dnu"], p["eps"], p["d02"]])):
            skipped.append((star, "p-mode fit incomplete"))
            continue
        numax = float(bg.loc[star, "numax"])
        if args.numax_min is not None and numax < args.numax_min:
            continue
        if args.numax_max is not None and numax > args.numax_max:
            continue
        if skip_flags & set(str(p.get("flag", "") if pd.notna(p.get("flag")) else "").split(";")):
            continue
        g = None
        if gm is not None and star in gm.index:
            row = gm.loc[star]
            g = dict(flag=str(row["flag"]) if pd.notna(row.get("flag")) else "",
                     gamma0=float(row["gamma0"]) if "gamma0" in row.index else np.nan,
                     incl=float(row["incl"]) if pd.notna(row.get("incl")) else np.nan,
                     rot=float(row["rot"]) if pd.notna(row.get("rot")) else np.nan,
                     theta=[float(row[k]) if k in row.index and pd.notna(row[k]) else np.nan
                            for k in ("dpi", "eps_g", "q", "d01")],
                     modes_path=str(_modes_path(args.gmodes_csv, args.modes_dir, star, row)))
        c = None
        if cr is not None and star in cr.index and str(cr.loc[star, "regime"]) == "weak":
            skipped.append((star, "no regular l=0 / l=2 pattern (soloist.crossings: weak)"))
            continue
        if cr is not None and star in cr.index:
            c = dict(regime=str(cr.loc[star, "regime"]),
                     modes_path=str(Path(args.crossings_csv).parent / "modes" / f"{star}_modes.csv"))
            if "eps" in cr.columns and np.all(np.isfinite([cr.loc[star, "eps"], cr.loc[star, "d02"], cr.loc[star, "dnu"]])):
                p = p.copy()                                 # its ridge: Δν, ε, δν02 (and δν01)
                p["dnu"], p["eps"], p["d02"], p["d01"] = cr.loc[star, "dnu"], cr.loc[star, "eps"], cr.loc[star, "d02"], cr.loc[star, "d01"]
                if "n_dnu" in cr.columns and np.isfinite(cr.loc[star, "n_dnu"]):
                    c["n_dnu"] = float(cr.loc[star, "n_dnu"])          # its frequency range
        m_ = None
        if mid is not None:                                  # soloist.modeid: its pattern and its list, nothing else
            if star not in mid.index or pd.isna(mid.loc[star, "route"]) or not str(mid.loc[star, "route"]):
                skipped.append((star, f"no list (soloist.modeid: {mid.loc[star, 'regime'] if star in mid.index else 'not in its table'})"))
                continue
            r_ = mid.loc[star]
            p, g, c = p.copy(), None, None
            p["dnu"], p["eps"], p["d02"] = r_["dnu"], r_["eps"], r_["d02"]
            m_ = dict(list_path=str(Path(args.modeid_csv).parent / "modes" / f"{star}_modes.csv"), route=str(r_["route"]),
                      list_flag=str(r_["list_flag"]) if pd.notna(r_["list_flag"]) else "", incl=float(r_["incl"]),
                      rot=float(r_["rot"]), theta=[float(r_[k]) for k in ("dpi", "eps_g", "q", "d01")],
                      dnu_list=float(r_["dnu_list"]), n_dnu=float(r_["n_dnu"]))
        jobs.append(dict(star=star, path=str(f), numax=numax, dnu=float(p["dnu"]), eps=float(p["eps"]), mid=m_,
                         d02=float(p["d02"]), p_flag=str(p["flag"]) if pd.notna(p.get("flag")) else "", nyquist=float(bg.loc[star].get("nyquist", np.nan)), g=g, c=c,
                         kw=dict(kw, n_dnu=m_["n_dnu"]) if m_ else dict(kw, n_dnu=c["n_dnu"]) if (c is not None and "n_dnu" in c) else kw,
                         out=str(out),
                         d01=float(p["d01"]) if "d01" in p.index and pd.notna(p["d01"]) else None,
                         ps_path=str(ps_dir / f"{star}.psd.parquet") if ps_dir else None,
                         V1=float(p["V1"]) if "V1" in p.index and pd.notna(p["V1"]) else np.nan, null=args.null_test,
                         plot_path=str(Path(args.plot_dir) / f"{star}.png") if args.plot_dir else None))
    for star, why in skipped:
        print(f"{star}: skipped ({why})")
    print(f"{len(jobs)} stars to fit", flush=True)
    rows, failed, dt = batch.run(fit_folder_one, jobs, args.jobs,
                                 save=lambda rows: batch.merge_csv(csv_path, rows, cols, sort="numax"))
    batch.report(len(jobs), rows, failed, dt, args.jobs, csv_path)


def main():
    from .. import batch
    batch.single_thread_env()
    import soloist.peakbag as pkg
    p = argparse.ArgumentParser(description=pkg.__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stars", nargs="*", help="star names, e.g. KIC10473692")
    p.add_argument("--all", action="store_true", help="every star of the pmodes table")
    p.add_argument("--bg-dir", required=True, help="S/B spectra <bg-dir>/<star>.bg.parquet and background_fits.csv (νmax)")
    p.add_argument("--bg-fits", default=None, help="background fits CSV (default <bg-dir>/background_fits.csv)")
    p.add_argument("--pmodes-csv", required=True, help="the table of soloist.pmodes (the stars of --all; Δν, ε, δν02 for a "
                                                       "star taken from an engine's table)")
    p.add_argument("--modeid-csv", default=None,
                   help="the table of soloist.modeid (modeid_fits.csv; lists in modes/ next to it): the pattern, the modes "
                        "and their boxes are those of the identification; stars without a list (weak, failed) are skipped")
    p.add_argument("--gmodes-csv", default=None,
                   help="instead of --modeid-csv, a table of the giant engine itself (gmodes_fits.csv of soloist.gmodes / "
                        "gmodes_mag / gmodes_glitch, or gmodes_adopted.csv, whose `model` column says which list to take)")
    p.add_argument("--crossings-csv", default=None, help="instead of --modeid-csv, the table of soloist.crossings itself")
    p.add_argument("--modes-dir", default=None, help="with --gmodes-csv: the lists <star>_modes.csv (default modes/ next to it)")
    p.add_argument("--ps-dir", default=None, help="power spectra <star>.psd.parquet, for amplitudes in ppm "
                                                  "(default: ps/ next to --bg-dir)")
    p.add_argument("--out", required=True, help="write peakbag_fits.csv, modes/, lists/ and rot/ (the likelihood grids of the stars with rot = grid) here")
    p.add_argument("--plot-dir", default=None, help="write <star>.png (and <star>.rot.png for a rotation grid) here")
    p.add_argument("--skip-done", action="store_true", help="skip stars already in peakbag_fits.csv")
    p.add_argument("--skip-flags", default=None, help="skip stars whose pmodes fit has any of these flags (comma list)")
    p.add_argument("--numax-min", type=float, default=None)
    p.add_argument("--numax-max", type=float, default=None)
    p.add_argument("-n", "--n-dnu", type=float, default=N_DNU, help="half-window of a giant's list in units of Δν with "
                                                                    "--gmodes-csv (default %(default)s)")
    p.add_argument("--null-test", type=int, default=None, metavar="SEED",
                   help="replace every spectrum by pure noise (χ², 2 d.o.f., mean 1) and fit the same lists: the "
                        "false-alarm rate of `detected`")
    p.add_argument("--free-splittings", action="store_true",
                   help="also fit every detected, resolved l=1 multiplet with its own splitting (columns split_free, "
                        "e_split_free): a test of the two-rate law, which the fit itself follows exactly")
    p.add_argument("--smooth", action="store_true",
                   help="(under test) the power and the linewidth of the modes follow functions of frequency "
                        "(Gaussian envelope; power law), each mode Gaussian around them in ln; "
                        "mixed l=1 modes scale with 1 - ζ, every component of a multiplet with its own ζ. The star table "
                        "gets the functions (env_*, V1_fit, V2_fit, gam_*) and the modes' scatter about them (sd_*)")
    p.add_argument("-j", "--jobs", type=int, default=1, help="worker processes (default 1)")
    args = p.parse_args()
    if not args.stars and not args.all:
        p.error("give star names or --all")
    if not (args.modeid_csv or args.gmodes_csv or args.crossings_csv):
        p.error("give --modeid-csv (or an engine's table: --gmodes-csv / --crossings-csv)")
    run_folder(args)
