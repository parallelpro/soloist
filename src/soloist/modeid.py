"""Mode identification of every star, in one step: what the l=1 pattern is, its asymptotic parameters, and the list of
mode frequencies that the peakbagging fits (python -m soloist.peakbag --modeid-csv).

    python -m soloist.modeid --bg-dir bg --pmodes-csv pmodes/pmodes_fits.csv --teff-csv dnu_guess.csv \\
        --out modeid [--plot-dir modeid_plot] --all -j 6

One driver over two engines: soloist.crossings (ridge, smooth l=0 / l=2, the l=1 relation with q(ν), a δν01 trend
and g modes at their own periods) and soloist.gmodes (the red-giant relation: constant q and δν01, core rotation
and inclination). Which of them describes a star is decided in the middle, from the number of g modes per radial
order. The engines are called as they are, so a star that goes to one of them gets the result of that engine's own
command.

Regimes (column `regime`), decided by the number of g modes per radial order at νmax, N = Δν / (ΔΠ1 νmax²):
    weak          no regular l=0 / l=2 pattern (the gate of soloist.crossings): no list
    ms            no g mode in the window: the l=1 modes are the p modes of the ridge
    postms_early  g modes, fewer than N_LATE per order: the relation of soloist.crossings (g_model = `own`: 1-3 g modes
                  at their own periods; `series`: ΔΠ1, ε_g), with q(ν) = q exp[q_slope (ν - ν_mid) / ν_mid] and δν01(n)
    postms_late   N_LATE or more per order: the relation of soloist.gmodes (ΔΠ1, ε_g, q, d01, δν_rot, inclination)
    p_like        an evolved star without a usable l=1 solution (gmodes flags no_comb, few_peaks, p_like; Δν below
                  --dnu-min; pmodes flag dnu_edge; the giant engine failed): one p-like l=1 mode per order
    low_snr       the l=1 pattern is too weak to identify (gmodes flag low_snr): no l=1 mode in the list
    suppressed    suppressed dipole modes (visibility V1 of soloist.pmodes below V1_SUPPRESSED): no l=1 mode in the
                  list, and no l=1 parameters
    failed        soloist.crossings raised an error, or the list could not be made (flag: the message); no list

How the regime is decided
    Δν <= DNU_GIANT   the giant engine at once: every such star has more than N_LATE g modes per order (the test
                      sample: 1.7-3.3 at 17-25 μHz), and the relation of soloist.crossings lands on an alias of ΔΠ1
                      there for 2 of 14 stars.
    Δν >  DNU_GIANT   soloist.crossings first (weak / ms / g modes). With N_TRY or more g modes per order the giant
                      engine is run too; the star is postms_late when that solution is usable, its ΔΠ1 agrees with
                      the first within DPI_AGREE and its N is N_LATE or more. Otherwise postms_early, with flag
                      dpi_mismatch when both engines gave a ΔΠ1 that differ (`dpi_alt` = the other one).
The thresholds come from running both engines on the stars where either could apply (the Kepler short-cadence
sample of Validation; reference l=1 modes within 2% of Δν, relation of crossings / giant engine): N < 0.3: 84 / 64%
(25 stars); 0.3-0.6: 74 / 46% (10); 0.6-1.0: 95 / 93% (4; ΔΠ1 of the two within 1%); 1.0-2: 100 / 93% (5); the 14
giants at Δν <= 25 μHz (N 1.7-3.3): 95 / 100%. The giant engine cannot follow a star with fewer than about 0.6 g
modes per order; from about 1.5 on it is the safer one and it adds the rotation.

Outputs in <out>
    modeid_fits.csv       one row per star, the same columns in every regime (nan where a regime has no such number):
                          numax, dnu, eps, d02 (the p-mode pattern handed on), regime, engine, g_model, n_g (g modes
                          in the window), N, dpi, eps_g, q, q_slope, d01, d01_slope, rot, incl with errors where the
                          engine gives them, dpi_alt, route, list_flag, dnu_list, n_dnu, flag, time
                          d01: units of Δν, l=1 p modes at Δν (n + 1/2 + ε + d01) (the convention of soloist.gmodes;
                          = -δν01 / Δν of soloist.pmodes and soloist.crossings)
    modes/<star>_modes.csv   the list for the peakbagging: l, m (= 0), n_p, n_g, nu, zeta, box, id; l = 0, 2 and the
                          l=1 modes of the regime. Nothing is decided about the modes after this file.
    crossings/, gmodes/   the tables, lists and (with --plot-dir) figures of the engines themselves, as their own
                          commands write them (gmodes/gmodes_fits.csv is what soloist.gmodes_mag / gmodes_rot /
                          gmodes_glitch read)
Every star of the request gets a row: an engine that fails gives regime `failed`, a star without spectrum, background
or p-mode fit is listed as skipped.

Validation
    Kepler short cadence, 126 stars (the 64 LEGACY stars of Lund et al. 2017, the 36 subgiants of Li et al. 2020
    and 26 more with reference mode lists; 91 s with 6 workers): ms 53, postms_early 43, postms_late 16, weak 10,
    suppressed 4. An engine's rows and lists are those of its own command for every star, and a second run gives
    the same table and lists for all 126. 35 stars for which soloist.crossings on its own accepts a period series
    (its label postms_late) are postms_early here; 2 go to the giant engine (against the relation of crossings: ΔΠ1
    +0.7 and +0.9%, q -2 and -5%, one gains a rotation). l=1 modes of the lists against the reference lists: 72 / 86
    / 93% within 1 / 2 / 5% of Δν.
    Kepler red giants: the engine's table is that of soloist.gmodes run on its own, number for number and flag for
    flag (2,000 random stars). Sensitivity to the inputs: with the background and p-mode fits redone on another
    machine (they differ in the 6th digit) the parameters of the 180 usable solutions of 280 test giants move by at
    most 0.23 of their errors (ΔΠ1 by 0.006% at most), and 6 of 49 unusable ones land on another alias.
"""
import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from .gmodes import alpha_mosser, fit_radial, locate_radial, radial_freq, radial_order

DNU_GIANT = 25.0                           # μHz: at or below, the giant engine at once
N_LATE, N_TRY, DPI_AGREE = 1.5, 1.0, 0.05  # g modes per order: late from here on; second engine tried from here on;
#                                            relative agreement of the two ΔΠ1
BOX = {0: 0.012, 2: 0.015}                 # frequency boxes of the peakbagging on the crossings ridge (Δν) ...
BOX_RG = {0: 0.04, 2: 0.05}                # ... and on the pmodes pattern of a giant
BOX_L1, BOX_L1_RG, BOX_GAP = 0.08, 0.03, 0.45
BOX_P1 = 0.15                              # p-like l=1 mode of a star without an l=1 solution
V1_SUPPRESSED = 0.5                        # dipole visibility (power, relative to l=0) below which `suppressed`
BAD_G = ("no_comb", "few_peaks", "p_like")
DNU_MIN, SKIP_FLAGS = 3.0, ("dnu_edge",)   # the giant engine is not run below this Δν / with these pmodes flags

COLS = ["star", "numax", "dnu", "eps", "d02", "regime", "engine", "g_model", "n_g", "N", "dpi", "e_dpi", "eps_g", "e_eps_g",
        "q", "e_q", "q_slope", "d01", "e_d01", "d01_slope", "rot", "e_rot", "incl", "dpi_alt", "route", "list_flag", "dnu_list",
        "n_dnu", "n_list", "flag", "time"]
LIST_COLS = ["l", "m", "n_p", "n_g", "nu", "zeta", "box", "id"]


def g_per_order(dnu, dpi, numax):
    """g modes per radial order at νmax: Δν / (ΔΠ1 νmax²) with ΔΠ1 in s and frequencies in μHz."""
    return dnu / (dpi * numax ** 2 * 1e-6)


def radial_pattern(nu, snr, dnu, eps, numax, n_dnu):
    """The radial pattern of a giant: that of soloist.pmodes (Δν, ε), read off the spectrum as soloist.gmodes does."""
    rad = dict(dnu=dnu, eps=eps, alpha=float(alpha_mosser(dnu)), nmax=numax / dnu - eps)
    if nu is not None:
        for _ in range(2):
            rad = fit_radial(locate_radial(nu, snr, rad, numax, n_dnu), rad, numax)
    return rad


def zeta_grid(theta, rad, f1, dnu):
    """(ν, ζ(ν)) of the relation of soloist.gmodes with theta = (ΔΠ1, ε_g, q, d01) over the l=1 modes f1, or None."""
    dpi, _, q, d01 = theta
    if not (np.all(np.isfinite([dpi, q, d01])) and dpi > 0 and len(f1)):
        return None
    a, b = max(f1[0] - 2.0 * dnu, 0.3 * f1[0]), f1[-1] + 2.0 * dnu
    gz = np.arange(a, b, min(dpi * a ** 2 * 1e-6 / 20.0, 0.002 * dnu))
    nz, dnz = radial_order(gz, rad)
    th = np.pi * (nz - 0.5 - d01)
    return gz, 1.0 / (1.0 + dpi * gz ** 2 * 1e-6 * dnz * q / (np.sin(th) ** 2 + q ** 2 * np.cos(th) ** 2))


def make_list(job, dnu, numax, n_dnu, nu=None, snr=None):
    """(DataFrame l, n_p, n_g, nu, zeta, box, id; route; flags; rotation start (incl deg, core, env); (ν, ζ(ν)) of
    the l=1 relation or None; Δν). With a spectrum the radial pattern of a giant is first read off it, as
    soloist.gmodes does (locate_radial, fit_radial): the orders at the edge are not on the pattern of the table.

    job: dict with eps, d02, V1 and either `mid` (a row of modeid_fits.csv as a dict, with `list_path`: the list is
    read as it was written, nothing is decided again), or the solution of an engine: `c` (soloist.crossings: regime,
    modes_path) or `g` (soloist.gmodes: flag, incl, rot, theta = (ΔΠ1, ε_g, q, d01), modes_path; None: no
    solution)."""
    mid = job.get("mid")
    if mid is not None:
        L = pd.read_csv(mid["list_path"])
        L = L[L["m"] == 0].drop(columns="m").reset_index(drop=True)
        zg, rot0 = None, (np.nan, np.nan, np.nan)
        if not mid["route"].startswith("crossings"):           # a giant: Δν of its pattern read off the spectrum
            rad = radial_pattern(nu, snr, dnu, job["eps"], numax, n_dnu)
            dnu = rad["dnu"] if nu is not None else float(mid["dnu_list"])
            if mid["route"] == "gmodes":
                rot0 = (mid["incl"], mid["rot"], 0.0)
                f1 = np.sort(L.loc[L["l"] == 1, "nu"].to_numpy())
                if nu is not None and len(f1):
                    zg = zeta_grid(mid["theta"], rad, f1, dnu)
        return L, mid["route"], [f for f in str(mid["list_flag"]).split(";") if f and f != "nan"], rot0, zg, dnu
    flags, rows = [], []
    c, g = job.get("c"), job.get("g")
    lo, hi = numax - n_dnu * dnu, numax + n_dnu * dnu
    suppressed = np.isfinite(job.get("V1", np.nan)) and job["V1"] < V1_SUPPRESSED
    rot0, zg = (np.nan, np.nan, np.nan), None
    if c is not None and Path(c["modes_path"]).exists():
        L = pd.read_csv(c["modes_path"])
        L = L[(L["nu"] > lo - 0.5 * dnu) & (L["nu"] < hi + 0.5 * dnu)]
        f1 = np.sort(L.loc[L["l"] == 1, "nu"].to_numpy())
        for _, r in L.iterrows():
            l = int(r["l"])
            if l == 1:
                if suppressed:
                    continue
                d = np.abs(f1 - r["nu"])
                gap = np.min(d[d > 0]) if len(f1) > 1 else dnu
                box = min(BOX_L1 * dnu, BOX_GAP * gap)
            else:
                box = BOX[l] * dnu
            rows.append(dict(l=l, n_p=r.get("n_p", np.nan), n_g=r.get("n_g", np.nan), nu=r["nu"],
                             zeta=r["zeta"] if l == 1 and np.isfinite(r.get("zeta", np.nan)) else 0.0, box=box, id="list"))
        route = f"crossings:{c['regime']}"
    else:
        rad = radial_pattern(nu, snr, dnu, job["eps"], numax, n_dnu)
        if nu is not None:
            dnu = rad["dnu"]
            gr = np.arange(max(lo - 1.5 * dnu, nu[0]), min(hi + 1.5 * dnu, nu[-1]), 0.002 * dnu)
            ns = radial_order(gr, rad)[0]
            n = np.arange(np.ceil(np.interp(max(lo, gr[0]), gr, ns)), np.floor(np.interp(min(hi, gr[-1]), gr, ns)) + 1)
            f0 = np.interp(n, ns, gr)
            at = lambda x: np.interp(x, ns, gr)                # frequency of a (fractional) radial order
        else:
            n = np.arange(np.ceil(rad["nmax"] - n_dnu), np.floor(rad["nmax"] + n_dnu) + 1)
            f0 = radial_freq(n, rad)
            at = lambda x: radial_freq(x, rad)
        for nn, v in zip(n, f0):
            rows.append(dict(l=0, n_p=nn, n_g=np.nan, nu=v, zeta=0.0, box=BOX_RG[0] * dnu, id="pattern"))
            rows.append(dict(l=2, n_p=nn - 1, n_g=np.nan, nu=v - job["d02"], zeta=0.0, box=min(BOX_RG[2] * dnu, 0.45 * job["d02"]), id="pattern"))
        gf = set((g or {}).get("flag", "").split(";")) if g else set()
        usable = g is not None and not (gf & set(BAD_G) | gf & {"low_snr"}) and Path(g["modes_path"]).exists()
        route = "gmodes"
        if suppressed:
            route = "gmodes:suppressed"
        elif g is not None and "low_snr" in gf:
            flags.append("l1_low_snr")
            route = "gmodes:low_snr"
        elif usable:
            P = pd.read_csv(g["modes_path"])
            P = P[(P["m"] == 0) & (P["nu"] > lo) & (P["nu"] < hi)].sort_values("nu")
            f1 = P["nu"].to_numpy()
            for i, (_, r) in enumerate(P.iterrows()):
                gap = min(f1[i] - f1[i - 1] if i else np.inf, f1[i + 1] - f1[i] if i < len(f1) - 1 else np.inf)
                rows.append(dict(l=1, n_p=r["n_p"], n_g=r["n_g"], nu=r["nu"], zeta=r["zeta"], id="list",
                                 box=min(BOX_L1_RG * dnu, BOX_GAP * gap if np.isfinite(gap) else np.inf)))
            rot0 = (g.get("incl", np.nan), g.get("rot", np.nan), 0.0)
            if len(f1):
                zg = zeta_grid(g["theta"], rad, f1, dnu)
        else:                                                  # no usable solution: one p-like mode per order
            d01 = g["theta"][3] if g is not None and np.isfinite(g["theta"][3]) else 0.02
            for nn in n:
                rows.append(dict(l=1, n_p=nn, n_g=0.0, nu=float(at(nn + 0.5 - d01)), zeta=0.0, box=BOX_P1 * dnu, id="p"))
            route = "p_like"
    if suppressed:
        flags.append("suppressed")
    return pd.DataFrame(rows), route, flags, rot0, zg, dnu


def _r6(x):
    """A number as the tables of the engines hold it (6 significant digits): what the peakbagging read from them
    before this module, so that a list made here is the list it made itself."""
    try:
        return float(f"{float(x):.6g}")
    except (TypeError, ValueError):
        return x


def _flags(*parts):
    out = []
    for p in parts:
        for f in str(p if p is not None and p == p else "").split(";"):
            if f and f != "nan" and f not in out:
                out.append(f)
    return out


def _one(job):
    """One star: the engines it needs, the regime, the row of the table and the list. Returns (dict, message); the
    dict holds the row (`row`) and the rows of the engines (`c`, `g`)."""
    from . import crossings as cr, gmodes as gm
    from .spikes import clean_spikes
    t0 = time.time()
    star, numax, dnu = job["star"], job["numax"], job["dnu"]
    row = {c: np.nan for c in COLS}
    row.update(star=star, numax=numax, dnu=dnu, eps=job["eps"], d02=job["d02"], regime="failed", engine="", g_model="", route="",
               list_flag="", flag="", n_list=0)
    out = Path(job["out"])
    c_row = g_row = None
    flags = []

    def giant():
        j = dict(star=star, path=job["path"], numax=numax, dnu=dnu, eps=job["eps"], d02=job["d02"], kw=job["g_kw"],
                 out=str(out / "gmodes"), preset="auto",
                 plot_path=str(Path(job["plot_dir"]) / "gmodes" / f"{star}.png") if job["plot_dir"] else None)
        r, msg = gm._fit_folder_one(j)
        if r is None:
            flags.append("gmodes_failed")
            row["flag"] = msg.split("FAILED:")[-1].strip()[:120]
        return r

    def relation():
        j = dict(star=star, path=job["path"], numax=numax, dnu=dnu, eps=job["eps"], d02=job["d02"], d01=job["d01"],
                 out=str(out / "crossings"), dlnl_g=cr.DLNL_G, teff=job.get("teff"), dnu_min=DNU_GIANT,
                 plot_path=str(Path(job["plot_dir"]) / "crossings" / f"{star}.png") if job["plot_dir"] else None)
        r, msg = cr._one(j)
        if r is None:
            flags.append("crossings_failed")
            row["flag"] = msg.split("FAILED:")[-1].strip()[:120]
        return r

    try:
        g_ok = dnu >= job["dnu_min"] and not (set(job["p_flag"].split(";")) & set(job["skip_flags"]))
        if dnu <= DNU_GIANT:
            if g_ok:
                g_row = giant()
            else:
                flags.append("dnu_low" if dnu < job["dnu_min"] else "pmodes_flag")
        else:
            c_row = relation()
            if (c_row is not None and c_row["regime"] != "weak" and c_row["n_g"] > 0 and np.isfinite(c_row["dpi"])
                    and g_per_order(c_row["dnu"], c_row["dpi"], numax) >= N_TRY):
                g_row = giant()
        g_row = None if g_row is None else {k: _r6(v) if isinstance(v, (float, np.floating)) else v for k, v in g_row.items()}
        c_row = None if c_row is None else {k: _r6(v) if isinstance(v, (float, np.floating)) else v for k, v in c_row.items()}
        g_use = g_row is not None and not (set(_flags(g_row["flag"])) & (set(BAD_G) | {"low_snr"}))
        # ---- the regime
        use = None                                             # the engine whose solution is handed on
        if c_row is None and dnu > DNU_GIANT:
            regime = "failed"
        elif c_row is None:                                    # giant engine alone; without a solution: p-like
            regime, use = ("postms_late", "gmodes") if g_use else ("p_like", "gmodes")
        elif c_row["regime"] == "weak":
            regime = "weak"
        elif c_row["n_g"] == 0 or c_row["regime"] == "ms":
            regime, use = "ms", "crossings"
        else:
            regime, use = "postms_early", "crossings"
            if g_row is not None and np.isfinite(g_row["dpi"]):
                row["dpi_alt"] = g_row["dpi"]
                agree = abs(g_row["dpi"] / c_row["dpi"] - 1.0) < DPI_AGREE
                if g_use and agree and g_per_order(dnu, g_row["dpi"], numax) >= N_LATE:
                    regime, use = "postms_late", "gmodes"
                    row["dpi_alt"] = c_row["dpi"]
                elif g_use and not agree:
                    flags.append("dpi_mismatch")
        row.update(regime=regime, engine=use or "")
        # ---- the parameters, in one set of columns
        if use == "gmodes" and g_row is not None:
            row.update({k: g_row[k] for k in ("dpi", "e_dpi", "eps_g", "e_eps_g", "q", "e_q", "d01", "e_d01", "rot", "e_rot", "incl")})
            row.update(N=g_per_order(dnu, g_row["dpi"], numax) if g_row["dpi"] > 0 else np.nan, g_model="series" if g_use else "")
            if not g_use:                                      # a solution that is not used: not reported as one
                row.update({k: np.nan for k in ("dpi", "e_dpi", "eps_g", "e_eps_g", "q", "e_q", "rot", "e_rot", "incl", "N")})
            flags += _flags(g_row["flag"])
        elif use == "crossings":
            row.update(dnu=c_row["dnu"], eps=c_row["eps"], d02=c_row["d02"], n_dnu=c_row["n_dnu"], n_g=c_row["n_g"],
                       d01=-c_row["d01"] / c_row["dnu"], d01_slope=-c_row["d01_slope"] / c_row["dnu"])
            if regime == "postms_early":
                row.update(dpi=c_row["dpi"], eps_g=c_row["eps_g"], q=c_row["q"], q_slope=c_row["q_slope"],
                           N=g_per_order(c_row["dnu"], c_row["dpi"], numax),
                           g_model="own" if c_row["regime"] == "postms_early" else "series")
            flags += _flags(c_row["flag"])
        elif c_row is not None:
            flags += _flags(c_row["flag"])
        # ---- the list
        if use is not None:
            d = pd.read_parquet(job["path"])
            nu = d["freq_uHz"].to_numpy()
            snr, _ = clean_spikes(nu, d["snr"].to_numpy(), numax, dnu)
            snr = np.nan_to_num(snr, nan=1.0)
            j = dict(V1=job["V1"], eps=row["eps"], d02=row["d02"], c=None, g=None)
            if use == "crossings":
                j["c"] = dict(regime=regime, modes_path=str(out / "crossings" / "modes" / f"{star}_modes.csv"))
                n_dnu = float(c_row["n_dnu"])
            else:
                n_dnu = job["n_dnu"]
                if g_row is not None:
                    j["g"] = dict(flag=";".join(_flags(g_row["flag"])), incl=g_row["incl"], rot=g_row["rot"],
                                  theta=[g_row[k] for k in ("dpi", "eps_g", "q", "d01")],
                                  modes_path=str(out / "gmodes" / "modes" / f"{star}_modes.csv"))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                L, route, lflags, _, _, dnu_list = make_list(j, row["dnu"], numax, n_dnu, nu, snr)
            L = L.assign(m=0)[LIST_COLS]
            (out / "modes").mkdir(parents=True, exist_ok=True)
            L.to_csv(out / "modes" / f"{star}_modes.csv", index=False)      # full precision: read back as it is
            if "suppressed" in lflags:                         # no l=1 pattern to speak of: no l=1 parameters
                regime = "suppressed"
                row.update({k: np.nan for k in ("dpi", "e_dpi", "eps_g", "e_eps_g", "q", "e_q", "q_slope", "rot", "e_rot", "incl",
                                                "N", "n_g")}, g_model="")
            elif "l1_low_snr" in lflags:
                regime = "low_snr"
            elif route == "p_like":
                regime = "p_like"
            row["regime"] = regime
            row.update(route=route, list_flag=";".join(lflags), dnu_list=dnu_list, n_dnu=n_dnu, n_list=len(L))
        else:
            (out / "modes" / f"{star}_modes.csv").unlink(missing_ok=True)
    except Exception as e:                                     # the star keeps its row
        row.update(regime="failed", engine="")
        flags.append("modeid_failed")
        row["flag"] = repr(e)[:120]
    row["flag"] = ";".join(_flags(";".join(flags), row["flag"] if row["regime"] == "failed" else ""))
    row["time"] = time.time() - t0
    row = {k: _r6(v) if isinstance(v, (float, np.floating)) and k != "dnu_list" else v for k, v in row.items()}
    msg = (f"{star}  {row['regime']:12s} {row['engine']:9s} N={row['N']:.2f}  ΔΠ1={row['dpi']:.2f}  q={row['q']:.3f}  "
           f"rot={row['rot']:.3f}  list {row['n_list']}  {row['flag']}  [{row['time']:.1f} s]")
    return dict(star=star, row=row, c=c_row, g=g_row), msg


def run(args):
    from . import batch, crossings as cr, gmodes as gm
    bg_dir, out = Path(args.bg_dir), Path(args.out)
    for sub in ("", "modes", "crossings", "gmodes"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    if args.plot_dir:
        for sub in ("crossings", "gmodes"):
            (Path(args.plot_dir) / sub).mkdir(parents=True, exist_ok=True)
    bg = pd.read_csv(args.bg_fits or bg_dir / "background_fits.csv").set_index("star")
    pm = pd.read_csv(args.pmodes_csv).set_index("star")
    stars = list(pm.index) if args.all else [batch.star_name(s) for s in args.stars]
    teff = {}
    if args.teff_csv:
        tt = pd.read_csv(args.teff_csv)
        teff = dict(zip(tt["star" if "star" in tt.columns else "KIC"].map(batch.star_name), tt["teff"].astype(float)))
    csv = out / "modeid_fits.csv"
    done = set(pd.read_csv(csv)["star"]) if args.skip_done and csv.exists() else set()
    g_kw = dict(dpi_range=None, rot_max=gm.ROT_MAX, n_dnu=gm.N_DNU, verbose=False, eps_g_sigma=None)
    g_kw.update(gm.WIDE)                                       # the defaults of the soloist.gmodes command
    jobs, skipped = [], []
    for s in stars:
        if s in done:
            continue
        f = bg_dir / f"{s}.bg.parquet"
        if s not in pm.index or s not in bg.index or not f.exists():
            skipped.append((s, "no S/B spectrum" if not f.exists() else "no background fit" if s not in bg.index else "no p-mode fit"))
            continue
        q = pm.loc[s]
        if not np.all(np.isfinite([q["dnu"], q["eps"], q["d02"]])) or not np.isfinite(bg.loc[s, "numax"]):
            skipped.append((s, "p-mode fit incomplete"))
            continue
        jobs.append(dict(star=s, path=str(f), numax=float(bg.loc[s, "numax"]), dnu=float(q["dnu"]), eps=float(q["eps"]),
                         d02=float(q["d02"]), d01=float(q["d01"]) if "d01" in q.index and pd.notna(q["d01"]) else 0.0,
                         V1=float(q["V1"]) if "V1" in q.index and pd.notna(q["V1"]) else np.nan,
                         p_flag=str(q["flag"]) if "flag" in q.index and pd.notna(q["flag"]) else "", teff=teff.get(s),
                         out=str(out), plot_dir=args.plot_dir, g_kw=g_kw, dnu_min=args.dnu_min,
                         skip_flags=tuple(f_ for f_ in args.skip_flags.split(",") if f_), n_dnu=args.n_dnu))
    for s, why in skipped:
        print(f"{s}: skipped ({why})")
    print(f"{len(jobs)} stars to identify", flush=True)

    def save(rows):
        batch.merge_csv(csv, [r["row"] for r in rows], COLS, sort="numax", float_format=None)
        for key, name, cols in (("c", "crossings", cr.COLS), ("g", "gmodes", gm.RESULT_COLS)):
            sub = [r[key] for r in rows if r[key] is not None]
            if sub:
                batch.merge_csv(out / name / f"{name}_fits.csv", sub, cols, sort="numax")

    rows, failed, dt = batch.run(_one, jobs, args.jobs, save=save, every=20)
    got = {r["star"] for r in rows}
    lost = [j for j in jobs if j["star"] not in got]           # a worker that hung or died returns nothing: the star
    if lost:                                                   # keeps a row all the same (--skip-done does not redo
        blank = {c: np.nan for c in COLS}                      # it: delete the row to fit it again)
        rows += [dict(star=j["star"], c=None, g=None,
                      row=dict(blank, star=j["star"], numax=j["numax"], dnu=j["dnu"], eps=j["eps"], d02=j["d02"], regime="failed",
                               engine="", g_model="", route="", list_flag="", n_list=0, flag="no_result")) for j in lost]
        save(rows)
    batch.report(len(jobs), rows, failed, dt, args.jobs, csv)
    if csv.exists():
        t = pd.read_csv(csv)
        print("regimes:", t["regime"].value_counts().to_dict())


def main():
    from . import batch
    batch.single_thread_env()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stars", nargs="*")
    p.add_argument("--all", action="store_true", help="every star of the pmodes table")
    p.add_argument("--bg-dir", required=True, help="S/B spectra <star>.bg.parquet and background_fits.csv (νmax)")
    p.add_argument("--bg-fits", default=None, help="background table (default <bg-dir>/background_fits.csv)")
    p.add_argument("--pmodes-csv", required=True, help="Δν, ε, δν02, δν01, V1 from soloist.pmodes")
    p.add_argument("--teff-csv", default=None, help="effective temperatures (columns star or KIC, teff): ε prior of the ridge "
                                                    "of soloist.crossings")
    p.add_argument("--out", required=True, help="folder for modeid_fits.csv, modes/, crossings/, gmodes/")
    p.add_argument("--plot-dir", default=None, help="figures of the engines, in <plot-dir>/crossings and <plot-dir>/gmodes")
    p.add_argument("--dnu-min", type=float, default=DNU_MIN, help="the giant engine is not run below this Δν [μHz] "
                                                                    "(default %(default)s; such a star is p_like)")
    p.add_argument("--skip-flags", default=",".join(SKIP_FLAGS), help="nor for a pmodes fit with one of these flags "
                                                                        "(default %(default)s)")
    p.add_argument("-n", "--n-dnu", type=float, default=4.5, help="half-window of a giant's list in units of Δν "
                                                                  "(default %(default)s; soloist.crossings sets its own)")
    p.add_argument("--skip-done", action="store_true", help="skip stars already in modeid_fits.csv")
    p.add_argument("-j", "--jobs", type=int, default=1)
    args = p.parse_args()
    if not args.stars and not args.all:
        p.error("give star names or --all")
    run(args)


if __name__ == "__main__":
    main()
