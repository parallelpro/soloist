"""Locate the oscillations in a power spectrum from the regular spacing of the modes alone: a first estimate of
νmax and Δν that needs no catalogue value and no background model.

    python -m soloist.locate --ps-dir ps --out locate.csv [-j 4] [stars ...]

reads <ps-dir>/<star>.psd.parquet (freq_uHz, psd) and writes one row per star: numax, dnu (μHz), snr and flag.
The table has the columns the later steps take as guesses (`--numax-csv` of soloist.background, `--dnu-csv` of
soloist.pmodes; add a `teff` column for the latter's ε prior).

Why: for main-sequence stars and subgiants the oscillation bump is low against the granulation continuum
(height / background 0.2-0.7), and the joint background + envelope fit of soloist.background trades the bump
against the continuum model: started from the literature νmax it still ended more than 10% away for 9 of 37
LEGACY stars. The comb of modes is a much sharper signature than the bump.

Method (the envelope autocorrelation of Mosser & Appourchaux 2009, in its simplest form)
    1. The spectrum is binned to BIN μHz and the strongest 0.01% of the bins are clipped (single spikes).
    2. For windows centred on a grid of ν_c (half-width HALF Δν_s, Δν_s = 0.263 ν_c^0.772 μHz the scaling
       relation), the binned spectrum is divided by a smooth trend, tapered, and Fourier transformed: modes
       spaced by Δν/2 (l=0,2 alternating with l=1) give a peak at that spacing. S(ν_c) = the highest peak for
       spacings within SPACING of Δν_s / 2, over the median of the transform at other spacings.
    3. First pass: the ν_c of the largest smoothed S and the spacing found there give Δν.
    4. Second pass, with Δν fixed (so that the scaling relation no longer matters): S(ν_c) = the peaks at
       spacings Δν / 2 and Δν (± 3%) in windows of ± HALF Δν -- the second is the comb of radial (and l=2) modes
       alone, which stays regular where avoided crossings displace the l=1 modes of a subgiant; νmax is the
       centroid of S around its maximum (numax_2).
    5. Third pass, around that: the power in narrow peaks, measured in windows of ± PEAK_HALF Δν as the mean over
       the median of the unbinned power minus 1 / ln 2 (zero for χ² noise on any smooth level). νmax is its
       centroid over the stretch above half its smoothed maximum. Steps 2-4 find the comb; this one says where
       its power is, which is not where the spacing is most regular in a subgiant (KIC 8524425: 1307 μHz
       from step 4 against 1069 in the literature), and it ignores the smooth shoulder of granulation power
       that sits just below the modes of main-sequence stars, on which a Gaussian fitted to the smoothed
       spectrum settles (soloist.background: 12 of 59 LEGACY stars 10-25% low).
       If that stretch reaches the edge of the search (0.5-1.7 νmax of step 4) or its centroid is more than
       PEAK_OFF in ln ν from step 4's, the value of step 4 is kept (flag peak_off).
    With a rough νmax (--hint-csv; locate(numax_hint=)) the choice of ν_c in steps 3 and 4 is limited to a factor
    HINT_RANGE of it (snr is still measured against the whole spectrum). It removes the gross mislocations: a
    bright dwarf whose light curve has a pair of outliers or steps carries a spacing at every frequency (KIC
    8006161: 23.7 μHz and its multiples, five times the height of the star's own comb; KIC 8379927: 14 μHz), and
    in evolved subgiants the l=1 modes are too displaced to alternate with the radial modes. It does not make a
    weak star strong: see Validation.
    snr = the maximum of the smoothed S over its median along ν_c (flag weak below SNR_MIN: of 64 LEGACY stars
    the 5 with snr < 4 include every star located more than 15% off).

The transform sees Δν/2 only when l=1 falls near the middle between radial modes, i.e. for stars without strongly
displaced mixed modes; subgiants with avoided crossings and red giants are located less well (see Validation).

Validation (Kepler short cadence: the 64 LEGACY main-sequence stars of Lund et al. 2017 and the 36 subgiants of
Li et al. 2020, against their νmax and Δν; 0.09 s per star)
    LEGACY: 5 flagged weak; the other 59: νmax within 10% for all (median ratio 0.993), Δν within 2% for all.
        The 5 weak ones are all more than 10% off (three found a spacing near 14-23 μHz at 200-430 μHz).
    Subgiants: 9 flagged weak; the other 27: νmax within 10% for 93% (median 0.991), Δν within 2% for 67% --
        avoided crossings disturb the Δν / 2 spacing; soloist.pmodes scans ±4% around the value.
    With a hint 25% below or 33% above the literature νmax (--hint-csv): 14-16 stars are weak; located more
        than 15% off are 6 stars instead of 9 (LEGACY KIC 8006161, 9025370, 11772920, subgiants KIC 7174707,
        8702606, and KIC 6064910, not weak and 18-24% high either way), none by more than a factor 2.2 (without
        a hint five are off by factors 2.4-13).
    A weak star is not to be trusted with or without a hint: take its νmax and Δν from somewhere else or leave
    it out.
    Tried and not adopted: dividing each spacing by its median over all windows, to remove the spacings
    that are there at every frequency -- Δν within 2% fell from 95% to 73% (LEGACY) and more stars were lost.
    Not meant for red giants (dense mixed modes: KIC 10272858, νmax 344 μHz, is flagged weak and wrong).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

BIN = 0.25              # μHz
HALF = 4.0              # window half-width in units of Δν
SPACING = (0.65, 1.45)  # spacings searched, in units of Δν_s / 2
NU_MIN = 120.0          # μHz, lowest window centre
N_CEN = 200             # window centres (geometric grid up to 0.8 ν_Nyquist)
SMOOTH = 0.06           # Gaussian smoothing of S along ln ν_c
SNR_MIN = 4.0
HINT_RANGE = 1.6        # with a νmax hint: window centres within this factor of it
PEAK_HALF = 1.0         # third pass: window half-width in Δν, ...
PEAK_SMOOTH = 1.5       # ... Gaussian smoothing of the peak power along ν in Δν, ...
PEAK_CLIP = 300.0       # ... and single bins above this many medians are clipped (instrumental spikes)
PEAK_OFF = 0.3          # ... and its centroid is used only within this (in ln ν) of the second pass's νmax
COLS = ["star", "numax", "dnu", "snr", "numax_1", "numax_2", "dnu_spread", "hint", "flag"]


def dnu_scaling(numax):
    return 0.263 * numax ** 0.772


def _spacing_power(seg, rb, pad=8):
    """|FT|² of a detrended, tapered stretch of spectrum, and the spacing [μHz] each transform bin stands for."""
    x = np.arange(len(seg)) - 0.5 * len(seg)
    k = max(int(round(len(seg) / 12.0)) | 1, 5)
    trend = np.convolve(seg, np.ones(k) / k, mode="same")
    co = np.polyfit(x, np.log(np.clip(trend, 1e-30, None)), 2)
    y = (seg / np.exp(np.polyval(co, x)) - 1.0) * np.hanning(len(seg))
    F = np.abs(np.fft.rfft(y, pad * len(seg))) ** 2
    lag = np.fft.rfftfreq(pad * len(seg), rb)
    with np.errstate(divide="ignore"):
        sp = np.where(lag > 0, 1.0 / lag, np.inf)
    return F, sp


def _smooth(lc, s, width):
    w = np.exp(-0.5 * ((lc[:, None] - lc[None, :]) / width) ** 2)
    return (w * s[None, :]).sum(1) / w.sum(1)


def locate(nu, psd, numax_hint=None, hint_range=HINT_RANGE):
    """νmax and Δν [μHz] of a power spectrum from the mode spacing. Returns a dict (COLS without star).
    numax_hint: a rough νmax (catalogue, or from log g and Teff); the search is then limited to window centres
    within a factor hint_range of it."""
    nu, psd = np.asarray(nu, float), np.asarray(psd, float)
    ok = np.isfinite(psd) & (nu > 0)
    nu, psd = nu[ok], psd[ok]
    res = float(np.median(np.diff(nu)))
    nb = max(int(round(BIN / res)), 1)
    n = len(psd) // nb
    pb = np.clip(psd[:n * nb].reshape(n, nb), None, np.percentile(psd, 99.99)).mean(1)
    nub = nu[:n * nb].reshape(n, nb).mean(1)
    rb = float(nub[1] - nub[0])
    hi = 0.8 * nu[-1]
    if hi < 2 * NU_MIN:
        return dict(numax=np.nan, dnu=np.nan, snr=np.nan, numax_1=np.nan, numax_2=np.nan, dnu_spread=np.nan, flag="range")
    cen = np.geomspace(NU_MIN, hi, N_CEN)
    lc = np.log(cen)
    allowed = np.ones(N_CEN, bool)                            # window centres where the oscillations may be
    if numax_hint is not None and np.isfinite(numax_hint) and numax_hint > 0:
        allowed = np.abs(lc - np.log(numax_hint)) < np.log(hint_range)
        if not allowed.any():
            allowed[np.argmin(np.abs(lc - np.log(numax_hint)))] = True

    # first pass: spacing free around the scaling relation
    S, D = np.zeros(N_CEN), np.zeros(N_CEN)
    for k, c in enumerate(cen):
        dn = dnu_scaling(c)
        i0, i1 = np.searchsorted(nub, [c - HALF * dn, c + HALF * dn])
        if i1 - i0 < 60:
            continue
        F, sp = _spacing_power(pb[i0:i1], rb)
        sel = (sp > 0.5 * dn * SPACING[0]) & (sp < 0.5 * dn * SPACING[1])
        ref = (sp > 0.1 * dn) & (sp < 1.5 * dn) & ~sel
        if not sel.any() or not ref.any():
            continue
        j = np.flatnonzero(sel)[np.argmax(F[sel])]
        S[k], D[k] = F[j] / np.median(F[ref]), 2.0 * sp[j]
    sm = _smooth(lc, S, SMOOTH)
    k1 = int(np.argmax(np.where(allowed, sm, -np.inf)))
    near = np.argsort(np.abs(lc - lc[k1]))[:7]
    dnu = float(np.median(D[near]))
    spread = float(np.std(D[near]) / dnu) if dnu > 0 else np.nan
    snr = float(sm[k1] / max(np.median(sm), 1e-12))
    numax_1 = float(cen[k1])

    # second pass: Δν fixed
    S2 = np.zeros(N_CEN)
    for k, c in enumerate(cen):
        i0, i1 = np.searchsorted(nub, [c - HALF * dnu, c + HALF * dnu])
        if i1 - i0 < 60 or c < 2 * HALF * dnu * 0.5:
            continue
        F, sp = _spacing_power(pb[i0:i1], rb)
        sel = (sp > 0.5 * dnu * 0.97) & (sp < 0.5 * dnu * 1.03)
        sel1 = (sp > dnu * 0.97) & (sp < dnu * 1.03)            # the l=0 (and l=2) comb alone repeats every Δν
        ref = (sp > 0.1 * dnu) & (sp < 1.5 * dnu) & ~((sp > 0.5 * dnu * 0.8) & (sp < 0.5 * dnu * 1.2)) \
            & ~((sp > dnu * 0.8) & (sp < dnu * 1.2))
        if sel.any() and sel1.any() and ref.any():
            S2[k] = (F[sel].max() + F[sel1].max()) / np.median(F[ref])
    sm2 = _smooth(lc, S2, SMOOTH)
    k2 = int(np.argmax(np.where(allowed, sm2, -np.inf)))
    w = (np.abs(lc - lc[k2]) < 0.3) & (sm2 > 0.3 * sm2[k2])
    numax_2 = float(np.exp(np.sum(lc[w] * sm2[w]) / np.sum(sm2[w])))

    # third pass: where the power in narrow peaks is. In a window of ± PEAK_HALF Δν the mean over the median of
    # the (unbinned) power is 1 / ln 2 for χ² noise on any smooth level and larger where there are modes; a smooth
    # hump of the background (the granulation shoulder below the modes of a main-sequence star) does not count,
    # nor does it matter whether the l=1 modes are regularly spaced (subgiants).
    numax, flags = numax_2, []
    c3 = np.arange(max(0.5 * numax_2, nu[0] + 2 * dnu), min(1.7 * numax_2, nu[-1] - 2 * dnu), 0.25 * dnu)
    if len(c3) > 8:
        C = np.zeros(len(c3))
        for k, c in enumerate(c3):
            i0, i1 = np.searchsorted(nu, [c - PEAK_HALF * dnu, c + PEAK_HALF * dnu])
            seg = psd[i0:i1]
            med = np.median(seg)
            C[k] = np.mean(np.minimum(seg, PEAK_CLIP * med)) / med - 1.0 / np.log(2.0)
        Cs = _smooth(c3 / dnu, C, PEAK_SMOOTH)
        k3 = int(np.argmax(Cs))
        lo = hi = k3                                          # the contiguous stretch above half the maximum
        while lo > 0 and Cs[lo - 1] > 0.5 * Cs[k3]:
            lo -= 1
        while hi < len(c3) - 1 and Cs[hi + 1] > 0.5 * Cs[k3]:
            hi += 1
        numax_3 = float(np.sum(c3[lo:hi + 1] * Cs[lo:hi + 1]) / np.sum(Cs[lo:hi + 1]))
        if lo == 0 or hi == len(c3) - 1 or abs(np.log(numax_3 / numax_2)) > PEAK_OFF:
            flags.append("peak_off")                          # not where the comb is: the comb's value is kept
        else:
            numax = numax_3
    if snr < SNR_MIN:
        flags.append("weak")
    if spread > 0.05:
        flags.append("dnu_spread")
    if abs(np.log(numax_2 / numax_1)) > 0.3:
        flags.append("two_pass")
    return dict(numax=numax, dnu=dnu, snr=snr, numax_1=numax_1, numax_2=numax_2, dnu_spread=spread,
                flag=";".join(flags))


def _one(job):
    try:
        d = pd.read_parquet(job["path"])
        r = locate(d["freq_uHz"].to_numpy(), d["psd"].to_numpy(), numax_hint=job.get("hint"))
        r["hint"] = job.get("hint", np.nan)
        return dict(star=job["star"], **r), (f"{job['star']}  νmax={r['numax']:.1f}  Δν={r['dnu']:.3f}  "
                                             f"snr={r['snr']:.1f}  {r['flag']}")
    except Exception as e:
        return None, f"{job['star']} FAILED: {e!r}"


def main():
    from . import batch
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stars", nargs="*", help="star names (default: every spectrum in --ps-dir)")
    p.add_argument("--ps-dir", required=True)
    p.add_argument("--out", required=True, help="CSV to write (rows of stars not in this run are kept)")
    p.add_argument("-j", "--jobs", type=int, default=1)
    p.add_argument("--hint-csv", default=None,
                   help="rough νmax per star (columns star or KIC, numax): the search is limited to a factor "
                        f"{HINT_RANGE} around it; stars not in the table are searched over the whole spectrum")
    args = p.parse_args()
    ps = Path(args.ps_dir)
    stars = [batch.star_name(s) for s in args.stars] or batch.stars_in(ps, ".psd.parquet")
    hint = {}
    if args.hint_csv:
        h = pd.read_csv(args.hint_csv)
        hint = dict(zip(h["star" if "star" in h.columns else "KIC"].map(batch.star_name), h["numax"].astype(float)))
    jobs = [dict(star=s, path=str(ps / f"{s}.psd.parquet"), hint=hint.get(s, np.nan)) for s in stars
            if (ps / f"{s}.psd.parquet").exists()]
    print(f"{len(jobs)} stars", flush=True)
    rows, failed, dt = batch.run(_one, jobs, args.jobs,
                                 save=lambda rows: batch.merge_csv(args.out, rows, COLS, sort="numax"))
    batch.report(len(jobs), rows, failed, dt, args.jobs, args.out)


if __name__ == "__main__":
    main()
