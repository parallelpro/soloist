"""Combine the results of all stages in one table, summary.csv, and judge every star.

Workflow: the last step of a run. driver.py calls it after the stages. The table is made again from the tables of the stages
every time, with a row for every star that has a background fit.

Where the columns come from. νmax is from the background, amplitude and dipole visibility from the collapsed echelle, the rest
from the mode fit. Δν and ε are measured twice: dnu and eps by the mode fit, dnu_collapse and eps_collapse by the collapsed
echelle. final_* are from the fit with all detected effects (stage extensions). *_sampling are medians of the posterior (stage
sampling), *_p16_sampling and *_p84_sampling its 68% interval. ΔΠ1 and its error are empty if another period spacing fits as
well (dpi_gap below 3): then it is not measured.

The column check names contradictions between independent results:

    ridge     the radial ridges of mode fit and collapsed echelle are more than 0.1 Δν apart at νmax. One of them has
              taken another ridge for the radial modes.
    spacing   the period spacing and the evolutionary state contradict each other.

It does not say which of the two is wrong, and an empty check is no proof: both methods can take the same wrong ridge.

There are two verdicts. collapse_quality judges dnu_collapse (collapse.dnu_quality) and does not need the mode fit. quality
judges the mode fit, and quality_reason lists the reasons:

    bad       no_fit             there is no mode fit
              weak_ridge         at most one detected l = 0 mode, or at most three with l = 0 and 2 together
    doubtful  ridge, spacing     see check
              few_radial_modes   at most three l = 0 modes detected
              far_from_numax     Δν is more than 15% above or 25% below what νmax suggests
              dnu_differs        Δν is more than 3% from that of the collapsed echelle
              odd_epsilon        a giant whose ε is more than 0.2 from the usual one at its Δν
              collapse_edge      Δν of the collapsed echelle is at the edge of its range
              inconclusive, incomplete   the selection_status of the mode fit
              weak_comb          a dense series of mixed dipoles that leads the model without them by less than 40 in score
    good      the rest

An odd ε means that Δν is off, because the two trade off along the ridge, or that the ridge is not the radial one. Among 6,174
giants with published radial modes 97 have another ridge in the mode fit. In 88 of them the mode fit has the usual ε and the
published ridge has not. The other 9 have an ε that is odd by 0.2 or more. None of 3,811 good ones outside the training sample
is on a wrong ridge.
"""
import numpy as np
import pandas as pd

from ..config import Sampling
from ..envelope.locate import dnu_scaling
from ..folder import TABLE
from ..peakbag.competition import MIN_GAP
from ..peakbag.regimes import CLUMP, DEGREES, DNU_CLUMP, DNU_DENSE
from ..peakbag.vision.echelle import usual_eps

RIDGE = 0.1  # largest distance of the two radial ridges, in Δν
FAR = -0.25, 0.15  # normal range of Δν around the scaling with νmax
DIFFERENT = 0.03  # largest relative distance of the two Δν
ODD = 0.2  # largest departure of ε from its usual value in giants
FEW_RADIAL = 3  # most detected radial modes that leave the large separation open
WEAK_COMB = 40.0  # lead over the acoustic model below which a period spacing is often an alias or a chance comb
GLOBAL = {
    "background": {"numax": "numax", "e_numax": "e_numax", "flag": "background_flag"},
    "collapse": {k: f"{k}_collapse" for k in ("dnu", "e_dnu", "eps", "e_eps")}
                | {k: k for k in ("A_max", "e_A_max", "V1", "e_V1")} | {"flag": "collapse_flag", "quality": "collapse_quality"},
    "evolution": {"state": "state", "p_rc": "p_rc", "reason": "state_reason"},
}
MODES = {
    "peakbag": {k: k for k in ("best_model", *DEGREES, "dnu", "e_dnu", "eps", "e_eps", "dpi", "e_dpi", "q", "e_q", "split_g", "e_split_g",
                               "split_p", "e_split_p", "incl", "e_incl", "n_detected", "n_l0_det", "weak_ridge", "gap_l1", "dpi_gap",
                               "selection_status")} | {"flag": "peakbag_flag"},
    "extensions": {f"final_{k}": f"final_{k}" for k in ("effects", "dnu", "dpi", "e_dpi", "q", "e_q", "split_g", "e_split_g",
                                                        "split_p", "e_split_p", "incl", "e_incl", "n_detected")},
    "sampling": {f"{k}{q}": f"{k}{q}_sampling" for k in Sampling.corner for q in ("", "_p16", "_p84")} | {"flag": "sampling_flag"},
}
QUALITIES = {"good": ("good",), "doubtful": ("good", "doubtful"), "any": ("good", "doubtful", "bad")}  # those at least as good


def ridge_distance(numax, dnu, eps, other_dnu, other_eps):
    """Distance of two radial ridges at νmax, as a fraction of Δν between -0.5 and 0.5.

    Δν and ε trade off against the curvature of the ridge, so they are not compared one by one.
    """
    return (numax / dnu - eps - numax / other_dnu + other_eps + 0.5) % 1 - 0.5


def verdict(t):
    """The quality of every star of the summary, and the reasons for it."""
    def of(name, default=np.nan):
        return t[name] if name in t else pd.Series(default, t.index)

    fitted, status, check = of("dnu").notna(), of("selection_status", ""), of("check", "").fillna("").astype(str)
    dense = of("dnu") <= DNU_DENSE
    bad = {"no_fit": ~fitted, "weak_ridge": of("weak_ridge", False).astype(str) == "True"}
    doubtful = {k: check.str.contains(k) for k in ("ridge", "spacing")}
    doubtful |= {k: status == k for k in ("inconclusive", "incomplete")}
    doubtful["few_radial_modes"] = of("n_l0_det") <= FEW_RADIAL
    off = of("dnu") / dnu_scaling(of("numax")) - 1
    doubtful["far_from_numax"] = (off < FAR[0]) | (off > FAR[1])
    doubtful["dnu_differs"] = abs(of("dnu") / of("dnu_collapse") - 1) > DIFFERENT
    doubtful["odd_epsilon"] = dense & (abs((of("eps") - usual_eps(of("dnu")) + 0.5) % 1 - 0.5) > ODD)
    doubtful["collapse_edge"] = of("collapse_flag", "").astype(str).str.contains("dnu_edge")
    doubtful["weak_comb"] = dense & of("dpi").notna() & (of("gap_l1") < WEAK_COMB)
    reasons = pd.DataFrame(bad | {k: v & fitted for k, v in doubtful.items()})
    quality = np.where(reasons[list(bad)].any(axis=1), "bad", np.where(reasons.any(axis=1), "doubtful", "good"))
    names = reasons.columns.to_numpy()
    return quality, [";".join(names[row]) for row in reasons.to_numpy(bool)]


def collect(root):
    """The summary as a table by star, or None without a background fit."""
    out = None
    for stage, columns in (GLOBAL | MODES).items():
        path = root / TABLE[stage]
        if not path.exists():
            if stage == "background":
                return None
            continue
        table = pd.read_csv(path).set_index("star")
        table = table[[c for c in columns if c in table]].rename(columns=columns)
        out = table if out is None else out.join(table)
    if "dpi_gap" in out:
        out.loc[out.dpi_gap < MIN_GAP, [c for c in out if c.endswith("dpi")]] = np.nan
    if "dnu" in out and "dnu_collapse" in out:
        far = abs(ridge_distance(out.numax, out.dnu, out.eps, out.dnu_collapse, out.eps_collapse)) > RIDGE
    else:
        far = pd.Series(False, out.index)
    if "dpi" in out and "state" in out:
        # At these Δν the spacings are well below this limit on the branch and well above it in the clump.
        clump = out.dpi > CLUMP[0]
        wrong = (out.get("dnu_collapse", np.nan) <= DNU_CLUMP) & out.dpi.notna()
        wrong &= (clump & (out.state == "RGB")) | (~clump & (out.state == "RC"))
    else:
        wrong = pd.Series(False, out.index)
    out["check"] = [";".join(k for k, bad in (("ridge", a), ("spacing", b)) if bad) for a, b in zip(far, wrong)]
    if "dnu" in out:
        out["quality"], out["quality_reason"] = verdict(out)
    return out


def summarize(root):
    """Write summary.csv and return it, or None without a background fit."""
    out = collect(root)
    if out is None:
        return None
    temporary = root / ".summary.csv"
    out.reset_index().to_csv(temporary, index=False, float_format="%.6g")
    temporary.replace(root / "summary.csv")
    return out


def outcome(root, summary):
    """What a run found, in one line for people."""
    if summary is None:
        return f"Results in {root}"
    counts = summary.quality.value_counts() if "quality" in summary else {}
    verdicts = ", ".join(f"{counts.get(k, 0)} {k}" for k in QUALITIES["any"]) if len(counts) else "no mode fits"
    return f"{root / 'summary.csv'}: {len(summary)} star{'s' * (len(summary) != 1)}, {verdicts}"
