"""The model of the background: granulation, activity and white noise, with the envelope of the oscillations on top.

Workflow: stage background. background.py fits this model to the spectrum.

    S(ν) = W + η²(ν) [ Σ ξ a²/b / (1 + (ν/b)^c)  +  P_g exp(-(ν - νmax)² / 2σ²) ],    ξ = 2 sqrt(2) / π

W is the white noise, η the damping by the exposure time, and P_g, νmax and σ describe the envelope. The sum has three
components with amplitude a, knee frequency b and a common exponent c. One is at low frequency, for activity and slow
trends. The other two are the granulation of Kallinger et al. (2014). Without the first one, the envelope of a star with
low νmax moves to zero frequency to describe the slow trends.

theta holds the parameters in the order of NAMES. All are natural logarithms except the exponent. The functions accept one
star or rows of parameters.
"""

from dataclasses import dataclass

import numpy as np

XI = 2 * np.sqrt(2) / np.pi
NAMES = ["a0", "b0", "a1", "b1", "a2", "b2", "Pg", "numax", "sig_env", "white", "c"]
HARVEY = ((0, 1), (2, 3), (4, 5))  # amplitude and knee of each component
B1, B2, PG, NUMAX, SIG, WHITE, C = 3, 5, 6, 7, 8, 9, 10
KNEES = 0.317, 0.970, 0.948, 0.992  # b = k νmax^e of the two granulation components (Kallinger et al. 2014)
FWHM = np.log(2 * np.sqrt(2 * np.log(2)))  # ln of the full width at half maximum over σ


@dataclass(frozen=True)
class Limits:
    """The bounds that differ between giants and dwarfs: range of the exponent, and largest FWHM of the envelope over νmax."""

    c_lo: float = 2.0
    c_hi: float = 8.0
    fwhm_max: float = 1.0


GIANT, DWARF = Limits(), Limits(c_lo=1.0, fwhm_max=0.6)


def apodization(nu, nyquist):
    """Damping of the power by the exposure time, η²."""
    return np.sinc(nu / (2 * nyquist)) ** 2


def physical(theta):
    """The parameters without logarithms."""
    return np.concatenate([np.exp(theta[..., :C]), theta[..., C:]], axis=-1)


def signal(theta, x, slopes=False):
    """Granulation and envelope at the frequencies x, before the damping. With slopes also the derivatives, in the last axis."""
    theta = np.asarray(theta)[..., None]
    c, lnx = theta[..., C, :], np.log(x)
    out = np.zeros(np.broadcast_shapes(c.shape, lnx.shape))
    D = np.zeros((*out.shape, len(NAMES))) if slopes else None
    for a, b in HARVEY:
        away = lnx - theta[..., b, :]
        u = np.exp(c * away)
        term = XI * np.exp(2 * theta[..., a, :] - theta[..., b, :]) / (1 + u)
        out += term
        if slopes:
            fall = term * u / (1 + u)
            D[..., a], D[..., b] = 2 * term, c * fall - term
            D[..., C] -= fall * away
    numax, sigma = np.exp(theta[..., NUMAX, :]), np.exp(theta[..., SIG, :])
    t = (x - numax) / sigma
    bump = np.exp(theta[..., PG, :] - 0.5 * t * t)
    out += bump
    if not slopes:
        return out
    D[..., PG], D[..., NUMAX], D[..., SIG] = bump, bump * t * numax / sigma, bump * t * t
    return out, D


def components(theta, nu, nyquist):
    """Every part of the model at nu, for one star: low frequency, granulation 1 and 2, envelope, white noise."""
    eta2, p = apodization(nu, nyquist), physical(np.asarray(theta))
    harvey = [eta2 * XI * p[a] ** 2 / p[b] / (1 + (nu / p[b]) ** p[C]) for a, b in HARVEY]
    return *harvey, eta2 * p[PG] * np.exp(-0.5 * ((nu - p[NUMAX]) / p[SIG]) ** 2), np.full_like(nu, p[WHITE])


def usual(numax):
    """Usual granulation amplitude, both knees and envelope width σ for a given νmax (Kallinger et al. 2014)."""
    k1, e1, k2, e2 = KNEES
    return 3382.0 * numax**-0.609, k1 * numax**e1, k2 * numax**e2, 0.66 * numax**0.88 * np.exp(-FWHM)


def guess(nu, power, nyquist, numax):
    """Starting parameters for a fit, from the spectrum and a starting νmax."""
    a, b1, b2, sigma = usual(numax)
    white = float(np.median(power[nu > 0.9 * nyquist]))
    near = abs(nu - numax) < 2 * sigma
    height = max(float(np.median(power[near])) - white, 0.1 * white) if near.any() else white
    # The first component has its knee a decade below b1, and its plateau is what is left at the lowest frequencies.
    b0 = 0.1 * b1
    low = nu < 3 * b0
    plateau = float(np.median(power[low] if low.sum() > 3 else power[:20]))
    plateau = max(plateau - 2 * XI * a**2 / b1, 0.1 * plateau)
    return np.log([np.sqrt(plateau * b0 / XI), b0, a, b1, a, b2, height, numax, sigma, white])
