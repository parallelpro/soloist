"""Amplitude of the radial modes, and visibilities of the other degrees, from the folded spectrum.

Workflow: stage collapse. collapse.py calls it once Δν and ε are known.

The phase is x = ν/Δν - ε, so a radial mode has an integer x. The power is summed in fixed regions of the phase (Stello et al.
2016, PASA 33, e011) over the ORDERS radial orders closest to νmax. The errors are those of the noise only: a point of S/B
scatters by its mean, so its variance is taken as (S/B)²/2.

Stars with suppressed dipole modes have V1 well below the 1.3-1.5 of normal giants. Checks:

- V1 against Stello et al. in 70 stars: r = 0.96, scatter 0.13, higher by 0.1-0.2. V1 < 0.8 finds 83% of the suppressed
  stars, with 2% false positives.
- A_max over sqrt(Pg Δν / 3.04) of the background fit is 0.95-1.02 in 300 giants.
- In dwarfs with δν02 below 0.08 Δν the regions cut through the ridge of l = 2.
"""

import numpy as np

REGIONS = {0: (-0.06, 0.10), 3: (0.10, 0.25), 1: (0.25, 0.78), 2: (0.78, 0.94)}
ORDERS = 4


def _orders(nu, numax, dnu, eps):
    """The radial orders closest to νmax, and the phase of every point. The phase is NaN outside these orders."""
    middle = numax / dnu - eps
    n = np.arange(np.floor(middle) - ORDERS, np.ceil(middle) + ORDERS + 1)
    n = n[np.argsort(abs(n - middle))[:ORDERS]]
    x = nu / dnu - eps
    order = np.floor(x - REGIONS[0][0])
    return n, np.where(np.isin(order, n), x - order, np.nan)


def visibilities(nu, snr, numax, dnu, eps):
    """V_l² of l = 1, 2 and 3: the power above the background (S/B - 1) relative to that of l = 0. It can be negative."""
    _, x = _orders(nu, numax, dnu, eps)
    sums = {}
    for degree, (low, high) in REGIONS.items():
        y = snr[(x >= low) & (x < high)]
        sums[degree] = np.sum(y - 1), np.sqrt(0.5 * np.sum(y**2))
    (radial, noise), out = sums.pop(0), {}
    for degree, (power, error) in sorted(sums.items()):
        good = radial > 0 and power != 0
        out[f"V{degree}"] = power / radial if radial > 0 else np.nan
        out[f"e_V{degree}"] = abs(power / radial) * np.hypot(error / power, noise / radial) if good else np.nan
    return out


def radial_amplitude(nu, snr, background, numax, sig_env, dnu, eps, nyquist):
    """Amplitude of the radial modes at νmax and its error, in ppm.

    background is what the spectrum was divided by, in ppm²/μHz. A mode at ν_n has the power A² G(ν_n), where G is the envelope
    of the background fit, so A² = Σ P_n / Σ G(ν_n). The result is NaN if the l = 0 regions have no power above the background.
    sqrt(Pg Δν / 3.04) measures the same from the power of all degrees.
    """
    n, x = _orders(nu, numax, dnu, eps)
    m = (x < REGIONS[0][1]) & np.isfinite(background)
    y = snr[m] * (scale := background[m] / np.sinc(nu[m] / (2 * nyquist)) ** 2 * np.median(np.diff(nu)))
    power, weight = np.sum(y - scale), np.sum(np.exp(-0.5 * (((n + eps) * dnu - numax) / sig_env) ** 2))
    if not (power > 0 and weight > 0):
        return np.nan, np.nan
    amplitude = np.sqrt(power / weight)
    return amplitude, np.sqrt(0.5 * np.sum(y**2)) / (2 * amplitude * weight)
