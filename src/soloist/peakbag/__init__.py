"""Peakbagging: frequency, linewidth, power and splitting of every mode of the identification's list.

    python -m soloist.peakbag --bg-dir bg --pmodes-csv pmodes/pmodes_fits.csv --ps-dir ps \\
        --modeid-csv modeid/modeid_fits.csv --out peakbag --plot-dir peakbag_plot --all -j 6

Parts: model (class Fit), rotation (+ rotgrid), significance, l3, fit (fit_star), cli; constants in one file.

The identification (soloist.modeid) hands over one list of modes per star; every listed mode is fitted, nothing
else is, and every mode gets the same significance test.

The list (build_list)
---------------------
One row per mode (m = 0 frequency): l, n_p, n_g, nu, zeta, and the box its frequency may move in (uniform: no prior
centred on the listed value).
    Δν > 25 μHz   the list of soloist.crossings (l = 0, 1, 2 on its smooth ridge and its l=1 relation); boxes ±0.012 Δν
                  (l=0), ±0.015 Δν (l=2), min(0.08 Δν, 0.45 of the gap to the next listed l=1 mode) (l=1)
    below         l=0 and l=2 on the radial pattern of soloist.pmodes, read off the spectrum first as soloist.gmodes
                  does (locate_radial, fit_radial; boxes ±0.04, ±0.05 Δν); l=1 = the m = 0 modes of the soloist.gmodes
                  solution, box min(0.03 Δν, 0.45 of the gap). A star with more than N_SEED_ALL of them (evolved
                  giants: hundreds are predicted, a sixth was ever seen) keeps those whose expected gain in ln L, from
                  the radial-mode heights, the dipole visibility and Γ0 (1 - ζ), against the l=0 / l=2 profiles they
                  lie in, is SEED_GAIN or more (flag l1_selected)
    no usable l=1 solution (gmodes flags no_comb, few_peaks, p_like; no gmodes row): one p-like l=1 mode per order
                  (route p_like; linewidth up to P1_GMAX Δν)
    l=1 pattern too weak (gmodes flag low_snr): no l=1 mode, flag l1_low_snr
    suppressed dipole modes (visibility V1 of soloist.pmodes below V1_SUPPRESSED): no l=1 mode, flag suppressed
Mixed l=2 modes are not modelled: one l=2 mode per order. l=3 modes are not in the list (see below).

The model
---------
Every l=1 and l=2 mode is a rotational multiplet with one frequency (m = 0), one linewidth, one total power:
    m(ν) = b_n + Σ_k Σ_m E_lm(i) (2 P_k / π Γ'_k) / (1 + 4 (ν - ν_k,m)² / Γ'_k²),     Γ'_k = Γ_k + δν_res
    l=2:     ν_k,m = ν_k + m δν_env
    l=1:     ν_k,m = the end of dν/dλ = m [ζ(ν) δν_core + (1 - ζ(ν)) δν_env], λ = 0..1, from ν_k
    l=0, 3:  one Lorentzian
E_lm(i) from one inclination per star; δν_core, δν_env two numbers per star: the splittings follow the two-rate law
exactly. With ζ(ν) of the l=1 relation (giants: from the gmodes parameters) the law is followed along the way,
because a component that crosses a p mode has another ζ than its m = 0 mode (first order, ζ at the m = 0 mode,
misplaces 3% of the components of the test giants by more than 0.03 μHz, 14% of those with ζ 0.5-0.8); without ζ(ν)
(crossings lists) it is first order. The table gives split = [ν(+1) - ν(-1)] / 2 and asym = ν(+1) + ν(-1) - 2 ν(0):
ν(±1) = fc ± split + asym / 2. Likelihood χ² with 2 degrees of freedom on the background-divided spectrum.

The fit (fit_star)
------------------
1. l=0 and l=2 alone on their own stretch of each order, baseline held at 1 (with a free baseline over the whole
   order and the l=1 power not yet in the model, both modes can be given up for a higher baseline).
2. Every l=1 multiplet placed where its whole template gains most in its box, the most p-like first; a single
   strongest peak is an m = ±1 component in an inclined star.
3. Orders one after the other (L-BFGS-B, analytic gradients, frequencies in units of their boxes).
4. Rotation (column `rot`):
   grid   p-mode l=1 (a list of soloist.crossings without mixed modes): soloist.peakbag.rotgrid on this fit with
          every mode a single Lorentzian (rotation_grid): likelihood on a grid of (cos i, δν_s sin i), modes refitted
          at every point, l=1, 2 linewidths tied to the radial ones; the star table gets the posterior medians and
          16-84% ranges (incl, split_env, split_sini with _lo, _hi; dlnL_rot, rot_flag) and the most likely point, at
          which the modes are (incl_best, split_best). With a free linewidth per mode the splitting and the linewidth
          trade off, and a fit that takes modes and rotation in turn ends on broad single peaks (δν_s sin i 0.30 of
          Hall+21's, i 33° too low).
   turns  mixed l=1 modes (the multiplets of g-dominated modes are resolved): modes and (cos² i, δν_core, δν_env)
          in turn. Giants start from the identification's rotation; before the first turn δν_core is scanned
          ±CORE_SPAN around it with the multiplets free to settle again (with the modes held the rotation cannot
          move by more than about a frequency bin), and the new value is kept only if the whole fit gains CORE_GAIN
          in ln L (a wider scan runs into aliases). Then every l=1 multiplet is looked for again in its box
          (moves for RESCAN_GAIN).
   none   no l=1 solution (p_like) or no l=1 mode (suppressed, l1_low_snr): no splitting is fitted; it cannot be
          told from the linewidth of a few broad modes.
5. l=3, significance, errors (modes: inverse Fisher matrix per order; star-level: half the 16-84% range of the
   posterior for `grid`; for `turns` the Fisher matrix of (cos² i, δν_core, δν_env) with the modes of every order
   marginalised, since the rotation and the mode frequencies are correlated; _lo, _hi = value ∓ that error), residual.
One set of rotation columns for every star: rot (grid / turns / none), incl, split_core, split_env, split_sini (each
with _lo, _hi), incl_best, split_best, dlnL_rot, rot_flag. `--free-splittings` (fit_star(free_splittings=True)): every
detected l=1 multiplet whose components are resolved is also fitted with its own splitting, everything else held
(split_free, e_split_free): a test of the two-rate law, which the fit itself follows exactly.

l=3, after the peakbagging
--------------------------
l=3 modes are p-like and carry little power: they are not part of the peakbagging of l=0, 1, 2. Afterwards the
spectrum is collapsed over the orders (l3_scan): one template per order at ν0(n) + Δν/2 - a δν02 with the widths
and (times one visibility) the powers of the radial modes; the gain in ln L against the offset a gives δν03 = a δν02
(d03), one number per star (the l(l+1) scaling of the small separations puts a near 2). If the ridge is there, its
modes are fitted as single Lorentzians (linewidth within a factor 2 of the radial one, power at most L3_PMAX times
the ridge's) and tested like the others.
    Δν > 25 μHz   against the fitted model (what is left over), a in L3_RANGE; taken when it gains L3_GAIN.
    giants        the l=3 mode lies among g-dominated l=1 modes whose seeds have taken part of its power in narrow
                  peaks, so nothing is left over (simulated rotating giants: none of 60 injected l=3 modes kept its
                  degree). The offset is looked for with the l=1 seeds of ζ > L3_ZETA out of the model (a in
                  L3_RANGE_RG, a maximum inside the range); the ridge is then fitted together with the l=1 seeds and
                  kept if the fit loses L3_GAIN_RG without it (dlnL_l3), else the fit of l=0, 1, 2 is restored.

Significance
------------
lnK = ln of the evidence ratio "mode there" / "not there", the quantity nested sampling estimates, by direct
integration with everything else at its fitted value: frequency uniform in the box, height log-uniform between H_MIN
and H_MAX × the median height of the radial modes, linewidth log-uniform between its bounds. The model without the
mode may raise the baseline of its order (a broad weak mode and the baseline trade off). `detected` = lnK >=
LNK_DETECT = 1.5. dlnL = ln L with the mode - without it. A mode that is not detected is reported at its listed
frequency, with the 95% upper limit of its height (h_up, uniform prior).

Residual
--------
After the fit the spectrum divided by the model is searched for excess (means over 1, 3, 9, 27 bins against the
Gamma distribution of noise, with the look-elsewhere factor of the window). The peaks found are counted (n_resid,
z_resid) and flag `unmodelled` is set from N_RESID_FLAG on; they are never added as modes.

Validation
----------
Two test samples: Kepler short cadence, 116 stars with reference mode lists (main-sequence stars, subgiants and 14
giants; our own lists where there is one, else Li et al. 2020, else Lund et al. 2017), and 280 Kepler red giants
with the mode lists of Kallinger's ABBA library.
Noise (the same lists on pure noise, 3 realisations): `detected` in 0.69% of 14,853 seeds of the short-cadence sample
(by route 0.50-0.96%) and in 1.31% of 22,979 seeds of the 280 giants (gmodes route 1.10%, p_like 1.75%); no l=3 ridge
accepted in 1,188 noise spectra (largest gain 10.6). With a height prior uniform up to the same limit the level
depends on the S/N of the star, and without the baseline in the null the p_like stars gave 7-10%.
Short-cadence sample (131 s with 6 workers; per star 9.8 s (median) with the rotation grid, 1.7 s in turns), detected
modes within 1 / 2 / 5% of Δν of the reference lists: l=0 75 / 85 / 91%, l=1 82 / 89 / 92%, l=2 60 / 71 / 83%; its 14
giants l=1 92 / 100 / 100%. l=3 ridge in 38 stars, δν03 / δν02 2.29 (median; 16-84% 2.16-2.45).
Rotation of dwarfs (rot = grid). Hall et al. (2021), 45 stars with rotation detected: δν_s sin i ratio 0.975, 76%
within 20%; i +0.2° (median difference), 10.0° (median |difference|); δν_s ratio 0.984, 51% within 20%. Injection (60
simulated stars through soloist.crossings and this module): detected in 58; median error 1.7° in i, 0.029 μHz in
δν_s, 0.021 μHz in δν_s sin i; truth inside the 16-84% range for 47 / 52 / 53%.
The 280 giants against ABBA (108 s with 6 workers, median 1.6 s per star, 2.6 s with rotation), ABBA modes matched /
detected:
    RGB    l=0 0.974 / 0.939   l=2 0.980 / 0.944   l=1 0.929 / 0.887
           l=3 0.976 / 0.873, by one of our l=3 modes for 65% of the matched
    RC     l=0 0.920 / 0.869   l=2 0.901 / 0.847   l=1 0.905 / 0.882
    no ΔΠ1 l=0 0.891 / 0.861   l=2 0.881 / 0.830   l=1 0.418: one p-like l=1 per order by design, the peaks of a
           forest are not fitted
l=3 ridge kept in 102 of 111 RGB stars (ABBA lists l=3 modes in 93), δν03 / δν02 2.35, δν03 = 0.296 Δν (medians); in
52 of 119 clump stars (ABBA: 32, 18 in common).
The same giants against an independent fit, the blind search for peaks that this procedure replaced: modes detected
in both 1,803 (l=0), 1,599 (l=2), 3,330 (l=1); frequency difference: median 0, robust scatter 0.0022 / 0.0059 /
0.0056 μHz, within one combined error for 94 / 91 / 66%; amplitudes 1.01-1.02, linewidths 1.02 (l=0), 1.07 (l=1).
Detected by one of them only: l=1 2,564 here, 363 by the search (202 not in the list, 161 below lnK 1.5). 15% of the
l=1 modes in both differ by more than 0.03 μHz; among the search's multiplets with 2-3 components found (1,079) 9.6%,
where ABBA does not decide (its peaks favour this procedure in 22 cases, the search in 28, neither in 53). Splittings
here (law) / search (free) 0.999, scatter 3.0%. δν_core / gmodes 0.998 (16-84% 0.992-1.005); inclination - gmodes
0.0°, scatter 1.7°.
Asymptotic parameters refitted from the final frequencies against the identification: RGB (87 stars) ΔΠ1 scatter
0.016 s (0.02%), ε_g 0.024, q -0.0011 (median) and 1.2% (scatter), δν01 0.0012 Δν; RC (68) 0.53 s (0.18%), 0.12, 12%,
0.013. The l=1 frequencies scatter by 0.011 μHz (RGB) and 0.025 μHz (RC) about the relation, 1.4 and 1.8 times their
errors, and a refit does not reduce it. Differences are 1.1-2.0 times the combined formal errors.
Injection, giants (20 spectra per case). Rotating RGB star: false detected modes per star 0.15; l=1 with 3 < H < 10
detected 0.89 resolved, 0.56 unresolved; l=1 with H > 10, not isolated, 0.91; the strong resolved l=1 components found
in 0.86; l=3 keeps its degree in 0.60 of the found. Clump star: l=1 detected 0.72-0.99, false 1.4 per star, l=3 keeps
its degree in 0.22. Simulated giant with the identification's splitting 4% off: recovered within 3%.
Star-level errors of `turns` (20 spectra per case): rotating RGB star (δν_core 0.35 μHz, i 70°) δν_core 0.3495
(median), scatter 0.00075 against a median error of 0.00074 μHz, (fit - injected) / error rms 1.27; i 68.3°, scatter
1.4° against 1.2° (rms 1.67, most of it the offset of -1.7°). Clump star (0.05 μHz, 60°): δν_core rms 0.57, i 60.4°,
scatter 2.6° against 1.8° (rms 1.50). Median errors on the test samples: 179 giants 2.9°, 0.0016 μHz (δν_core),
0.005 μHz (δν_env); the 59 stars of the short-cadence sample fitted in turns 4.2°, 35% of δν_core, 0.03 μHz.
The inclination's offset and errors (the same 20 spectra per case): a scan of ln L over the inclination, everything
else refitted at each value, gives the error of the star table (half-range 1.27° against 1.20° for the RGB star,
1.78° against 1.78° for the clump star; 7 s per star): a grid is not what is missing. The RGB star's offset is there
without noise (68.8°) and gone when the m = ±1 components of the simulated star take the power and linewidth of
their m = 0 mode, as the fit assumes, instead of those of their own ζ: 69.96° (median; scatter 1.09° against an error
of 1.14°, rms 0.95; without noise 70.08°). The clump star has no offset (59.8° without noise); its scatter stays
above the error either way (2.60°, 2.33° against 1.78°). More turns of the fit move the inclination by 0.5° (RGB,
median) and 0.1° (clump) for a gain of 0.2 and 0.1 in ln L, and leave its scatter as it is.
The two-rate law (--free-splittings on the 280 giants): 4,379 multiplets in 171 stars; 12% end on a bound of the
factor (RGB 4%, RC 25%) and are left out. RGB (2,595): free / law 0.9995 (median), scatter 2.4% = the errors (pull
scatter 1.02), no trend with ζ above 0.5, 1.012 ± 0.007 below; RC (1,260): 1.002, scatter 12.6% (pull scatter 0.78). A
line through a star's free splittings: core rate 0.45% below δν_core, envelope rate 0.008 ± 0.002 μHz above δν_env
(87 RGB stars). The option leaves the other columns identical (280 of 280 stars).

Option under test: --smooth (fit_star(smooth=True); SOLOIST_PEAKBAG_SMOOTH=1; off by default)
---------------------------------------------------------------------------------------------
Every mode keeps its own power and linewidth, and they are Gaussian in ln around functions of frequency:
    ln A² = ln A0² - (ν - ν_e)² / 2σ_e² + ln V_l        A² = P x background / attenuation of the sampling: the amplitude²
                                                        in ppm² (P itself when no background is given: simulations);
                                                        V_0 = 1; a mixed l=1 mode: + ln(1 - ζ)
    ln Γ = ln Γ0 + a ln(ν / νmax) + ln W_l              W = 1 except l=2 and p-like l=1 of a giant (free: they stand
                                                        for unresolved mixed modes); a mixed l=1 mode: + ln(1 - ζ)
with priors of width S_LN (0.3 for l=0 and p-mode l=1, 0.4 for l=2, 0.5 for the l=1 modes of a star with mixed modes;
no prior for l=3, and none on the l=1, 2 linewidths of a star with Δν > 25 μHz before the rotation is in the model).
The visibilities ln V_1, ln V_2 have Gaussian priors too (LNV_PRIOR: 1.5 and 0.7, width 0.3; the test samples give 1.6
and 0.7, Hall et al. 2021 use 1.2² and 0.7², Ballot et al. 2011 1.5 and 0.5). Written for the amplitude (the
structure is that of Hall et al. 2021, whose scatter is in the amplitude itself and fitted): A(ν) = A0
exp[-(ν - ν_e)² / 4σ_e²] sqrt(V_l), a Gaussian of width √2 σ_e, visibilities 1.22 and 0.84, and all widths half of
those in ln A² (0.15, 0.2, 0.25; visibilities 0.15).
The functions are fitted to the star's own modes in turn with them (no value from an earlier step), inside hard
bounds (flag law_flag); they go to the star table (LAW_COLS: env_amp = A0 [ppm], env_P0 = A0², env_nu, env_sig = σ_e,
V1_fit, V2_fit (ratios of power), gam_*, and the scatter of the detected modes about them, sd_*). Amplitudes are those
of soloist.spectrum (a sine of amplitude A has the integrated power A²): √2 times the rms amplitudes of Lund et al. 2017.
Every component of a mixed multiplet has the power and the linewidth of its own ζ (ζ(ν) of the relation at its
frequency). Parts that can be switched for tests (smooth="laws+comp" is what True means): `dip` (a dip in the
linewidth for Δν > 25 μHz) and `window` (the exact profile of a mode observed for 1 / res in place of the Lorentzian
of width Γ + res, which makes fitted linewidths about 0.7 bins too small).
Tests (default fit -> option):
- Simulated giants (20 spectra per case): bright resolved mixed modes found 0.86 -> 0.96; scatter of ln Γ about the
  truth 0.92 -> 0.26 (mixed l=1), 0.33 -> 0.16 (l=0); false detected modes per star 0.15 -> 0.30 (RGB), 1.40 -> 0.65
  (clump); δν_core pull rms 1.27 -> 0.99; detected on noise 0.4-1.0% (as before). The inclination of the rotating RGB
  star stays where it was (mean 68.6° -> 68.7° for 70°): without noise the parts comp + window give 70.0°, with noise
  none of the parts moves it. An envelope rate of 0.02 μHz injected in the RGB star: 0.011 (error 0.004, pull rms
  3.7) -> 0.015 (0.006, 1.6); 0.01 μHz in the clump star: 0.002 -> 0.004; none injected: below 0.001 in both.
- 54 main-sequence stars: reference modes within 1 / 2 / 5% of Δν, l=0 69 / 81 / 89% -> 73 / 83 / 91%, l=2 46 / 60 / 77%
  -> 46 / 63 / 80%, l=1 unchanged; Hall+21 (clean): rotation detected in 33 -> 34 stars, δν_s sin i difference / error
  rms 1.48 -> 1.18, |Δi| 9.8° -> 7.9°. 62 subgiants: within two points everywhere. 2.8 s per star as before.
  Against Lund et al. (2017) (54 stars, 610-630 radial modes): linewidth ours / Lund 0.92 with a scatter of 0.20 dex
  -> 0.95, 0.135 dex (within 2 Δν of νmax 0.95 -> 1.02; 0.87-0.90 in the wings either way); amplitude / √2 1.01,
  0.084 dex -> 1.02, 0.055 dex; frequencies: difference / combined error rms 1.48 -> 1.37 (l=0), 1.32 (l=1, both),
  1.57 -> 1.21 (l=2); our errors are 1.05-1.16 of theirs (l=2: 0.84 -> 1.12).
- 280 giants: ABBA modes detected l=0 0.892 -> 0.898, l=2 0.874 -> 0.876, l=1 0.835 -> 0.832 (p-like l=1 matched 0.418
  -> 0.397); radial linewidths against ABBA 1.04 ± 0.149 dex -> 0.96 ± 0.118 dex; amplitude l=0 1.050 ± 0.111 -> 1.033 ±
  0.092; residual peaks 450 -> 497, `unmodelled` 19 -> 23 stars; 1.7 -> 1.3 s per star. The envelope rate rises (RGB
  median 0.0024 -> 0.0070 μHz; above 0.01 μHz in 4 -> 16 of 42 clump stars) and the core rate falls with it (clump:
  -0.4% -> -2.6% against the identification, which has no envelope rate): with the linewidths tied, the width of the
  p-dominated modes is no longer free to hold the envelope splitting.
- The functions on the real stars (medians): envelope centre 0.99 νmax (giants), 1.00 νmax (dwarfs and subgiants),
  σ_e 0.16 and 0.15 νmax, V_1 1.5 and 1.6, V_2 0.74 and 0.69, linewidth exponent 1.2 and 1.7; scatter of the detected
  modes about them 0.17-0.25 in ln. The visibility priors and the change to the amplitude move no headline number by
  more than its scatter.
- Parts: `comp` alone is the default fit within its scatter (RGB inclination against the identification 1.19° ->
  0.95°); `dip` ends on a bound in 34 of 100 stars and gains nothing; `window` gains nothing on the real stars for
  2-3 times the time (radial linewidth against ABBA 1.02) (both tested on an earlier version of the option).

Against published peakbagging (Lund+17, Davies+16, Hall+21, Nielsen+21 (PBjam), Handberg & Campante 2011,
Appourchaux+12, Benomar+18, Corsaro+15, Kallinger 2019 (ABBA), Mosser+18)
-------------------------------------------------------------------------------------------------------------
Not here, and in one or more of them: frequency ratios r01, r10, r02 and second differences with their correlation
matrices, and the covariance of the frequencies (Lund, Davies); posteriors by sampling (all Bayesian ones; here the
maximum and the Fisher matrix, a grid for the rotation of dwarfs); the asymmetry of the line profiles (Benomar+18: one
parameter per star, frequencies biased by up to 1σ in the best stars when it is ignored); a linewidth function with
the dip (Lund's Eq. 4.7 with the trends of their Table 4 as priors, or the Gaussian process of Hall) and a fitted,
not fixed, scatter about the functions (Hall); the background refitted with the modes (Lund, Hall; Davies,
Appourchaux, Corsaro hold it as we do); the weaker mode of an l=2,0 or l=3,1 pair tested given the stronger one
(Davies, Lund); the other identification of the ridges fitted and compared (Handberg & Campante, Appourchaux);
frequencies corrected for the line-of-sight velocity (Lund: left to the modeller).
Here, and not in them: mixed l=1 multiplets on the two-rate law with ζ along the way (Corsaro, Kallinger: every
component an independent peak; Mosser: the same law, peaks fitted one by one); a detection level calibrated on noise;
seconds per star. The default fit has no tie between the modes of a star at all, where every paper on main-sequence
stars has one (non-radial amplitudes and linewidths interpolated from the radial ones: Lund; one height and one
linewidth per order: Davies, Appourchaux; functions with scatter: Hall): --smooth is that tie.

Known limitations
-----------------
- Where this fit and the blind search disagree (9.6% of the best multiplets), nothing says which is right; the strong
  resolved l=1 components of simulated rotating giants are found in 0.86 of the cases (by the search: 0.96).
- l=3 in clump stars: the ridge is kept in 52 of 119 while ABBA has l=3 modes in 32 (18 in common); in simulated clump
  stars the offset is rarely found.
- Rotation: `turns` for subgiants with mixed modes is untested; giants without rotation in the identification start
  from a generic grid; the inclination of the simulated rotating RGB star is 1.7° low when its components have the
  power and linewidth of their own ζ; giving the fit that description (--smooth) removes the offset only without
  noise, so its cause is not known (not a matter of the errors: a scan of ln L gives the same ones; Validation); the
  clump star's inclination scatters by 2.3-2.6° against an error of 1.8°, unexplained; the ranges of `grid` are too
  narrow; the free splittings ask for an envelope rate 0.008 μHz above the fitted one in RGB stars.
- Of the ABBA l=1 modes of RGB stars still unmatched (7%), six in ten are farther than 0.03 μHz from every predicted
  component (the identification, not the fit); one in seven was predicted but too faint to be seeded.
- Not here: posterior samples, amplitudes of undetected modes, mixed l=2 modes.
- What published peakbagging has and this has not: the section above.
"""
from ..modeid import make_list as build_list  # noqa: F401
from .constants import *  # noqa: F401,F403
from .fit import components, fit_star  # noqa: F401
from .l3 import l3_add, l3_scan  # noqa: F401
from .model import Fit, vis  # noqa: F401
from .rotation import rotation_grid  # noqa: F401
from .significance import lnk  # noqa: F401
