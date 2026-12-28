# Validation and known limits

## Validation

The *two-step fit* below is a separate code, not part of the package, that first identifies the modes and then fits them one
by one, with no laws that tie them together.

* 272 Kepler giants with published modes: 8,270 of the 9,558 modes of degrees 0–2 against 8,065 for the two-step fit, at
  2.2 s against 12 s per star and process. In the dense dipole forest a third of the matches could be by chance.
* 120 random Kepler giants with reliable period spacings from the two-step fit, none used in development: ΔΠ₁ agrees
  within 2% for 113. For 52 TESS giants 45 agree.
* The starting patterns of these 272 giants and of the 99 stars below were in the training set of `soloist.explore`. With forests
  trained without the star that is fitted, the 99 stars lose 4 of the 1,620 and 5 of the 957 modes below.
* 1,000 random Kepler giants outside all samples used in development: 55% are `good`, and of the 511 `good` ones in Yu et al. (2018) 0.6% have a Δν more than 3% off. ΔΠ₁ agrees
  within 2% with all 54 published values on the branch and 80% of 77 in the clump. No spacing contradicts the evolutionary state.
* 24,206 Kepler giants, with the extension `buoyancy_glitch`: Δν agrees with Yu et al. (2018) within 3% for 94.9% of 16,085, and for 98.7% of the 11,972 `good` ones.
  Where the fit has a ΔΠ₁, it agrees within 2% with 99.3% of 2,480 values of Li et al. (2024, branch), 83% of 1,292 of Mosser et
  al. (2024, clump) and 84% of 5,380 of Vrard et al. (2016). The fit has no
  ΔΠ₁ for another 14, 209 and 729 of their stars. The spacing contradicts the evolutionary state in 1.1% of 6,429 stars.
  Core splittings on the branch are within 20% of those of Li et al. (2024) in 98% of 1,328 stars. In the clump the published errors are too large for a test.
* 1,000 random TESS giants from the continuous viewing zones: 51% of the fits are `good` at νmax 35–60 μHz, 22% at 10–35 μHz and 1% below. All 140 `good` fits with a
  `good` collapsed echelle have its Δν within 3%. There is no catalogue to test the period spacings of these stars. Where the classifier of the state had the same Δν, the spacing contradicts the state in 4 of 144: clump
  stars at νmax 35–40 μHz that are given the spacing of a branch star with a core splitting above 0.3 μHz.
* 99 Kepler dwarfs and subgiants: 1,620 of 2,256 modes of Lund et al. (2017) in 56 stars against 1,414, and 957 of 1,052
  modes in 38 subgiants with a checked mode list against 889. The two-step fit declines five of the 56 stars, which is 112
  of the additional modes. 9.4 s against 17 s per star and process.
* 50 simulated giants without mixed modes: none is taken for a mixed one. The spacing is right within 1% in 50 of 50
  clump stars and in 30 of 30 branch stars above νmax = 35 μHz.
* Errors of the shared parameters, 120 other simulated giants: with the right ΔΠ₁, the core splitting is within 10% of the
  true one in 54 of 59 clump and 34 of 35 branch stars, around a value 0.001 μHz
  too low. In spectra drawn from the fits of 120 real giants the scatter of ΔΠ₁, ε_g, q, d01, both splittings and the
  inclination is 0.8–1.3 times the error. In the simulated giants, whose modes follow the
  shared laws exactly, the errors are 1.4 to 3 times too large, but for the inclination, where they are right.
* Simulated subgiants from stellar-model frequencies: 145 of 159 dipole modes, 5 false ones. ΔΠ₁ is off by 3% (median)
  with four or more gravity modes in range and by 5% with two or three. None of 24 acoustic spectra turns mixed.
* Extensions, injected into spectra drawn from fitted stars: detected in 80 of 84 branch cases and in 33 of 84 clump cases,
  with no false detection in 320 tests. Octupoles, which are a type of `[modes]` now, are among these numbers with 20 of 20 and 4 of 20.

## Known limits

* In the clump the extensions are weak: magnetic shifts are found in 4 of 16, the helium glitch
  in 6 of 16. On the branch the errors of the buoyancy glitch are right, that of the helium amplitude is about 2 times too small (9 spectra each).
* The errors of the shared parameters describe a Gaussian around one maximum and are too small in places. In four stars sampled with all modes of the model the
  frequency pattern (Δν, ε, δν₀₁, δν₀₂) is 1.2–1.4 times and `split_p` of a main-sequence star up to 3.4 times less certain than its error says. Four stars are no calibration.
* Real giants hardly show the glitch of the convection zone: 1 of 120 branch stars, beside helium. Tested without helium 12 of 120
  would pass, because a glitch at the fraction x of the acoustic radius and one at 1 - x move the modes of one degree alike.
* In hot main-sequence stars with wide modes the l = 0 and l = 1 ridges can be exchanged. It happens in 2 of 99 stars,
  one of them flagged `inconclusive`.
* A single mixed quadrupole in an otherwise acoustic l = 2 ridge is missed, because the model ties all of them to
  one period spacing.
* In some clump stars the two-step fit finds four to six modes more.
* Some stars have several nearly equal maxima, and rounding decides at which one a fit stops. Two runs that differ only
  in rounding gave the same best score within 0.3 for 91 of 99 stars. The largest change was 13, in a subgiant that has several optima.
* The margin 15 of subgiants was set on the samples above.
* Mixed quadrupoles can take a peak that is an octupole, because octupoles are off by default. It happens in two of seven subgiants. Such a mode lies 0.2–0.36 Δν above
  a radial mode and can be much wider than its inertia allows. `l3 = ["off", "acoustic"]` in [`[modes]`](mode-fit.md#types-of-modes) avoids it.
* The error of the phase of quadrupole gravity modes (`e_eps_g21`) describes one narrow maximum. In one subgiant phases 0.06 apart fit equally well, with an error of 0.003.
* The errors of linewidths and powers do not include the uncertainty of the background, which stays fixed in the fit. Below νmax = 20 μHz
  a background drawn from its errors moves widths by 0.25 and powers by 0.14 of their errors in the median, and by 1.2–1.4 at 95%.
* One inclination for the core and the outer layers in the regular fit. The extension `core_env_misalignment` lets them differ. Without a surface
  period it finds 9 of 30 random orientations on the branch and none of 30 in the clump, with one 19 and 9 of 30, and gives no
  detection in 120 aligned spectra. Three of 180 real giants are detected without a period, not confirmed by other means.
