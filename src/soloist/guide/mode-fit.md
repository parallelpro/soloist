# The mode fit

It needs the S/B spectrum and νmax. A value of Δν is not needed.

1. **Types of modes.** Δν decides whether the dipoles and quadrupoles can be acoustic, blended or mixed, and so which models apply ([types of modes](#types-of-modes)).
2. **Level 0** finds the radial ridge in the folded image (`soloist.explore`) and supplies starts for the dipoles: combs of
   rotationally split mixed modes in giants, the position of every gravity mode in subgiants, nothing for acoustic stars.
   No peaks are detected and no modes are labelled at this level.
3. **Short fits** compare the starts by the first steps of the fit itself. A start that trails the acoustic model or
   another start is dropped.
4. **Level 1** fits the acoustic model and the remaining starts in full. The scores decide.
5. **Level 2**, the extensions, tests one more effect at a time on the adopted fit, which stays as it is, and then fits the
   detected ones together.
6. **Level 3**, the sampling, draws from the full posterior of the final fit. It is off by default.

The gravity modes are described, and their period spacings searched, by regime:

| regime | range | gravity modes |
|---|---|---|
| subgiant | Δν > 25 μHz | up to ten at their own positions around a regular series |
| branch | 9 < Δν ≤ 25 μHz | a dense series, ΔΠ₁ 55–140 s |
| giant | Δν ≤ 9 μHz, νmax > 35 μHz | a dense series, 55–140 or 140–400 s |
| low giant | νmax ≤ 35 μHz | a dense series, 140–400 s |

The regime sets most of the fit. The inlist has what a science case may want to change:

| setting | default | when to change it |
|---|---|---|
| `[explore] mask_lines` | `false` | `true` for Kepler short-cadence spectra |
| `[modes] l0`, `l1`, `l2`, `l3` | by Δν | the [types of modes](#types-of-modes): one that is known for a sample, a degree to leave out, or ranges calibrated for other data than Kepler's |
| `[explore] retain` | 3 | more starts per kind in subgiants: slower, safer |
| `[explore] max_split_branch`, `max_split_clump` | 1.0, 0.1 μHz | core rotators faster than usual. A wider range also finds more false combs |
| `[peakbag] lnk_threshold`, `lnk_ridge`, `lnk_isolated`, `lnk_off_ridge` | 3, 3, 5, 12 | higher for a purer mode list, lower for a more complete one ([detected modes](#detected-modes)) |
| `[peakbag] margin_subgiant`, `margin_giant`, `margin_low_giant`, `margin_quadrupoles` | 15, 0, 20, 15 | higher for fewer false mixed modes ([choice between models](#the-choice-between-models)) |
| `[peakbag] margin_presence` | 5 | higher for fewer false degrees, where `off` is one of several types |
| `enabled` and `detection_gain` in the section of every effect, as in `[extensions.acoustic_glitch]` | off, 5 | see [Level 2](extensions.md) |
| `[sampling]` | off | full posteriors and corner plots, see [Level 3](sampling.md) |

The validation numbers below hold for the defaults. Other constants are in the code, at the top of their module. They balance
speed and convergence, were tuned together on the validation samples and say nothing about a star.

## Types of modes

| type in the model | what it is | in the spectrum | splits |
|---|---|---|---|
| `acoustic` | a pure acoustic mode | one mode per order | by `split_p` |
| `mixed` | acoustic and gravity modes coupled | several per order, each with its inertia ζ | by ζ `split_g` + (1 − ζ) `split_p` |
| `blended` | mixed modes too close to be told apart, of which only those near the acoustic mode are excited | one peak per order, with a width of its own (`broadening1` to `broadening3`: over that of a radial mode) | no |

In giants with suppressed dipoles the one peak per order is what is left of the acoustic mode, not a blend of mixed modes. `blended` describes
their peaks as well, but the name then says more than is known.

The section `[modes]` of the inlist gives the types of every degree, `l0` to `l3`. They combine freely:

| in the inlist | meaning |
|---|---|
| `l1 = "mixed"` | this type in every star, whatever its Δν. Nothing is compared |
| `l1 = "off"` | no modes of this degree in the model |
| `l3 = ["off", "acoustic"]` | the fits decide between these types |
| `l1 = [{ dnu = [25, 90], type = ["acoustic", "mixed"] }, ...]` | one type or several by ranges of Δν, from 0 up without gaps |

Where degrees name several types, every combination of them is a model of its own, and the best score wins after the [margins](#the-choice-between-models). There are three limits: radial modes cannot be mixed, mixed octupoles are not
in the model, and mixed quadrupoles need mixed dipoles. The number of fits is the product of the choices, but only the first ones
settle the ridge and the gravity modes. The others go on from those, and are left out for a ridge or a kind of dipoles that trails by more than 50.

The defaults were calibrated on four years of Kepler data and models of 0.8 to 2 solar masses.

| Δν (μHz) | l = 1 | l = 2 |
|---|---|---|
| above 90 | acoustic | acoustic |
| 40–90 | acoustic or mixed | acoustic |
| 25–40 | acoustic or mixed | acoustic or mixed |
| 20–25 | blended or mixed | acoustic or mixed |
| 3–20 | blended or mixed | blended |
| below 3 | blended | blended |

Radial modes are acoustic and octupoles off in every star. This takes all dipoles as mixed and all quadrupoles as acoustic, and keeps the default for the others:

    [modes]
    l1 = "mixed"
    l2 = "acoustic"

A degree that is off leaves its peaks in the spectrum, and the modes of the other degrees may settle on them. Without l = 1 half of the fits of simulated luminous giants
do not converge (`not_fitted`), and without l = 0 the radial ridge is known only through the usual small separations, so that `eps` has a large error and the quality of the star is `bad`.
Where dipoles have to be mixed, a star without any sign of gravity modes gets the best of its poor starts. A star whose fits all fail in the type that was asked for keeps
another one with the status `incomplete`.

A mixed type gives a period spacing for every star, also where nothing shows one. `dpi_gap` is the lead in score over the best fit with another spacing. Below 3 the spacing
is not measured, and `dpi` stays empty in `summary.csv`.

**The core splitting** can be mistaken in a fit that looks good. The fit takes an outer peak of each triplet for the central one, and ends at twice the true splitting with small errors, or it takes two
of the three peaks for all. So the splittings are scanned after the short fit of a branch giant, in steps of at most 0.05 μHz. After the full fits, for branch giants and subgiants, the leading model starts
again from half its splitting and with the central peak moved to either side, five starts in all. Each gets a short fit, and the best a full fit if it comes close. In 110 simulated branch giants with
νmax 180–280 μHz the splitting is within 20% of the truth in 107, without the two searches in 89. `split_gap` is the lead in score over the best fit with another splitting. It is empty if none came close.

**Mixed quadrupoles** follow from the dipoles: ΔΠ₂ = ΔΠ₁/√3, a coupling of about 0.08 of that of the dipoles, a splitting of the gravity modes 5/3 as large, and a phase that stellar models
put 0.14 below that of the dipoles. The coupling and the phase are fitted, with priors around these values. Mixed quadrupoles need mixed dipoles, and are tried where these win. A scan of the phase and the coupling places
them on the light of the spectrum and starts three full fits. Of 14 subgiants with Δν 28–40 μHz the seven with narrow lines gain 23 to 500 in score and the seven with broad ones nothing. With a phase that is wrong by half an order or more
twelve of them gain at most 3, the two with the clearest modes up to 46.

**Blended quadrupoles of giants.** In a red giant the gravity modes of l = 2 are √3 times denser than those of l = 1 and couple more weakly, so an l = 2 peak is
the sum of many modes, each with a splitting of its own. It says nothing about rotation, and a fit with a splitting takes any
broadening for one. Such a star without mixed dipoles has no `split_p` and no `incl`. In a giant with mixed dipoles both come from the dipoles alone. This makes the errors of
`split_p` right: in 120 drawn spectra the scatter over the error is 1.0 on the branch and 1.1 in the clump, against 1.31 and 1.30 with split quadrupoles.

**Octupoles** are off by default. This tests for them in every star:

    [modes]
    l3 = [
      { dnu = [20, 300], type = ["off", "acoustic"] },
      { dnu = [0, 20], type = ["off", "blended"] },
    ]

Of 272 giants 66 of 69 above Δν 9 μHz have them, with a median gain of 38 in score, and 110 of 129 published octupole modes there are detected (one at positions shifted by 0.06 Δν). Between 6 and 9 μHz it is 23 of 26 stars on the branch or without
a period spacing and 2 of 15 in the clump, below 3 μHz none of 44. Of 14 subgiants with Δν 25–40 μHz 11 have them, and mixed quadrupoles no longer sit on their peaks. In 124 spectra drawn from fits without octupoles they are found once.
With l = 3 in the model, l = 0 and 2 taken for l = 1 and 3 describe a dwarf almost as well, so the ridge is settled without them first. If `l3` is on without the choice, two of 69 stars above
50 μHz, both with wide modes, change to the wrong ridge. A peak where a dipole and an octupole coincide can count for neither, because the fit cannot tell whose it is: 20 of 4,100 clear peaks.

## Gravity modes of subgiants

A subgiant shows a few gravity modes that follow a regular series only roughly. The model is
P_n = ΔΠ₁ (n + ε_g + δ_n), n = 1, 2, 3 ... for up to ten of them:

* The series starts at n = 1 and nothing lies above that mode in frequency. Counted this way ε_g is not free: the
  coupling relation fitted to the modes of 422 stellar models gives 1.78 ± 0.14, so the prior is 1.80 ± 0.15.
* δ_n is the intrinsic scatter, with a prior of 0.06 about the series: the pure gravity modes of 268 stellar models
  scatter by that much.

Level 0 tabulates the evidence for one more dipole peak at every frequency and moves the gravity modes, the coupling and
the dipole offset until the predicted modes collect the most evidence. Level 1 finishes the fits. When an
undetected dipole has an unexplained peak within 0.15 Δν, the fit is repeated from there and kept if its score improves.

`mask_lines` fills ±1 μHz around the 7th and higher harmonics of the long-cadence sampling rate (3965, 4531, 5098 μHz ...),
where Kepler short-cadence spectra carry instrumental lines. The lower harmonics show no line in 126 stacked spectra.

## The choice between models

`score` approximates the evidence of a whole fit: Laplace for all parameters, but with the positions of faint modes averaged out, as those could lie on any of many noise peaks. On the branch and in the clump a mixed model needs
only a higher score than the acoustic one. It must win by 15 in subgiants, where the free positions can bend an
acoustic ridge, and by 20 in low giants, where a branch star can imitate a clump spacing (`margin_*` in `[peakbag]`). Mixed quadrupoles must win by another 15 over single ones, and a degree that could be off by 5 over its absence (`gap_l0` to `gap_l3` are the
leads over the best fit with another type of a degree). A clump comb can
also be an alias. Of the clump spacings that lead by 5 to 20 and have a published value, 53% agree with it (192 Kepler giants), with blended quadrupoles 64% (200), and of those beyond 40 84%.
With the present defaults, in 66 other giants of this kind with a mixed fit, every margin from 0 to 20 gives the same 38 right spacings.

Every fit has a name, the column `best_model` for the adopted one. It says where the fit started, and what was changed since:

| name | start |
|---|---|
| `single` | one peak per order for the dipoles |
| `comb0`, `image1`, `split0` | mixed dipoles of a giant: a period spacing from the search for combs, from the image of the stretched spectrum, or one of these with another core splitting |
| `ridge0_single`, `ridge0_series0`, `ridge0_shifted1` | a subgiant or dwarf on the best radial ridge: single dipoles, gravity modes in a regular series, or shifted from one |
| `ridge1_...` | the same on the second best ridge |
| `comb0_half`, `comb0_half_up`, `comb0_up` ... | an earlier fit started again from another core splitting: half of it, with the central peak moved up or down by half the splitting, or moved by a whole one |
| `comb0-l3-blended`, `ridge0_series0-l2-mixed-a` | an earlier fit with another type for one degree. Mixed quadrupoles have up to three starts, a to c |

The model itself is in the columns `l0` to `l3`, the type of each degree.

`selection_status` says how safe the choice is. `selected`: clear. `inconclusive`: within 10 of these margins, within 3 of
the best fit with another type of dipoles, or a second radial ridge within 20 (`ridge_gap`). `single`: only one kind of model could apply, or was left
after the short fits of giants. `incomplete`: a competing fit did not converge. Look at `models/<star>/comparison.csv` for all but the first.

In giants Level 0 usually sees one radial ridge clearly, and only that one is fitted. If the best fit then has at most three
detected radial modes, or at most twelve modes in all, the models are fitted again on the second best ridge of the image. It is
adopted if it wins by 20. Among 2,635 such Kepler giants this changed 43: Δν is then within 3% of Yu et al. (2018), and was not
before, in 20 of them, and the other way round in 4. A lead of 15 to 20 was more often wrong than right (5 against 10).

`weak_ridge` marks fits with at most one detected radial mode, or at most three modes of degrees 0 and 2 together. The
radial ridge, Δν and the degrees of all modes are then a guess.

A star whose spectrum does not allow a fit (oscillations outside the observed range, no ridge) keeps its row with the
flag `not_fitted` and the `reason`, and the batch goes on.

## Δν and ε

The radial ridge is curved, so its slope and phase depend on where they are read. The tables give them at νmax:

ν(n) = νmax + Δν (n − n_max) + c (n − n_max)², with n_max = νmax/Δν − ε

`dnu` is Δν, `eps` is ε and `curvature` is c in μHz. n_max is no whole number: with the radial mode nearest νmax as reference, the same ridge would
get another ε each time that mode changes, by 0.1 in a giant, and ε against νmax would show stripes. `d01` is taken at νmax as well. The starts of
Level 0 and the fit itself refer to that nearest mode, which changes none of the frequencies.

## Detected modes

Every fitted multiplet gets the evidence for being there, `lnK`, by integrating over its own frequency, power and
linewidth in a window, with its close neighbours refitted and the prediction of the rest of the star as the prior.
Pairs of l = 0 and 2 (1 and 3) are tested together. `lnK_conditional` holds the neighbours fixed.

| `confidence` | rule | `detected` |
|---|---|---|
| `ridge_supported` | lnK ≥ `lnk_ridge` = 3 and a neighbour of the same degree one order away that passes | yes |
| `strong_isolated` | lnK ≥ `lnk_isolated` = 5 | yes |
| `strong_off_ridge` | lnK ≥ `lnk_off_ridge` = 12 but off its ridge (flag kept) | yes |
| `tentative` | passes `lnk_threshold` = 3 only, or has a flag | no |
| `below_cut` | the rest | no |

Acoustic modes also need a frequency error below 0.024 Δν and a place near their ridge (flags
`uncertain_frequency`, `ridge_offset`, `inconsistent_d02`). The mean model contains all fitted modes, detected or not. `lnK` assumes the identification is right. It says
nothing about a wrong ridge.

## From Python

```python
from soloist.peakbag import fit_star

result = fit_star((frequency, snr), numax=120.0, extensions=("helium_glitch",))
result.modes                          # one row per mode
result.best.row                       # pattern, rotation, shared laws
result.extensions["helium_glitch"].row
result.final.row                      # the fit with all detected effects
```

`explore_star` runs Level 0, `refine_star` Level 1, `extensions.extend` and `extensions.combine` Level 2, `sampling.sample` Level 3. The whole pipeline:

```python
from soloist.pipeline import run

report = run("inlist.toml", resume=True, overrides=["project.workers=4"])
print(report["stages"]["peakbag"])
```
