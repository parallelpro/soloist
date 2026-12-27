# Global parameters, evolutionary state and quality

How far to trust a row of `summary.csv`.

The mode fits do not replace νmax and Δν. A scaling relation needs one mean Δν, measured the same way in every star.
In the mode fit Δν is the local spacing at one order of a curved ridge, and it trades off against ε and the
curvature. The collapsed echelle also works on spectra that are too noisy for single modes. `summary.csv` has both, and the choice is yours:

* `dnu_collapse` and `eps_collapse`, from `soloist.envelope.collapse`, with the verdict `collapse_quality`. The usual choice for scaling relations: for 881 Kepler giants
  fitted from νmax alone, spread evenly over νmax 3–283 μHz, the robust scatter against Yu et al. (2018) is 0.67%, against 0.95% for the mode fit.
* `dnu` and `eps`, from the mode fit, with the verdict `quality`. They need resolved modes, and are the better ones where `collapse_quality` is `bad`.

| `collapse_quality` | when | giants | `dnu_collapse` more than 3% from Yu et al. (2018) | the same for `dnu` |
|---|---|---|---|---|
| `good` | none of the below | 75% | 2.1% | 1.7% |
| `doubtful` | a ridge may be another one or a spike (`w_floor`, `h0_lt_h2`, `eps_bound`, `d02_bound`, `d01_bound`), or the ridges gain less than 300 in ln L over a flat profile | 20% | 15% | 13% |
| `bad` | Δν at the edge of its range (`dnu_edge`), or a gain below 100 | 5% | 39% | 27% |

These are the 7,977 giants of Yu et al. with an odd KIC number. The limits were set on the others. The stars of Yu et al. are clean: among all 24,206
Kepler giants 53% are `good` and 23% `bad`. In 38 difficult giants with an l = 0 ridge marked by an expert who had
not seen the fits, `collapse` has the same ridge in 12 of 12 `good` ones, but only in 14 of the 26 others. The mode fit has it in 36.

`soloist.envelope.evolution` classifies giants with Δν up to 25 μHz as `RGB`, `RC` or `uncertain`. On 2,532 held-out Kepler giants
93% get a confident state and 99.5% of those are right. It needs no resolved mixed modes, so it also works where the best
model is acoustic: among 236 random Kepler giants, 95 have no period spacing, and 60 of those get a confident state.
TESS stars need their processed light curve (`lightcurves.save_lightcurves`, on by default) and at least a year of data.
Shorter data, or a background fit without a trusted νmax, give `uncertain`.

Neither stage hands anything to the mode fit, so they can check it. The column `check` of `summary.csv` lists

* `ridge`: the radial ridges of `collapse` and of the mode fit lie more than 0.1 Δν apart at νmax. This is the case for 3 of
  120 random giants with reliable period spacings, and for 21 of 116 others, where most acoustic fits are flagged too.
* `spacing`: the period spacing contradicts the evolutionary state (1 of 134 random giants that have both).

A check does not say which of the two is wrong, and its absence proves nothing, as both can take the same wrong ridge.

The column `quality` condenses the checks, the choice between the models and the number of detected modes into `good`,
`doubtful` or `bad`, and `quality_reason` lists the reasons:

| `quality` | reasons |
|---|---|
| `bad` | `no_fit`, `weak_ridge` |
| `doubtful` | `ridge`, `spacing`; `few_radial_modes`: at most three detected; `far_from_numax`: Δν more than 15% above or 25% below what νmax suggests; `dnu_differs`: more than 3% from that of `collapse`; `odd_epsilon`: ε of a giant more than 0.2 from the usual one at its Δν; `collapse_edge`: Δν of `collapse` at the edge of its range; `inconclusive`, `incomplete`; `weak_comb`: ΔΠ₁ from a comb that leads the acoustic model by less than 40 |
| `good` | none of these |

The rules were set on the giants with an even KIC number and tested on 12,069 others. None of the truths below enters a fit. These fits split the
quadrupoles of all giants, unlike the present default, with which 55% of 1,000 other giants are `good` and 0.6% of those have a wrong Δν:

| `quality` | giants | Δν more than 3% from Yu et al. (2018) | ΔΠ₁ more than 2% from published values |
|---|---|---|---|
| `good` | 49% | 1.1% of 5,483 | 7.4% of 2,744 |
| `doubtful` | 28% | 11.7% of 2,292 | 28.4% of 542 |
| `bad` | 23% | 49% of 202 | – |

Among the `good` fits 0.4% have another Δν above νmax = 35 μHz, 2.5% at 20–35 and 6% below. Of their clump spacings at 20–35 μHz 13% differ from the published ones, mostly by an alias.

The switches are `pipeline.collapse` and `pipeline.evolution`. Without them the mode fits are the same.
