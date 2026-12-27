# Level 3: sampling

The fits give the maximum of the posterior and errors from its curvature. Where a posterior is skewed or two parameters trade off against each other,
as the splitting and the inclination of a main-sequence star do, that is not enough. This stage draws from the posterior itself:

```toml
[sampling]
enabled = true
stars = ["KIC10963065"]     # empty: all stars whose fit has at least min_quality
corner = ["dnu", "split_p", "incl"]

[sampling.priors]
split_p = ["normal", 0.9, 0.1]      # for example from a surface period
```

It starts from the final fit, that of Level 2 if an effect was detected and that of Level 1 otherwise, and changes nothing in it. The sampled model is that of the fit
with its detected modes only, fitted once more before the first draw. All parameters of the star, the residuals of every detected mode and their scatter are drawn together with the No-U-Turn sampler. The chains run until every parameter
of the star has `min_ess` effective draws and R̂ ≤ 1.01. A star that does not get there in `max_minutes` is flagged `not_converged` and has no quantiles;
its draws are kept for a look.

* **Priors** in `[sampling.priors]` act on the sampling only, because those of the fit enter the scores that choose the model. `"fit"` keeps the prior of the fit.
  The others are distributions of the parameter itself, in the unit of the tables: `["normal", mean, sd]`, `["lognormal", median, sd of ln]`, `["uniform", low, high]`.
  The inclination is `"isotropic"` by default. The prior of the fit is close to that but avoids 0° and 90°. Those of the splittings in the fit are lognormal: `split_p` has the
  median 0.007 Δν (at most 0.45 μHz) and a width of 0.85, `split_g` 0.025 Δν (at most 0.4 μHz) and 0.6. A star whose fit lies outside of a uniform prior is `not_fitted`.
* **The posterior belongs to one model.** It does not contain another radial ridge, another period spacing or the chance that the star has no mixed modes.
  A narrow posterior is no proof of the identification.
* **`corner`** can name any column of the samples. With the samples kept, `soloist resume` after a change of it draws the figures again and samples nothing.
* **Selection.** `min_quality` uses `quality` of `summary.csv`. `stars` names stars whatever their quality.
* **Batches.** Results are stored after every batch, so a small `project.batch_size` loses less when a long run is interrupted.

**Detected modes only.** An undetected gravity-dominated mode of a subgiant has a line narrower than a frequency bin and may lie anywhere within tens of bins. Its likelihood has a maximum at every noise
peak, and the chains hang there. So the undetected modes are left out: at their frequencies the model has the background alone. The physics, the priors and the labels stay. What this costs:

* The absence of a mode no longer says anything about the star. In two giants, with 153 of 202 and 48 of 85 modes left out, the posterior of ΔΠ₁ is 2.2 and 1.5 times as wide as with all modes. The other
  parameters of the star agree within one width, but the laws of the powers are those of the modes that stand out: `visibility1` rises by 24 and 11%, and `envelope_center` moves by 2 widths in one.
* `lnp` of the draws cannot be compared with the scores of the fits. The column `fit` of `parameters/` is the maximum of the sampled model, the values of the fit itself are in the tables of Levels 1 and 2.
* The left-out modes stay in `modes/` without quantiles. `n_modes` and `n_left_out` count both kinds.

**What to expect.** On one core two giants took 45 s each (5 and 13 min with all modes), two main-sequence stars 2 and 7 min, two subgiants with mixed quadrupoles 2 and 13 min, with 400–5,800 draws.
The posteriors of Δν, ε, δν₀₁ and δν₀₂ are 1.1–2.1 times wider than the errors of the fit, those of ΔΠ₁ in the giants and one subgiant 1.5–2.6 times.
In the main-sequence stars `split_p` is 3.7 and 1.4 times and the inclination 2.0 and 1.4 times wider, because the two trade off.

* **Not every star converges.** One of the subgiants with mixed quadrupoles and a third main-sequence star did not in 30 minutes. In the first the chains disagree on the core splitting (0.4 to 2.4 μHz): its axis points
  almost at us (4–8°), so that the side components are too faint to fix it. In the second one of the four chains stays in a narrow peak of the splitting.
* **`other_solution`**: without the undetected modes the star has its maximum elsewhere, more than 5 errors of the fit away in some parameter (`moved`), and the posterior is that of the new place. Then look at both. In one subgiant
  the core splitting went from 0.52 to 0.28 μHz, and the full model also scores 106 higher there: the fit had missed the better solution.
* **Chains that agree do not prove that there is only one maximum.** One of the main-sequence stars, sampled with all modes, has a second one with nearly the same score, Δν 0.6 μHz higher, where a weak radial mode takes another
  peak. Of 20 chains started at the fit one went there, and none of the four of the final run.
* **`divergent`** marks more than 1% of draws whose trajectory ended at a wall or in a sharp corner. The quantiles are given, but look at the corner plot: often a uniform prior cuts the posterior.
