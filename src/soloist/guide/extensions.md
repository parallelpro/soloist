# Level 2: extensions

Effects beyond the regular pattern, tested one at a time on the finished fit. All are off by default.

Every effect has a section of its own in the inlist, with `enabled`, the gain that counts as a detection and what else can be chosen:

```toml
[extensions.magnetic_splitting]
enabled = true

[extensions.acoustic_glitch]
enabled = true
zones = "helium"            # or "convection", "both"
```

| section `[extensions.…]` | effect in the tables | term | further settings | needs |
|---|---|---|---|---|
| `magnetic_splitting` | `magnetic_splitting` | shifts and asymmetric splittings of the dipole gravity modes | | dense mixed dipoles |
| `acoustic_glitch` | `helium_glitch` | oscillation of the acoustic modes with the depth of the helium ionization zone | `zones`, `helium_depths` | any fit |
| | `convection_glitch` | the same for the base of the convection zone, tested beside the helium glitch | `zones`, `convection_depths` | any fit |
| `buoyancy_glitch` | `buoyancy_glitch` | oscillation of the gravity-mode periods | `locations` | dense mixed dipoles |
| `core_env_misalignment` | `core_env_misalignment` | outer layers rotating about another axis than the core: obliquity, both inclinations and rates | `rotation_csv` | dense mixed dipoles |

An effect counts as detected when it gains 5 in `score` (`detection_gain`). Its values are columns such as `helium_glitch_amplitude` or `magnetic_splitting_asym`
in `extensions/extensions_fits.csv`, and the modes fitted with it are in `modes/<star>.<effect>.modes.csv`, in the format of
Level 1. Nothing in `peakbag/` changes.

If more than one effect is detected they go into one fit together, and each is left out in turn. An effect that then
gains less than that beside the others is dropped (`final_error` names it). A magnetic field and a misalignment cannot be in
one model; the one that gains more beside the other effects stays. The `final_*` columns hold the pattern and rotation of this
last fit, with the effects it contains in `final_effects`, and `modes/<star>.final.modes.csv` its modes. Without any detected effect
they repeat Level 1 and there is no such file. In 42 test spectra with up to two injected effects, the single tests found 47 of
the injected effects and 15 others, mostly a buoyancy glitch beside a core field. The combined fit dropped all 15 and kept 44 of the 47.
Trust `final_effects` rather than the single detections.

**Core splittings of clump stars need `buoyancy_glitch`.** Of 92 Kepler clump stars 40 have a detected glitch. It moves the gravity modes by about as much as their small
splittings, and a fit without it takes the shifts for rotation. In 57 simulated clump stars with glitches of 0.03–0.12 orders the splitting is within 20% of the truth in 31 without the extension and in 43 with it,
in 30 without a glitch in 24. Use `final_split_g`, which is the regular splitting where no glitch is detected. Fits started at the true glitch reach 50 of the 57, so the search still misses some.

For a folder of existing fits, switch the effects on in its inlist and `soloist resume`: only this stage runs.

`core_env_misalignment` works from the spectrum alone, but slow aligned outer layers and fast tilted ones can look alike. A known
surface rotation separates them: `rotation_csv` in its section names a table with `star` and `prot`, `e_prot` (days) or
`split_p`, `e_split_p` (μHz). Stars without a row are tested without it. `core_env_misalignment_rate_rejected` marks a period that fits
with neither axis, and `core_env_misalignment_fast_split_p` outer layers faster than the core (`split_p` above twice `split_g`), which
is more likely another departure from the regular pattern than rotation and counts only at a known rate. A buoyancy glitch displaces the same
components: the test is made beside one where that improves the fit.
