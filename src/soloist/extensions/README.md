# extensions: Level 2

Further effects, tested on the finished fit of a star. Each is one more term of the same model. What they are and how well they are
found: [guide](../guide/extensions.md).

```python
from soloist.extensions import HeliumGlitch, combine, extend
found = extend(result, ["buoyancy_glitch", HeliumGlitch(depths=(0.15, 0.40))])   # result of fit_star
final = combine(result, found)
```

**The effects**, one module each. The class of an effect has its term, its starts, its values and its settings, which are those of the
section with the same name in the inlist.

| file | effect | class | section |
|---|---|---|---|
| `magnetic_splitting.py` | magnetic field in the core | `MagneticSplitting` | `[extensions.magnetic_splitting]` |
| `acoustic_glitch.py` | helium ionization zone, base of the convection zone | `HeliumGlitch`, `ConvectionGlitch` | `[extensions.acoustic_glitch]` |
| `buoyancy_glitch.py` | sharp structure in the core | `BuoyancyGlitch` | `[extensions.buoyancy_glitch]` |
| `core_env_misalignment.py` | outer layers that rotate about another axis than the core | `CoreEnvMisalignment` | `[extensions.core_env_misalignment]` |

**What they share**

| file | does |
|---|---|
| `effect.py` | `Effect`, the test that every effect goes through, and `Extension`, its outcome |
| `glitch.py` | the scan of the position of a glitch, and its fit |
| `single.py` | `extend`: every effect on its own. The list `EFFECTS` |
| `combined.py` | `combine`: the detected effects in one fit, without those that the others explain |
| `store.py` | reopens the saved fits of a star: the adopted one of Level 1 and the final one of Level 2 |
| `stage.py` | the stage: which effects are tested, on which stars |
| `figures.py` | the figure of the stage: the gain of every effect |

A new effect is a new class with `starts` and `values`, a line in `EFFECTS`, its section in `config.py`, a line in `_effects` of `stage.py`, and its results in
the list `VALUES` of `figures.py`.
