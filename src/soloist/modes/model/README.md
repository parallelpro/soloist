# model: from the parameters of a star to its spectrum

Each file uses only files above it.

| file | does |
|---|---|
| `regimes.py` | which types of modes a star of given Δν can have, and which period spacings are searched |
| `physics.py` | what a model contains (`ModelSpec`), and the formulas its parts share |
| `coordinates.py` | the fitted coordinates by name, and what one unit of each means |
| `resonances.py` | the few gravity modes of a subgiant, around a regular series |
| `relation.py` | the phases of acoustic and gravity modes and their coupling |
| `roots.py` | the modes: labelled roots of the relation, with their derivatives |
| `components.py` | frequency, power and width of every rotationally split component |
| `priors.py` | the priors of the shared parameters |
| `spectrum.py` | the spectrum of these components, its likelihood, gradient and Fisher information (`StellarModel`) |
