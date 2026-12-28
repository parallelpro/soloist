# evolution: branch or clump

The fourth stage: whether a red giant is on the branch or in the clump, from the shape of its folded spectrum. The mode fit takes nothing
from it, so it is an independent check of the period spacing.

| file | does | start reading at |
|---|---|---|
| `stage.py` | the stage: which stars can be classified, and the table | `run`, `classify_star` |
| `classifier.py` | the folded profile of a star, and the networks that classify it | `profile`, `Classifier` |
| `evolution.npz` | the weights of the networks, for Kepler and for TESS | |
| `figures.py` | the figure of the stage | `evolution` |
