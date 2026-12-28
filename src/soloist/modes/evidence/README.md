# evidence: which modes the spectrum shows

| file | does |
|---|---|
| `predictive.py` | groups overlapping modes, and predicts a window from the rest of the star |
| `window.py` | the likelihood in one window with and without a mode, integrated |
| `detection.py` | from that, the evidence lnK of every mode |
| `confidence.py` | which modes are detected, from lnK and the neighbours (`Cuts`) |
