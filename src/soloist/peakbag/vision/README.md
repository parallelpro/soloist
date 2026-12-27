# vision: Level 0, the starting patterns

Finds ridges and series of gravity modes in images of the spectrum, without measuring a single frequency first. It only
supplies starts. The likelihood of the fits that follow decides between them, so a wrong first guess costs time, not a wrong result,
as long as the right one is among the starts.

| file | does | used for |
|---|---|---|
| `starts.py` | the entry (`starts`): what to look for in each regime, and the list of starts | all stars |
| `echelle.py` | folds the spectrum with many spacings and curvatures, finds up to 14 ridges, and describes each by its image (`find`) | all stars |
| `forests.py` | two small trained forests: which ridge is the radial one, and its δν₀₂ | all stars |
| `models.npz` | the forests | |
| `ridges.py` | ranks the ridges, keeps up to four, moves them onto the light (`search`) | all stars |
| `period.py` | the period spacing in which the light between the ridges lines up (`spacings`) | clump, subgiants |
| `combs.py` | candidate combs of mixed modes, separately for branch and clump (`spacings`) | giants |
| `stretched.py` | the search behind `combs.py`: spacing, coupling and rotational splitting together, as a Fourier sum over the bright bins | giants |
| `gpositions.py` | the position of every gravity mode, from a map of the evidence for one more peak at each frequency (`positions`) | subgiants |

```
echelle + forests -> ridges -> giants:     stretched, period -> combs ------+-> starts
                            -> subgiants:  period -> gpositions ------------+
                            -> main sequence: the ridges alone -------------+
```

The forests are the only trained part. They learned from the features of `echelle.py` for 1,406 Kepler stars and need a new
training when those features change.
