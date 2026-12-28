"""Which modes a star can show at its νmax and Δν, and so which models are worth fitting.

Workflow: stage explore. explore/starts.py asks for the regime and the types of modes before it searches for starts, and hands
them on to all later steps. The user sets the types in the section [modes] of the inlist.

The modes of a degree have one of three types (physics.ModelSpec): acoustic, mixed, or blended (one broad peak per order, for
mixed modes too close to be told apart). Or the degree is off, not in the model. If several types are listed for a Δν, the
fits decide (competition.py). By default radial modes are acoustic and octupoles off in every star. The others are

==========  =================  =================
Δν (μHz)    dipoles            quadrupoles
==========  =================  =================
above 90    acoustic           acoustic
40 to 90    acoustic or mixed  acoustic
25 to 40    acoustic or mixed  acoustic or mixed
20 to 25    blended or mixed   acoustic or mixed
3 to 20     blended or mixed   blended
below 3     blended            blended
==========  =================  =================

Dipoles. No stellar model of 0.8-2.0 solar masses has a mixed dipole mode above Δν 90 μHz. Of the good fits of Kepler giants,
1% have a period spacing below 3 μHz, 7% at 3 to 3.5, and 40-83% above.

Quadrupoles. Their gravity modes are √3 times denser than those of the dipoles and couple ten times more weakly.

- 14 Kepler subgiants with Δν 28-40 μHz: mixed quadrupoles gain 23 to 500 in score in the seven with narrow lines, and nothing
  in the seven with broad ones, nor in six stars between 40 and 45 μHz.
- 60 giants with Δν 8-18 μHz: they gain 11 on average with the phase of stellar models, and -2 with a wrong one, so they are
  there. But a wrong phase also gains more than 0 in 41% of the stars, so few of these stars show them one by one.
- No star with Δν 21-28 μHz was tested.

Octupoles. They are off, but can be part of the model, always or where they improve it.

- 272 giants: they raise the score by 38 (median) above Δν 9 μHz, and by 24 on the branch at 7 to 8. Of 129 published octupole
  modes above 9 the fits detect 110 where they may choose, and at most one at positions shifted by 0.06 Δν. In the clump
  they are not seen: the median changes by -4 below 7 μHz.
- 14 subgiants with Δν 28 to 40: the gain is 41 (median), and l = 2 modes no longer sit on the peaks of octupoles.
- Dwarfs: the l = 3 modes are weak, and a model with them can also describe the spectrum with l = 0 and 2 exchanged for l = 1
  and 3. The lead of the right ridge falls from hundreds to about 40 in most. In 2 of 69 stars above 50 μHz, both with broad
  lines, the wrong ridge wins.

The regime of a star says how its gravity modes are described, and which period spacings are searched:

==========  ======================  ==========================================
regime      range                   gravity modes
==========  ======================  ==========================================
subgiant    Δν > 25 μHz             a few at their own positions around a regular series
branch      9 < Δν <= 25 μHz        a dense series with the spacing of the branch
giant       Δν <= 9 μHz and         a dense series with the spacing of the branch
            νmax > 35 μHz           or of the clump
low_giant   νmax <= 35 μHz          a dense series with the spacing of the clump
==========  ======================  ==========================================

Why low giants are searched for clump spacings only: on the luminous branch the mixed modes are closer together than their
rotational splittings and hardly visible. Among 1406 Kepler giants no first-ascent star below νmax 35 μHz has a published
period spacing. Clump stars with one reach down to νmax 25 μHz, with single cases near 20. A search of the branch spacings too
found none in 140 random Kepler giants with νmax 20-35 μHz and took three times as long, although it finds 15 of 35 in
simulated ones, whose modes are ideal. A branch star can imitate a clump spacing, so a mixed model has to win by a margin here
(competition.py).
"""

from dataclasses import dataclass

DNU_DENSE = 25.0  # below this the gravity modes are dense and follow a regular series
DNU_CLUMP = 9.0  # below this a star can be in the helium-burning clump
NUMAX_BRANCH = 35.0  # below this the mixed dipoles of the branch are not resolved in four years of data
BRANCH = (55.0, 140.0)  # dipole period spacing on the red-giant branch, in seconds
CLUMP = (140.0, 400.0)  # the same in the clump and the secondary clump
DEGREES = "l0", "l1", "l2", "l3"


class Unfit(ValueError):
    """The spectrum of a star does not allow a fit. A run notes the reason and goes on with the other stars."""


@dataclass(frozen=True)
class Types:
    """The types that the modes of a degree can have: one, several, or by the large separation (lowest, highest Δν in μHz, type, ...) for every range."""

    l0: str | tuple = "acoustic"
    l1: str | tuple = ((90.0, 300.0, "acoustic"), (25.0, 90.0, "acoustic", "mixed"), (3.0, 25.0, "blended", "mixed"),
                       (0.0, 3.0, "blended"))
    l2: str | tuple = ((40.0, 300.0, "acoustic"), (20.0, 40.0, "acoustic", "mixed"), (0.0, 20.0, "blended"))
    l3: str | tuple = "off"

    def at(self, dnu):
        """The types that each degree can have in a star with this Δν."""
        def of(given):
            if isinstance(given[0], str):  # one type, or several
                return [given] if isinstance(given, str) else list(given)
            return next((list(kinds) for low, high, *kinds in given if low < dnu <= high), None)

        found = {name: of(getattr(self, name)) for name in DEGREES}
        if missing := [name for name, kinds in found.items() if not kinds]:
            raise Unfit(f"no type of modes is given for {', '.join(missing)} at Δν = {dnu:.1f} μHz")
        if all(kinds == ["off"] for kinds in found.values()):
            raise Unfit(f"every degree is off at Δν = {dnu:.1f} μHz")
        return found


@dataclass(frozen=True)
class Regime:
    """How the gravity modes of a star are described, and which period spacings are searched (table at the top of this file)."""
    name: str
    dense: bool  # one regular series of many gravity modes
    ranges: tuple = ()  # dipole period spacings of a dense series to search, in seconds


def regime(numax, dnu):
    """The regime of a star with these νmax and Δν, both in μHz."""
    if not (numax > 0 and dnu > 0):
        raise ValueError("expected positive numax and dnu")
    if dnu > DNU_DENSE:
        return Regime("subgiant", False)
    if dnu > DNU_CLUMP:
        return Regime("branch", True, (BRANCH,))
    if numax <= NUMAX_BRANCH:
        return Regime("low_giant", True, (CLUMP,))
    return Regime("giant", True, (BRANCH, CLUMP))
