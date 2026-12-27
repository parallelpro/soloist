"""The No-U-Turn sampler: one step of a chain.

Workflow: stage sampling. chains.py calls `transition` for every draw.

A trajectory of the Hamiltonian u(y) + p² / 2 doubles in a random direction until it turns back on itself. The next draw is one of
its points, chosen by their weight (Hoffman & Gelman 2014, with the multinomial weights and the criterion of Betancourt 2017). The
metric is one: the caller chooses coordinates y in which the density is close to a unit Gaussian (chains.py).
"""

from typing import NamedTuple

import numpy as np

DIVERGED = 1000.0  # energy error at which the integration has left the density
MAX_DEPTH = 8  # doublings of a trajectory


class Point(NamedTuple):
    """Position y and momentum p on a trajectory."""
    y: np.ndarray
    p: np.ndarray
    u: float  # -ln density
    g: np.ndarray | None  # its gradient


class Tree(NamedTuple):
    """A piece of a trajectory. first and last are in the direction of integration."""

    first: Point
    last: Point
    momentum: np.ndarray  # summed over the points
    weight: float  # ln of the summed weights
    draw: Point
    going: bool  # neither turned back nor diverged
    accept: float  # summed probability of acceptance
    steps: int
    diverged: bool


class Transition(NamedTuple):
    """The next point of a chain, and how the trajectory went."""
    point: Point
    accept: float  # mean probability of acceptance, which sets the step
    steps: int
    diverged: bool


def leapfrog(density, at, step):
    """One step of the integration."""
    p = at.p - 0.5 * step * at.g
    y = at.y + step * p
    u, g = density(y)
    return Point(y, p if g is None else p - 0.5 * step * g, u, g)


def _turning(momentum, a, b):
    """Whether a piece of trajectory between a and b turns back on itself."""
    return momentum @ a.p <= 0 or momentum @ b.p <= 0


def _join(a, b, draw):
    """Join two neighbouring pieces, b after a. The checks across the seam catch a turn that the sum over the whole piece hides."""
    momentum = a.momentum + b.momentum
    going = a.going and b.going and not (
        _turning(momentum, a.first, b.last)
        or _turning(a.momentum + b.first.p, a.first, b.first)
        or _turning(a.last.p + b.momentum, a.last, b.last)
    )
    return Tree(a.first, b.last, momentum, np.logaddexp(a.weight, b.weight), draw, going,
                a.accept + b.accept, a.steps + b.steps, a.diverged or b.diverged)


def _grow(density, at, step, depth, energy, rng):
    """2^depth more points after the point `at`."""
    if depth == 0:
        new = leapfrog(density, at, step)
        gain = energy - new.u - 0.5 * new.p @ new.p if new.g is not None else -np.inf
        diverged = not gain > -DIVERGED
        return Tree(new, new, new.p, gain, new, not diverged, float(np.exp(min(0.0, gain))), 1, diverged)
    a = _grow(density, at, step, depth - 1, energy, rng)
    if not a.going:
        return a
    b = _grow(density, a.last, step, depth - 1, energy, rng)
    if not b.going:
        return b._replace(accept=a.accept + b.accept, steps=a.steps + b.steps)
    take = np.log(rng.uniform()) < b.weight - np.logaddexp(a.weight, b.weight)
    return _join(a, b, b.draw if take else a.draw)


def _reversed(tree):
    """The same piece in the other direction."""
    return tree._replace(first=tree.last, last=tree.first)


def transition(density, at, step, rng):
    """Make one draw, starting from the last one, `at`.

    density(y) returns -ln density and its gradient, or (inf, None) where the density is zero.
    """
    start = at._replace(p=rng.standard_normal(len(at.y)))
    energy = start.u + 0.5 * start.p @ start.p
    tree = Tree(start, start, start.p, 0.0, start, True, 0.0, 0, False)
    for depth in range(MAX_DEPTH):
        # A piece that goes back in time is joined in front of the trajectory. Momenta always point forward.
        forward = rng.uniform() < 0.5
        new = _grow(density, tree.last if forward else tree.first, step if forward else -step, depth, energy, rng)
        accept, steps, diverged = tree.accept + new.accept, tree.steps + new.steps, new.diverged
        if not new.going:
            tree = tree._replace(accept=accept, steps=steps, diverged=diverged)
            break
        draw = new.draw if np.log(rng.uniform()) < new.weight - tree.weight else tree.draw
        tree = _join(tree, new, draw) if forward else _join(_reversed(new), tree, draw)
        if not tree.going:
            break
    return Transition(tree.draw, tree.accept / tree.steps, tree.steps, tree.diverged)


class StepSize:
    """Learns the step size that gives a certain mean probability of acceptance (dual averaging of ln step)."""

    TARGET = 0.8

    def __init__(self, step):
        self.step, self.centre = step, np.log(2 * step)
        self.n, self.error, self.mean = 0, 0.0, 0.0

    def learn(self, accept):
        """Take one more probability of acceptance into account."""
        self.n += 1
        self.error += (self.TARGET - accept - self.error) / (self.n + 10)
        log = self.centre - np.sqrt(self.n) / 0.05 * self.error
        self.mean += self.n**-0.75 * (log - self.mean)
        self.step = float(np.exp(log))

    @property
    def settled(self):
        """The step size for the draws that count, a mean over what was learnt."""
        return float(np.exp(self.mean)) if self.n else self.step
