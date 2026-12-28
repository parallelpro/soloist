"""Run several chains on one density. During the warm-up they learn a common step size and metric.

Workflow: stage sampling. sample.py makes the chains, nuts.py makes every single step.
"""

import numpy as np

from ..modes.model.regimes import Unfit
from .nuts import Point, StepSize, leapfrog, transition

WINDOWS = 20, 40, 60  # draws per chain after which the metric is learnt again
LAST = 30  # draws per chain for the step alone
KNOWN = 20  # weight of the metric before a window, in draws


class Chains:
    """Several chains that draw x = origin + scale y, with y close to a unit Gaussian.

    scale is an inverse root of the information matrix, upper triangular. The few coordinates that all others depend on (`shared`) are
    in its last rows. The warm-up learns their full covariance, and only the variance of the others. The chains start from draws of
    this Gaussian.
    """

    def __init__(self, density, origin, scale, shared, chains, rng):
        self.density, self.origin, self.scale = density, origin, scale
        self.shared, self.rng = shared, rng
        self.metric, self.map = np.eye(len(origin)), scale
        self.steps = self.diverged = 0
        self.points = [self._start() for _ in range(chains)]
        self.step = StepSize(self._first_step())

    def _local(self, y):
        """The density as a function of y."""
        u, g = self.density(self.origin + self.map @ y)
        return u, None if g is None else self.map.T @ g

    def _start(self):
        """A draw of the Gaussian, moved towards its centre if it lies where the density is zero."""
        y = self.rng.standard_normal(len(self.origin))
        for _ in range(12):
            u, g = self._local(y)
            if g is not None:
                return Point(y, y, u, g)
            y = 0.7 * y
        raise Unfit("no start for a chain near the fit")

    def _first_step(self):
        """A step size with which the energy of every chain stays about the same.

        Without it the first draws diverge, and the learnt step starts far too small.
        """
        step = 1.0
        for point in self.points:
            at = point._replace(p=self.rng.standard_normal(len(point.y)))
            while True:
                new = leapfrog(self._local, at, step)
                if new.g is not None and new.u + 0.5 * new.p @ new.p - at.u - 0.5 * at.p @ at.p < 0.2:
                    break
                step *= 0.7
        return step

    def _advance(self, step):
        """Move every chain by one draw. Returns the mean probability of acceptance."""
        accept = []
        for i, point in enumerate(self.points):
            self.points[i], a, steps, diverged = transition(self._local, point, step, self.rng)
            self.steps += steps
            self.diverged += diverged
            accept.append(a)
        return np.mean(accept)

    def warm_up(self, expired=lambda: False):
        """Learn the step size and the metric. These draws do not count. Stops early when expired() is true."""
        for n in (*WINDOWS, LAST):
            z = []
            for _ in range(n):
                if expired():
                    return
                self.step.learn(self._advance(self.step.step))
                z += [self.metric @ point.y for point in self.points]
            if n != LAST:
                self._learn(np.array(z))
        self.diverged = 0

    def _learn(self, z):
        """Set a new metric from the draws z of a window. The step size is then learnt again."""
        n, k = len(z), len(self.origin) - self.shared
        z = z - z.mean(axis=0)
        old, new = self.metric @ self.metric.T, np.zeros_like(self.metric)
        spread = (np.sum(z[:, :k] ** 2, axis=0) + KNOWN * old.diagonal()[:k]) / (n + KNOWN)
        new[range(k), range(k)] = np.sqrt(spread)
        new[k:, k:] = np.linalg.cholesky((z[:, k:].T @ z[:, k:] + KNOWN * old[k:, k:]) / (n + KNOWN))
        turn = np.linalg.solve(new, self.metric)
        self.points = [p._replace(y=turn @ p.y, g=np.linalg.solve(turn.T, p.g)) for p in self.points]
        self.metric, self.map, self.step = new, self.scale @ new, StepSize(self.step.settled)

    def draw(self, n):
        """The next n draws of every chain: positions (chain, draw, coordinate), and their -ln density."""
        x, u = np.empty((len(self.points), n, len(self.origin))), np.empty((len(self.points), n))
        for j in range(n):
            self._advance(self.step.settled)
            for i, point in enumerate(self.points):
                x[i, j], u[i, j] = self.origin + self.map @ point.y, point.u
        return x, u
