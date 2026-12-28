"""Names and scales of the fitted parameters.

Workflow: the base of the model of the spectrum. relation.py and components.py declare their parameters here. Priors, tables and
starts look up the scales.
"""

import numpy as np


class Coordinates:
    """The fitted parameters as coordinates of order one, each with the step of its parameter per unit.

    A parameter is declared once, with its step, by the class that uses it (Relation, StellarModel). All other modules ask for the
    step here: the priors, the tables with their errors, and starts that move a parameter by a known amount. The unit of a step
    stands beside its declaration. Parameters that are fitted as ln or logit have their step in ln or logit.

    Arrays of coordinates may have leading axes, for derivatives of many positions at once.
    """

    def __init__(self):
        self.names, self.index, self.step = [], {}, {}

    def __contains__(self, name):
        return name in self.index

    def __len__(self):
        return len(self.names)

    def add(self, name, step=1.0):
        """Declare a parameter. Returns its index."""
        if name in self:
            raise ValueError(f"duplicate parameter {name}")
        self.index[name] = len(self.names)
        self.step[name] = step
        self.names.append(name)
        return self.index[name]

    def block(self, name, n):
        """Declare n parameters name_0, name_1, ... Returns their slice."""
        start = len(self)
        for i in range(n):
            self.add(f"{name}_{i}")
        return slice(start, start + n)

    def change(self, name, x, unit=1.0):
        """By how much a parameter differs from its seed at the coordinates x, with an axis for the modes. Zero if the fit does not have it."""
        return self.step[name] * unit * x[..., self.index[name], None] if name in self else 0.0

    def spread(self, name, W, unit=1.0):
        """The row of a parameter in the square root W of the covariance. The norm of a sum of rows is the error of that sum."""
        return self.step[name] * unit * W[self.index[name]]

    def error(self, name, W, unit=1.0):
        """Error of a parameter."""
        return float(np.linalg.norm(self.spread(name, W, unit)))
