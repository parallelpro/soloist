"""Run the stages of an inlist, one after the other, and keep track of what every result was made from.

Workflow: between the command line (soloist.cli) and the stages.
"""
from .driver import run
from .project import plan, resolve

__all__ = ["run", "plan", "resolve"]
