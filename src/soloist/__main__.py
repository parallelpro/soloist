"""Makes `python -m soloist` do the same as the command `soloist`.

Workflow: the entry of a run. It only calls soloist.cli.
"""
from .cli import main

if __name__ == "__main__":
    main()
