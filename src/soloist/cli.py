"""Run soloist from an inlist.

Workflow: the command line. It reads the arguments and calls soloist.pipeline, which does the work.
"""
import argparse
import json
from pathlib import Path
import sys

from . import __version__, config
from .folder import STAGES
from .pipeline import plan, resolve, run

ACTIONS = {
    "init": "write a new inlist",
    "check": "validate settings and inputs, run nothing",
    "run": "run the stages",
    "resume": "run only what is missing or out of date",
    "status": "show the last run",
}
EXAMPLES = {  # target tables for the presets
    "kepler-rg": "star,numax_start\nKIC8142438,97\n",
    "kepler-sc": "star,teff\nKIC11026764,5636\n",
    "tess-rg": "star,numax_start\nTIC377306672,97\n",
}


def main(argv=None):
    """Read the command line and carry out one of ACTIONS. Without an action the inlist is run."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0].endswith(".toml") or Path(argv[0]).is_file():
        argv.insert(0, "run")
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        if args.action == "init":
            _init(args.inlist, args.preset, args.full)
        elif args.action == "status":
            _status(resolve(args.inlist, args.overrides))
        elif args.action == "check":
            cfg = resolve(args.inlist, args.overrides)
            stages, rows = plan(cfg, args.star, args.only)
            print(f"{len(rows)} targets -> {cfg.project.output_dir}")
            print(" -> ".join(stages))
        else:
            run(args.inlist, overrides=args.overrides, selected=args.star, only=args.only, resume=args.action == "resume")
    except (ValueError, OSError, RuntimeError, ImportError) as e:
        parser.exit(2, f"soloist: {e}\n")


def _parser():
    """The arguments of every action."""
    parser = argparse.ArgumentParser(prog="soloist", description=__doc__.partition("\n")[0],
                                     epilog="Without a command, run the given TOML file or ./inlist.toml.")
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="action", required=True)
    for action, help_text in ACTIONS.items():
        cmd = commands.add_parser(action, help=help_text)
        cmd.add_argument("inlist", type=Path, nargs="?", default=Path("inlist.toml"))
        if action == "init":
            cmd.add_argument("--preset", choices=config.PRESETS, help="settings for a kind of data")
            cmd.add_argument("--full", action="store_true", help="write out all settings, also those at their default")
            continue
        cmd.add_argument("--set", dest="overrides", action="append", default=[], metavar="SECTION.KEY=VALUE",
                         help="TOML assignment, repeatable")
        if action != "status":
            cmd.add_argument("--star", action="append", default=[], help="restrict to target, repeatable")
            cmd.add_argument("--only", choices=STAGES, help="use existing prerequisites and run one stage")
    return parser


def _init(path, preset, full):
    """Write a new inlist and say what to do next. An existing file is never overwritten."""
    settings = config.template(preset)
    try:
        with path.open("x", encoding="utf-8") as f:
            f.write(config.render(settings, full))
    except FileExistsError:
        raise ValueError(f"{path} exists already, give another name or remove it") from None
    print(f"Wrote {path}. All other settings: {Path(config.__file__).with_name('defaults.toml')}\n"
          f"Next, make {settings.project.targets} with one row per star, for example\n\n"
          f"{EXAMPLES[preset or 'kepler-rg']}\n"
          "and then: soloist check, soloist run")


def _status(cfg):
    """Print how far the last run of an inlist came."""
    root = Path(cfg.project.output_dir)
    if not (root / "run_info.json").is_file():
        raise ValueError(f"there is no run in {root}")
    info = json.loads((root / "run_info.json").read_text())
    print(f"{info['name']}  {info['status']}  {info['start']}  {len(info['targets'])} targets")
    for stage, e in info["stages"].items():
        print(f"{stage:20} {e['status']:10} {e.get('processed', 0)} processed, "
              f"{e.get('reused', 0)} reused, {len(e.get('skipped', []))} skipped")
    if last := info.get("error") or info.get("summary"):
        print(last)
