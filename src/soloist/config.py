"""All settings of soloist: names, defaults, explanations, and the reader of inlists.

Workflow: the start of a run. `load` turns an inlist into a Config, soloist.pipeline checks it, and every stage reads its
own section of it. There is one dataclass per section of the inlist.

defaults.toml is a printed copy of these settings for people to read (the output of `soloist init --full`). The code
does not read it.
"""
import json
import math
from dataclasses import asdict, dataclass, field, fields, is_dataclass, replace
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib


def option(default, doc, *, choices=(), positive=False, prior=False, example=None):
    """A setting: its default, its explanation in the inlist, and what values are allowed."""
    return field(default=default, metadata=dict(doc=doc, choices=choices, positive=positive, prior=prior, example=example))


@dataclass(frozen=True)
class Project:
    """[project]: the stars, the folders and the number of processes."""
    name: str = option("soloist", "Label recorded with the run.")
    targets: str = option("targets.csv", "CSV with star, optional numax_start and dnu_start in μHz, teff in K.")
    output_dir: str = option("results", "Root for products, logs and checkpoints.")
    spectra_dir: str = option("", "Existing <star>.psd.parquet folder when lightcurves is off. Empty uses output_dir/lightcurves.")
    workers: int = option(1, "Processes per fit or download threads. Spectra are computed one at a time.", positive=True)
    batch_size: int = option(256, "Maximum stars per batch. Checkpoints are per star.", positive=True)


def plots():
    """The setting save_plots, the same in the section of every stage."""
    return option(True, "Save the figures of this stage in <stage>_plot/.")


@dataclass(frozen=True)
class Pipeline:
    """[pipeline]: the stages to run, in this order. Extensions and sampling are switched on in their own sections."""
    lightcurves: bool = option(True, "Prepare power spectra from MAST or local light curves.")
    background: bool = option(True, "Fit the background and envelope.")
    collapse: bool = option(True, "Measure Δν, ε, amplitude and visibilities from the collapsed echelle.")
    evolution: bool = option(True, "Tell red-giant branch from clump by the shape of the collapsed echelle.")
    explore: bool = option(True, "Search the starting patterns of the mode fit.")
    peakbag: bool = option(True, "Fit the modes.")


@dataclass(frozen=True)
class Lightcurves:
    """[lightcurves]: which data to get, and what to do with them before the power spectrum."""
    mission: str = option("auto", "Infer from KIC/TIC or supply a mission for bare IDs.", choices=("auto", "kepler", "tess"))
    cadence: str = option("auto", "Kepler long or short. TESS auto (120 s), fast (20 s), or fast-binned: the 20 s data averaged to 120 s "
                         "in the sectors that have them, the 120 s data in the others.", choices=("auto", "long", "short", "fast", "fast-binned"))
    input_dir: str = option("", "Local <star>.lc.parquet files instead of MAST, time in days and flux in ppm.")
    authors: str = option("SPOC,TESS-SPOC,QLP", "TESS products in descending priority, comma separated.")
    flux: str = option("", "MAST flux column. Empty uses the product default.")
    quality: str = option("default", "MAST quality mask, default, any, none or a quoted integer.")
    offline: bool = option(False, "Only read cached MAST data.")
    allow_partial: bool = option(False, "Accept incomplete light curves and record their coverage.")
    refresh: bool = option(False, "Check MAST for new observations on a fresh run.")
    rebin_seconds: float = option(0., "Common cadence in seconds. Zero keeps the input sampling.")
    highpass_days: float = option(0., "Gaussian high-pass σ in days. Zero disables filtering.")
    sigma_clip: float = option(0., "Outlier threshold in robust standard deviations. Zero disables clipping.")
    window: bool = option(False, "Compute a spectral window for each background fit.")
    save_lightcurves: bool = option(True, "Keep the processed light curves beside the spectra.")
    save_plots: bool = plots()

    @property
    def pipelines(self):
        """The names in `authors` as a tuple."""
        return tuple(name.strip() for name in self.authors.split(","))


@dataclass(frozen=True)
class Background:
    """[background]: the fit of granulation, white noise and oscillation envelope."""
    preset: str = option("giant", "One preset per run. Dwarf frees knees and exponent and sets its own priors.",
                         choices=("giant", "dwarf"))
    numax_start: str = option("targets", "Starting νmax: the column numax_start of the target table, or locate it by the regular spacing of the modes "
                              "(dwarfs and subgiants above 120 μHz). Locating also gives dnu_start. Where the spacing is weak the table is used.",
                              choices=("targets", "locate"))
    fmin: float = option(0.1, "Lower frequency bound in μHz.", positive=True)
    fmin_frac: float = option(0., "Additional lower bound as a fraction of the starting νmax.")
    bin_frac: float = option(0.002, "Maximum fractional bin width. Zero disables binning.")
    numax_prior: float = option(0., "Prior width in ln νmax. Zero disables it.")
    numax_range: float = option(-1., "Fractional hard bound. -1 selects the preset (dwarf 0.1, giant unbounded), 0 disables.")
    sig_prior: float = option(0., "Prior width in ln of envelope σ over νmax. Zero disables it.")
    b_prior: float = option(0.1, "Giant prior width in ln knee frequency for free knees.", positive=True)
    free_knees: bool = option(False, "Fit the giant Harvey knees.")
    knees: tuple = option((0.317, 0.970, 0.948, 0.992), "Fixed knee coefficients k1, e1, k2, e2.")
    free_c: bool = option(False, "Fit a shared giant Harvey exponent.")
    fix_c: float = option(4., "Giant exponent when free_c is false.", positive=True)
    alias: bool = option(False, "Include reflected power above the Nyquist frequency.")
    window_file: str = option("", "External spectral window parquet keyed by star. Empty uses no external file.")
    save_plots: bool = plots()


@dataclass(frozen=True)
class DnuScanRange:
    """Range of Δν that is scanned, as a fraction on both sides of the starting value. It depends on where that value comes from
    (start_from in collapse_fits.csv)."""
    scaling: float = option(0.25, "Around 0.263 νmax^0.772, for a star without another value. Below 0.25 clump stars are cut off.", positive=True)
    targets: float = option(0.05, "Around dnu_start of the target table. A column dnu_scan_range there sets it star by star.", positive=True)
    locate: float = option(0.04, "Around the value found with background.numax_start = \"locate\".", positive=True)


@dataclass(frozen=True)
class Collapse:
    """[collapse]: Δν and the ridges from the folded spectrum."""
    preset: str = option("auto", "Acoustic ridge priors.", choices=("auto", "giant", "dwarf"))
    n_dnu: float = option(4., "Half-window in radial orders.", positive=True)
    eps_sigma: float = option(0.1, "Giant ε prior width.", positive=True)
    use_l1: bool = option(True, "Include dipole power in the acoustic fit.")
    save_plots: bool = plots()
    dnu_scan_range: DnuScanRange = DnuScanRange()


@dataclass(frozen=True)
class Evolution:
    """[evolution]: red-giant branch or clump."""
    model: str = option("auto", "Trained weights. auto: tess for TIC names, else kepler.", choices=("auto", "kepler", "tess"))
    save_plots: bool = plots()


def types(default, doc, *allowed):
    """The setting for the types of a degree.

    Its value is one type, several types, or a tuple (lowest Δν, highest Δν, type, ...) for every range of Δν.
    """
    return field(default=default, metadata=dict(doc=doc, choices=allowed, positive=False, prior=False, example=None, types=True))


SINGLE = "acoustic", "blended"


@dataclass(frozen=True)
class Modes:
    """Types of the modes of every degree. One for all stars, as in l1 = "mixed", several, as in l3 = ["off", "acoustic"], or either by the
    large separation in μHz. Degrees and types combine freely: every combination of the listed types is fitted and the score decides (margin_* in
    [peakbag]). acoustic: one mode per order, split by rotation. mixed: acoustic and gravity modes coupled, several per order.
    blended: one peak per order with a width of its own and no splitting, for mixed modes too close to be told apart.
    off: not in the model."""

    l0: str | tuple = types("acoustic", "Radial modes.", "acoustic", "off")
    l1: str | tuple = types(((90.0, 300.0, "acoustic"), (25.0, 90.0, "acoustic", "mixed"), (3.0, 25.0, "blended", "mixed"),
                             (0.0, 3.0, "blended")), "Dipoles.", *SINGLE, "mixed", "off")
    l2: str | tuple = types(((40.0, 300.0, "acoustic"), (20.0, 40.0, "acoustic", "mixed"), (0.0, 20.0, "blended")),
                            "Quadrupoles. Mixed ones need mixed dipoles: beside others they take the other types listed, or single peaks.", *SINGLE, "mixed", "off")
    l3: str | tuple = types("off", "Octupoles.", *SINGLE, "off")


@dataclass(frozen=True)
class Explore:
    """[explore]: Level 0 of the mode fit, the search for starting patterns."""
    mask_lines: bool = option(False, "Fill the lines at the 7th and higher harmonics of the long-cadence sampling rate in Kepler "
                              "short-cadence spectra (3965, 4531, 5098 μHz ...).")
    retain: int = option(3, "Starts per kind (regular or displaced gravity modes) for stars with few gravity modes.", positive=True)
    max_split_branch: float = option(1.0, "Largest rotational splitting of the core (split_g) searched on the red-giant branch, in μHz.", positive=True)
    max_split_clump: float = option(0.1, "The same in the clump. Raise it for fast rotators, at the price of more false combs.", positive=True)
    save_plots: bool = plots()


@dataclass(frozen=True)
class Peakbag:
    """[peakbag]: Level 1 of the mode fit. The lnk_* say when a mode counts as detected, the margin_* when a model wins."""
    lnk_threshold: float = option(3.0, "Evidence (ln K) from which a mode can count as detected. The next three say when it does.")
    lnk_ridge: float = option(3.0, "Evidence of a detected mode next to another candidate of its ridge.")
    lnk_isolated: float = option(5.0, "Evidence of a detected mode without such a neighbour.")
    lnk_off_ridge: float = option(12.0, "Evidence of a detected mode that lies off its ridge.")
    margin_subgiant: float = option(15.0, "Score by which mixed dipoles must beat acoustic ones in subgiants (Δν > 25 μHz).")
    margin_giant: float = option(0.0, "The same in giants.")
    margin_low_giant: float = option(20.0, "The same in giants with 20 < νmax <= 35 μHz.")
    margin_quadrupoles: float = option(15.0, "Score by which mixed quadrupoles must beat single ones, on top of mixed dipoles.")
    margin_presence: float = option(5.0, "Score that a degree must add to be in the model, where off is one of its types.")
    numax_min: float = option(0., "Minimum νmax in μHz. Zero disables.")
    numax_max: float = option(0., "Maximum νmax in μHz. Zero disables.")
    save_plots: bool = plots()


def switch():
    """The setting enabled of an extension."""
    return option(False, "Test for this effect.")


def gain():
    """The setting detection_gain of an extension."""
    return option(5.0, "Gain in score from which the effect counts as detected and enters the final fit.")


@dataclass(frozen=True)
class MagneticSplitting:
    """Shifts of dense mixed dipoles by a magnetic field in the core."""

    enabled: bool = switch()
    detection_gain: float = gain()


@dataclass(frozen=True)
class AcousticGlitch:
    """Oscillation of the acoustic modes by a sharp structure in the outer layers."""

    enabled: bool = switch()
    zones: str = option("helium", "The helium ionization zone, the base of the convection zone (tested beside the helium glitch), or each of them.",
                        choices=("helium", "convection", "both"))
    helium_depths: tuple = option((0.10, 0.45), "Range of acoustic depths searched for the helium zone, as fractions of the acoustic radius.")
    convection_depths: tuple = option((0.45, 0.90), "The same for the base of the convection zone.")
    detection_gain: float = gain()


@dataclass(frozen=True)
class BuoyancyGlitch:
    """Oscillation of the gravity-mode periods of dense mixed dipoles by a sharp structure in the core."""

    enabled: bool = switch()
    locations: tuple = option((0.01, 0.50), "Range of positions searched, as fractions of the buoyancy radius.")
    detection_gain: float = gain()


@dataclass(frozen=True)
class CoreEnvMisalignment:
    """Outer layers that rotate about another axis than the core, in dense mixed dipoles."""

    enabled: bool = switch()
    rotation_csv: str = option("", "Optional table with the surface rotation of some stars: star, and prot and e_prot in days or "
                               "split_p and e_split_p in μHz.")
    detection_gain: float = gain()


@dataclass(frozen=True)
class Extensions:
    """[extensions]: Level 2 of the mode fit. The stage runs as soon as one effect is switched on."""

    save_plots: bool = plots()
    magnetic_splitting: MagneticSplitting = MagneticSplitting()
    acoustic_glitch: AcousticGlitch = AcousticGlitch()
    buoyancy_glitch: BuoyancyGlitch = BuoyancyGlitch()
    core_env_misalignment: CoreEnvMisalignment = CoreEnvMisalignment()


SAMPLED = (  # parameters of a star that the samples hold, where its model has them
    "dnu", "eps", "curvature", "d01", "d01_slope", "d01_curv", "d02", "d03", "dpi", "eps_g", "q", "q_slope", "q2",
    "split_g", "split_p", "incl", "incl_p", "obliquity",
    "power", "envelope_center", "envelope_width", "width", "width_slope", "broadening1", "broadening2",
    "visibility1", "visibility2", "visibility3",
    "acoustic_frequency_scatter", "mixed_frequency_scatter", "acoustic_amplitude_scatter", "mixed_amplitude_scatter",
    "acoustic_linewidth_scatter", "mixed_linewidth_scatter", "quadrupole_frequency_scatter", "eps_g21",
    "mag", "field_geometry", "helium_amplitude", "helium_phase", "convection_amplitude", "convection_phase",
    "buoyancy_amplitude", "buoyancy_phase")


def prior(doc, example, default="fit"):
    """A prior of the sampling, with an example for the inlist."""
    return option(default, doc, prior=True, example=example)


@dataclass(frozen=True)
class Priors:
    """Priors of the sampling, which do not change the fits before it. Each is "fit", the prior of the mode fit, or a distribution of the
    parameter itself: ["normal", mean, sd], ["lognormal", median, sd of ln] or ["uniform", low, high]."""

    incl: str | tuple = prior('Inclination in degrees. "isotropic" for an axis of any direction, uniform in cos i.', ("normal", 60.0, 5.0), "isotropic")
    split_p: str | tuple = prior("Rotational splitting of acoustic modes in μHz.", ("normal", 0.7, 0.1))
    split_g: str | tuple = prior("Rotational splitting of dipole gravity modes in μHz.", ("lognormal", 0.2, 0.5))
    dnu: str | tuple = prior("Large separation in μHz.", ("normal", 103.3, 0.2))
    dpi: str | tuple = prior("Period spacing ΔΠ1 in seconds.", ("uniform", 70.0, 90.0))
    q: str | tuple = prior("Coupling of the mixed dipoles.", ("lognormal", 0.15, 0.3))
    d01: str | tuple = prior("Small separation δν01 as a fraction of Δν.", ("normal", 0.03, 0.01))
    d02: str | tuple = prior("Small separation δν02 in μHz.", ("normal", 5.0, 0.5))


@dataclass(frozen=True)
class Sampling:
    """[sampling]: Level 3 of the mode fit, posterior distributions for chosen stars."""
    enabled: bool = option(False, "Sample the full posterior of the final fit with Hamiltonian Monte Carlo (Level 3). Minutes per star.")
    stars: tuple = option((), "Only these stars, whatever the quality of their fits. Empty takes all of min_quality.",
                          example=("KIC10963065", "KIC6448890"))
    min_quality: str = option("good", "Lowest quality of the mode fit (see summary.csv) of a star to sample.", choices=("good", "doubtful", "any"))
    chains: int = option(4, "Independent chains, which take turns in one process.", positive=True)
    min_ess: float = option(400., "Effective number of independent draws that every parameter of the star must reach.", positive=True)
    max_minutes: float = option(30., "Time per star, after which it is flagged not_converged.", positive=True)
    save_samples: bool = option(True, "Keep the draws of the parameters of the star.")
    save_mode_samples: bool = option(False, "Also keep the draws of the frequency, amplitude, linewidth and splitting of every detected mode, a few MB per star.")
    corner: tuple = option(("dnu", "eps", "dpi", "q", "split_g", "split_p", "incl"), "Parameters of the corner plot. Those that the model of a star "
                           "does not have are left out. A new list only draws the figure again, if the samples were kept.", choices=SAMPLED,
                           example=("dnu", "split_p", "incl"))
    save_plots: bool = plots()
    priors: Priors = Priors()


@dataclass(frozen=True)
class Config:
    """All settings of a run, one field per section of the inlist."""
    project: Project = Project()
    pipeline: Pipeline = Pipeline()
    lightcurves: Lightcurves = Lightcurves()
    background: Background = Background()
    collapse: Collapse = Collapse()
    evolution: Evolution = Evolution()
    modes: Modes = Modes()
    explore: Explore = Explore()
    peakbag: Peakbag = Peakbag()
    extensions: Extensions = Extensions()
    sampling: Sampling = Sampling()


PRESETS = ("kepler-rg", "kepler-sc", "tess-rg")


def template(name=None):
    """Settings for a new inlist: the defaults, or a preset for one kind of data."""
    if name not in (None, *PRESETS):
        raise ValueError(f"unknown preset {name}")
    if name is None:
        return Config()
    sc, tess = name == "kepler-sc", name == "tess-rg"
    return Config(background=Background(preset="dwarf" if sc else "giant", numax_start="locate" if sc else "targets"),
                  explore=Explore(mask_lines=sc),
                  lightcurves=Lightcurves(mission="tess" if tess else "kepler",
                                          cadence="auto" if tess else "short" if sc else "long",
                                          authors="QLP" if tess else Lightcurves.authors,
                                          flux="SAP_FLUX" if tess else "", rebin_seconds=1800. if tess else 0.,
                                          highpass_days=2. if tess else 0., sigma_clip=5., window=tess))


def after_fit(cfg):
    """The effects of Level 2 that are switched on: {name: its section}."""
    sections = {f.name: getattr(cfg.extensions, f.name) for f in fields(cfg.extensions)}
    return {name: section for name, section in sections.items() if is_dataclass(section) and section.enabled}


def surface_rotation(cfg):
    """Path of the table of surface rotation, or "" if the effect that reads it is off."""
    tilt = cfg.extensions.core_env_misalignment
    return tilt.rotation_csv if tilt.enabled else ""


def render(config, full=True):
    """Write settings as an inlist with comments: all of them, or only the basic ones and those that differ from the default."""
    title = ("All settings of soloist. An inlist needs only the values that differ from soloist/defaults.toml." if full
             else "Settings of a run. Those that are not here have the default of soloist/defaults.toml.")
    lines = ["# " + title, '# include = ["common.toml"]  # optional, before the first section']
    for section in fields(config):
        lines.extend(_section(section.name, getattr(config, section.name), full))
    return "\n".join(lines) + "\n"


def _section(name, options, full):
    """The lines of a section, followed by those of the sections inside it."""
    block, inside = [], []
    for f in fields(options):
        value = getattr(options, f.name)
        if is_dataclass(value):
            inside += _section(f"{name}.{f.name}", value, full)
            continue
        if not full and value == f.default and name not in ("pipeline", "project") and f.name != "preset":
            continue
        block.append("# " + f.metadata["doc"])
        if choices := f.metadata["choices"]:
            block.append("# Choices: " + ", ".join(choices))
        if example := f.metadata["example"]:
            block.append(f"# Example: {f.name} = {json.dumps(example, ensure_ascii=False)}")
        block.append(f"{f.name} = {_ranges(value) if 'types' in f.metadata else json.dumps(value, ensure_ascii=False)}")
    if not block:
        return inside
    about = ["# " + " ".join(type(options).__doc__.split())] if "." in name or name == "modes" else []
    return ["", *about, f"[{name}]", *block, *inside]


def _ranges(value):
    """The types of a degree as TOML. The opposite of _types."""
    if isinstance(value[0], str):  # one type, or a list of them
        return json.dumps(value)
    lines = [f'  {{ dnu = [{low:g}, {high:g}], type = {json.dumps(kinds if len(kinds) > 1 else kinds[0])} }},' for low, high, *kinds in value]
    return "\n".join(["[", *lines, "]"])


def _types(name, allowed, value):
    """Read the types of a degree from TOML: one, several, or a list of ranges of Δν that must join without gaps from 0 up."""
    def distinct(kinds):
        return bool(kinds) and all(isinstance(k, str) and k in allowed for k in kinds) and len(set(kinds)) == len(kinds)

    if old := next((old for old in RENAMED if f"'{old}'" in repr(value)), None):
        raise ValueError(f"{name}: the type {old} is now called {RENAMED[old]}")
    if isinstance(value, str) and value in allowed:
        return value
    if isinstance(value, list) and distinct(value):
        return tuple(value)
    try:
        ranges = [(*map(float, r.pop("dnu")), *([kinds] if isinstance(kinds := r.pop("type"), str) else kinds), *r) for r in map(dict, value)]
        good = all(low < high < math.inf and distinct(kinds) for low, high, *kinds in ranges)
    except (TypeError, ValueError, KeyError, AttributeError):
        good = False
    if not good:
        raise ValueError(f'{name} expects one of {", ".join(allowed)}, a list of several for a choice by the fits, '
                         f'or a list of ranges like {{ dnu = [25, 90], type = {json.dumps([allowed[0], allowed[-1]])} }}')
    ends = sorted(ranges)
    if not ends or ends[0][0] != 0 or any(a[1] != b[0] for a, b in zip(ends, ends[1:])):
        raise ValueError(f"the ranges of {name} must follow on each other from 0 up, without gaps")
    return tuple(ranges)


def _prior(name, value):
    """Read a prior of [sampling.priors]: a word, or a distribution with its two numbers."""
    if value == "fit" or value == "isotropic" and name.endswith(".incl"):
        return value
    try:
        kind, a, b = value
        good = {"normal": b > 0, "lognormal": a > 0 and b > 0, "uniform": a < b}[kind] and math.isfinite(a + b)
    except (TypeError, ValueError, KeyError):
        good = False
    if not good:
        raise ValueError(f'{name} expects "fit", ["normal", mean, sd], ["lognormal", median, sd of ln] or ["uniform", low, high]')
    return kind, float(a), float(b)


def _names(name, f, value):
    """Read a list of names. Each must be one of the choices, if the setting has any."""
    if not isinstance(value, list) or not all(isinstance(x, str) for x in value):
        raise ValueError(f"{name} expects a list of names")
    if unknown := [x for x in value if f.metadata["choices"] and x not in f.metadata["choices"]]:
        raise ValueError(f"{name} does not know {', '.join(unknown)}. Choices: {', '.join(f.metadata['choices'])}")
    return tuple(value)


def _value(name, f, value):
    """Check a value from an inlist and convert it to the type of its setting."""
    if "types" in f.metadata:
        return _types(name, f.metadata["choices"], value)
    if f.metadata["prior"]:
        return _prior(name, value)
    kind = type(f.default)
    if kind is tuple and all(isinstance(x, str) for x in f.default):
        return _names(name, f, value)
    if kind is float and type(value) is int:
        value = float(value)
    if kind is tuple and isinstance(value, list) and len(value) == len(f.default) and all(
            type(x) in (int, float) and math.isfinite(x) and x > 0 for x in value):
        value = tuple(map(float, value))
    if type(value) is not kind:
        raise ValueError(f"{name} expects {f'{len(f.default)} positive numbers' if kind is tuple else kind.__name__}")
    if kind in (int, float) and (not math.isfinite(value) or value < 0 or (f.metadata["positive"] and not value)):
        if not (name == "background.numax_range" and value == -1):
            raise ValueError(f"invalid {name} = {value}")
    if (choices := f.metadata["choices"]) and value not in choices:
        raise ValueError(f"{name} must be one of {choices}")
    return value


RETIRED = {  # settings of earlier versions, all of a section without a list
    "pipeline": "route modeid locate",
    "locate": "",
    "background": "steps newton",
    "modeid": "",
    "explore": "level0 level0_method handoff six_models crossing_search spacings",
    "peakbag": "frequency_prior refine_asymptotic period_scatter infer_frequency_scatter profile_bounds retry_orders smooth "
               "dipole_check selection candidates modes acoustic gravity rotation magnetism amplitude linewidth profile "
               "background scatter inference detection selection_options degrees seed_gain free_splittings skip_flags",
    "extensions": "phase seed n_sim",
}

RENAMED = {"pmodes": "collapse", "acoustic_resonance": "blended", "dnu_range": "dnu_scan_range"}

MOVED = {  # settings of [extensions] that are now in the section of an effect
    "magnetic": "[extensions.magnetic_splitting] with enabled = true",
    "helium_glitch": '[extensions.acoustic_glitch] with enabled = true and zones = "helium"',
    "convection_glitch": '[extensions.acoustic_glitch] with enabled = true and zones = "convection" or "both"',
    "misalignment": "[extensions.core_env_misalignment] with enabled = true",
    "rotation_csv": "[extensions.core_env_misalignment]",
    "detection_gain": "the section of every effect, as in [extensions.acoustic_glitch]",
    "octupoles": '[modes]: l3 = ["off", "acoustic"] tests for them',
}


def _apply(cfg, doc):
    """Settings changed by the sections of an inlist."""
    sections = [s.name for s in fields(cfg)]
    for name, values in doc.items():
        if name == "output":
            raise ValueError("[output] no longer exists: every stage has its own save_plots, and save_lightcurves is in [lightcurves]")
        if name in RENAMED:
            raise ValueError(f"[{name}] is now called [{RENAMED[name]}]")
        if name in RETIRED and name not in sections:
            raise ValueError(f"[{name}] is a section of an earlier version that no longer exists, remove it")
        if name not in sections:
            raise ValueError(f"unknown section [{name}]. There are {', '.join(sections)}")
        if not isinstance(values, dict):
            raise ValueError(f"[{name}] is a section, it has no value of its own")
        cfg = replace(cfg, **{name: _fill(name, getattr(cfg, name), values)})
    return cfg


def _fill(name, obj, values):
    """One section changed by the values of an inlist. An old or unknown name raises an error that says what to do."""
    schema = {f.name: f for f in fields(obj)}
    for key, value in values.items():
        if key not in schema:
            if name == "extensions" and key in MOVED:
                raise ValueError(f"{name}.{key} is now in {MOVED[key]}")
            if name == "explore" and key in ("quadrupoles", "resonances"):
                raise ValueError(f"{name}.{key} is gone: the section [modes] has the types of the modes")
            if RENAMED.get(key) in schema:
                raise ValueError(f"{name}.{key} is now called {name}.{RENAMED[key]}")
            if key in RETIRED.get(name, "").split():
                raise ValueError(f"{name}.{key} is an option of an earlier version that no longer exists, remove it")
            raise ValueError(f"unknown option {name}.{key}. [{name}] has {', '.join(schema)}")
        if is_dataclass(old := getattr(obj, key)):
            if not isinstance(value, dict):
                raise ValueError(f"{name}.{key} is a section of its own, [{name}.{key}] with {', '.join(f.name for f in fields(old))}")
            new = _fill(f"{name}.{key}", old, value)
        else:
            new = _value(f"{name}.{key}", schema[key], value)
        obj = replace(obj, **{key: new})
    return obj


def _parse(text, source):
    """Read TOML text. `source` is named in the error message."""
    try:
        return tomllib.loads(text)
    except ValueError as e:
        raise ValueError(f"{source}: {e}. Text needs quotes, true and false are in lower case") from e


def load(path="inlist.toml", overrides=()):
    """Read an inlist into a Config and check it.

    Values are applied in this order, a later one wins: defaults, included files, the inlist, `overrides` (the --set of the
    command line).
    """
    def read(file, cfg, chain):
        """Apply a file on top of cfg, after the files that it includes."""
        file = file.resolve()
        if file in chain:
            raise ValueError(f"circular include at {file}")
        if not file.is_file():
            raise ValueError(f"there is no inlist {file}")
        doc = _parse(file.read_text(encoding="utf-8"), file)
        includes = doc.pop("include", [])
        if not isinstance(includes, list) or not all(isinstance(s, str) and s for s in includes):
            raise ValueError(f"{file}: include expects an array of filenames")
        for item in includes:
            cfg = read(file.parent / item, cfg, chain + [file])
        return _apply(cfg, doc)

    cfg = read(Path(path), Config(), [])
    for item in overrides:
        if "\n" in item or "=" not in item or "." not in item.split("=")[0]:
            raise ValueError("use --set section.key=value")
        cfg = _apply(cfg, _parse(item, f"--set {item}"))
    lc, pb = cfg.lightcurves, cfg.peakbag
    if not cfg.project.targets.strip() or not cfg.project.output_dir.strip():
        raise ValueError("project.targets and output_dir must be nonempty")
    for name, width in (("background.numax_range", cfg.background.numax_range),
                        *((f"collapse.dnu_scan_range.{source}", width) for source, width in asdict(cfg.collapse.dnu_scan_range).items())):
        if width >= 1:
            raise ValueError(f"{name} must be less than one")
    glitch, core = cfg.extensions.acoustic_glitch, cfg.extensions.buoyancy_glitch
    for name, (low, high) in (("acoustic_glitch.helium_depths", glitch.helium_depths), ("acoustic_glitch.convection_depths", glitch.convection_depths),
                              ("buoyancy_glitch.locations", core.locations)):
        if not low < high <= 1:
            raise ValueError(f"extensions.{name} must be a rising range of fractions")
    if not all(lc.pipelines):
        raise ValueError("lightcurves.authors needs nonempty product names")
    if lc.offline and lc.refresh:
        raise ValueError("offline and refresh conflict")
    if lc.quality not in ("default", "none", "any") and not lc.quality.isdecimal():
        raise ValueError("invalid lightcurves.quality")
    if lc.window and (cfg.background.window_file or lc.cadence in ("short", "fast")):
        raise ValueError("use one window source and long cadence for window computation")
    if set(asdict(cfg.modes).values()) == {"off"}:
        raise ValueError("every degree of [modes] is off")
    if cfg.modes.l2 == "mixed" and isinstance(cfg.modes.l1[0], str) and "mixed" not in cfg.modes.l1:
        raise ValueError("modes.l2: mixed quadrupoles need mixed dipoles, which give their period spacing")
    if pb.numax_max and pb.numax_max < pb.numax_min:
        raise ValueError("peakbag.numax_max is below numax_min")
    if lc.input_dir and cfg.project.spectra_dir:
        raise ValueError("choose either lightcurves.input_dir or project.spectra_dir")
    if cfg.project.spectra_dir and cfg.pipeline.lightcurves:
        raise ValueError("set pipeline.lightcurves = false to use project.spectra_dir")
    return cfg
