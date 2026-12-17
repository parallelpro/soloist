"""Constants of soloist.peakbag (one place for all of them)."""
import numpy as np

DWARF_DNU = 25.0
L02_WIN = 0.10                             # the first pass of l=0 and l=2 sees this far (Δν) around the pair
BOX_L3 = 0.02                              # l=3 modes (Δν); the boxes of the list are set by soloist.modeid
P1_GMAX = 0.12                             # ... and its largest linewidth (Δν): wider, it trades off with the baseline
N_SEED_ALL, SEED_GAIN = 60, 1.0            # more listed l=1 modes than this: only those with this expected gain in ln L
V1_TYPICAL = 1.4                           # dipole visibility (power, relative to l=0) expected for the seeding level
L3_RANGE, L3_GAIN = (1.5, 2.7), 15.0       # δν03 / δν02 scanned; gain in ln L the ridge needs (Δν > 25 μHz)
L3_RANGE_RG, L3_VIS_START = (1.8, 2.7), 0.07     # giants: offsets tried; largest visibility the modes start with
L3_ZETA, L3_GAIN_RG = 0.8, 15.0            # giants: l=1 seeds above this ζ are out of the model for the offset;
                                           # what the fit must lose without the ridge for it to stay
L3_VIS, L3_PMAX = (0.02, 0.04, 0.07, 0.12, 0.2), 3.0   # power of an l=3 mode relative to the radial modes: the values
                                           # tried for the ridge; a single l=3 mode may reach L3_PMAX times the ridge's
G_MIN_BINS = 0.25                          # smallest intrinsic linewidth, in bins
BASE = {True: (0.9, 1.4), False: (0.5, 2.0)}        # baseline bounds, dwarf / giant
H_MIN, H_MAX, H_FLOOR = 0.05, 3.0, 3.0     # height prior: from H_MIN (S/B) to H_MAX x max(median radial height, H_FLOOR)
LNK_DETECT = 1.5                           # detection level: 1% false alarms on noise
N_RESID_FLAG = 5
ROT_MAX = 3.0                              # largest splitting [μHz]
N_RK = 8                                   # steps of the splitting integral (components beyond first order)
H_SCAN = np.geomspace(0.5, 200.0, 10)      # heights tried when a multiplet is placed in its box
RESCAN_GAIN = 3.0                          # a multiplet moves to another place of its box for this gain in ln L
CORE_SPAN, CORE_N = 0.06, 25               # δν_core scanned this far (fraction) around the identification's value (wider: aliases)
CORE_GAIN = 10.0                           # ... and taken only when the whole fit gains this in ln L
MODE_COLS = ["star", "l", "n_p", "n_g", "id", "fc", "e_fc", "split", "e_split", "asym", "split_free", "e_split_free", "gamma", "e_gamma", "height", "power",
             "e_power", "amp", "zeta", "nu_list", "box", "dlnL", "lnK", "detected", "h_up", "order", "flag"]
STAR_COLS = ["star", "numax", "dnu", "route", "n_modes", "n_detected", "n_l0", "n_l0_det", "n_l1", "n_l1_det", "n_l2",
             "n_l2_det", "n_l3", "n_l3_det", "n_listed_l1", "gamma0", "rot", "incl", "incl_lo", "incl_hi", "split_core",
             "split_core_lo", "split_core_hi", "split_env", "split_env_lo", "split_env_hi", "split_sini", "split_sini_lo",
             "split_sini_hi", "incl_best", "split_best", "dlnL_rot", "rot_flag", "d03", "dlnL_l3", "n_resid", "z_resid", "time", "flag"]
ROT_COLS = ["incl", "incl_lo", "incl_hi", "split_core", "split_core_lo", "split_core_hi", "split_env", "split_env_lo",
            "split_env_hi", "split_sini", "split_sini_lo", "split_sini_hi", "incl_best", "split_best", "dlnL_rot", "rot_flag"]
GRID_COLS = ["incl_p", "incl_p_lo", "incl_p_hi", "split_p", "split_p_lo", "split_p_hi", "split_sini", "split_sini_lo",
             "split_sini_hi", "dlnL_rot", "rot_flag"]         # what the grid of rotgrid returns
# --smooth (off by default): the power and the linewidth of the modes follow functions of frequency,
# each mode Gaussian around them in ln; mixed modes scale with 1 - ζ, every component of a multiplet with its own ζ
S_LN = {0: 0.3, 1: 0.3, 2: 0.4}            # scatter of ln P and of ln Γ about the functions, by degree (l=1: p modes)
S_LN_MIXED = 0.5                           # ... of the l=1 modes of a star with mixed modes
ENV_NU, ENV_SIG = 0.2, (0.05, 0.5)         # power envelope (Gaussian): centre within this fraction of νmax; σ / νmax
LNV1, LNV2 = (np.log(0.05), np.log(5.0)), (np.log(0.1), np.log(3.0))   # power of l=1, 2 relative to l=0: hard limits
LNV_PRIOR = {1: (np.log(1.5), 0.3), 2: (np.log(0.7), 0.3)}   # ... and the Gaussian prior of ln V1, ln V2:
                                           # centre (the test samples give 1.6, 0.7), width; in amplitude 1.22, 0.84, width 0.15
G_SLOPE = (-4.0, 12.0)                     # linewidth: exponent of its power law in ν
LNW = (np.log(0.3), np.log(20.0))          # linewidth of l=2 and of p-like l=1 modes of a giant relative to the radial
                                           # modes (both stand for unresolved mixed modes)
DIP = ((0.0, 2.5), (0.7, 1.3), (0.05, 1.0))    # dip of the linewidth (part `dip`, Δν > 25 μHz): depth in ln Γ, centre / νmax, width in ln ν
R_ZETA = (0.1, 10.0)                       # (1 - ζ) of a component relative to that of its m = 0 mode
LAW_COLS = ["env_P0", "env_amp", "env_nu", "env_sig", "V1_fit", "V2_fit", "gam_numax", "gam_slope", "gam_W1", "gam_W2", "dip_depth",
            "dip_nu", "dip_width", "sd_P0", "sd_P1", "sd_P2", "sd_G0", "sd_G1", "sd_G2", "law_flag"]
N_DNU = 4.5                                # half-window of a giant's list in units of Δν (the gmodes lists reach this far)
