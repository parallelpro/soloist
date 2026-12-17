"""Fast Kepler and TESS light curves straight from MAST (no lightkurve, no astroquery).

    python -m soloist.lightcurves KIC10289378 TIC261136679        # download + summary
    python -m soloist.lightcurves -f stars.txt -j 16 -o lc/        # batch, write <star>.lc.parquet
    python -m soloist.lightcurves TIC232634864 --authors QLP --flux SAP_FLUX
    python -m soloist.lightcurves KIC757137 -o lc/ --psd          # + <star>.psd.parquet
    python -m soloist.lightcurves KIC757137 -o PDS/ --psd --txt    # plain text, as PDS/ expects
    python -m soloist.lightcurves KIC757137 TIC261136679 -o lc/ --plot   # + <star>.png (light curve, log-log PSD)

    pd.read_parquet("lc/KIC757137.lc.parquet")   # time, flux, flux_err, segment; .attrs kept

    from soloist.lightcurves import lightcurve, lightcurves
    lc = lightcurve("KIC 10289378")           # DataFrame: time, flux, flux_err, segment
    lcs = lightcurves(["KIC10289378", "TIC261136679"])   # {name: DataFrame}
    plot(lc, numax=30, path="KIC757137.png")  # light curve + log-log power spectrum
    nu, psd = power_spectrum(lc)              # μHz, ppm^2/μHz (soloist.spectrum.fourier, KB95: sine of amplitude A -> integrated power A^2)

How it stays fast
-----------------
* Kepler: one listing of the MAST archive directory per star
  (archive.stsci.edu/missions/kepler/lightcurves/<kic[:4]>/<kic>/), ~1 s.
* TESS: one MAST CAOM query (`Mast.Caom.Filtered`, target_name = TIC) for a whole batch
  of stars, chunked by 100 TICs and run in parallel. Each CAOM row's `dataURL` is the
  light-curve file itself, so no product lookup is needed.
  It takes about 15 s for 300 stars (~0.05 s per star).
* All files of all stars go into one thread pool. requests sessions are per thread and
  retry automatically, because MAST drops idle keep-alive connections.
  MAST was ~4x faster than the AWS S3 mirror when tested, so downloads go through MAST.
* No FITS file touches the disk: each is downloaded into memory, its useful columns kept
  and the FITS dropped. The cache is one parquet file per star and selection,
  $SOLOIST_LC_CACHE/<mission>/<id>_<selection>.parquet (default ~/.cache/soloist/lightcurves),
  holding the pipeline's raw columns (TIME, QUALITY, PDCSAP/SAP/KSPSAP/... flux and errors,
  float32 as in the FITS; segment; file) plus, in its metadata, the file list and per-file
  pipeline, segment and cadence. A rerun with the same options touches no network at all, and
  any flux column / quality mask can be applied to it. refresh=True / --refresh asks MAST again
  and downloads only the files not yet in the store (new TESS sectors).

What you get
------------
One DataFrame per star, sorted in time, with columns
    time      days: BKJD = BJD - 2454833 (Kepler), BTJD = BJD - 2457000 (TESS)
    flux      ppm, relative to the median of its own file (flux / median - 1)
    flux_err  ppm
    segment   Kepler quarter or TESS sector
and `df.attrs` = mission, id, cadence_s (per segment), authors (per segment), files.

Kepler: long cadence (`cadence="long"`, 29.4 min) or short cadence ("short", 58.8 s;
several files per quarter). Flux: PDCSAP_FLUX.

TESS: one light curve per sector, taken from the first pipeline of `authors` that has it
(default SPOC > TESS-SPOC > QLP). SPOC is 120 s; use `cadence="fast"` for the 20 s
SPOC light curves (SPOC only). TESS-SPOC and QLP come from the full-frame images
(1800 / 600 / 200 s depending on the sector); TASOC and TARS can also be named.
Flux: PDCSAP_FLUX (SPOC, TESS-SPOC), KSPSAP_FLUX (QLP), FLUX_CORR (TASOC), or the first
of these that exists; `flux_column` overrides it (e.g. "SAP_FLUX").
QLP's KSPSAP flux is spline-detrended, which can suppress the low-νmax (< ~10 μHz) red
giants; use flux_column="SAP_FLUX" for those.

Quality masks (`quality="default"`) follow lightkurve's default bitmasks:
    Kepler (SAP_QUALITY)     1|2|4|8|32|256|16384|65536|1048576 = 1130799
                             (attitude tweak, safe mode, coarse/earth point, desat,
                             manual exclude, detector anomaly, no data, thruster firing)
    TESS SPOC / TESS-SPOC    1|2|4|8|16|32|128|512|16384 = 17087
                             (as above + argabrightening, impulsive outlier, bad calibration;
                             the TESS bit meanings differ from Kepler's)
    QLP and other HLSPs      any non-zero flag
`quality="none"` keeps every finite point, `quality="any"` drops every flagged point,
an int is used as the bitmask. Non-finite time or flux is always dropped.

lightcurves() detrends and sigma-clips nothing beyond the pipeline's own correction. Optional steps on its output:
    rebin(lc, 1800)           bin every segment to a common cadence (TESS FFI light curves: 1800 / 600 / 200 s)
    highpass(lc, sigma_d)     subtract a Gaussian-smoothed copy per continuous stretch, with an outlier cut
                              (for SAP flux; power transfer function highpass_transfer)
    sigma_clip(lc, nsig)      robust outlier cut per segment
    flux_versions(targets, (None, "SAP_FLUX"))   several flux columns of the same files from one download
QLP (tested on 30 red giants of the TESS continuous viewing zones): the detrended flux (KSPSAP_FLUX to sector 55,
DET_FLUX from 56) has no oscillation power left for νmax < ~15 μHz and outliers of 1e5 ppm in sector 26;
SAP_FLUX + rebin + highpass(σ = 2 d) keeps the envelopes down to νmax ~ 2 μHz.
"""
import argparse
import json
import os
import re
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

CACHE = Path(os.environ.get("SOLOIST_LC_CACHE", Path.home() / ".cache" / "soloist" / "lightcurves"))

KEPLER_URL = "https://archive.stsci.edu/missions/kepler/lightcurves"
MAST_INVOKE = "https://mast.stsci.edu/api/v0/invoke"
MAST_DOWNLOAD = "https://mast.stsci.edu/api/v0.1/Download/file"

TESS_AUTHORS = ("SPOC", "TESS-SPOC", "QLP")
FLUX_COLUMNS = ("PDCSAP_FLUX", "KSPSAP_FLUX", "FLUX_CORR", "DET_FLUX", "FLUX", "SAP_FLUX")
KEPLER_DEFAULT_BITMASK = 1 | 2 | 4 | 8 | 32 | 256 | 16384 | 65536 | 1048576
TESS_DEFAULT_BITMASK = 1 | 2 | 4 | 8 | 16 | 32 | 128 | 512 | 16384
TESS_QUERY_CHUNK = 100

_local = threading.local()


# ---------------------------------------------------------------- targets
def parse_target(target, mission=None):
    """'KIC 10289378', 'kplr010289378', 'TIC261136679', or an int plus mission -> (mission, id)."""
    s = str(target).strip()
    m = re.fullmatch(r"(?i)(kic|kplr|tic)?[\s_-]*0*(\d+)", s)
    if not m:
        raise ValueError(f"cannot parse target {target!r} (use KIC#### or TIC####)")
    prefix = (m.group(1) or "").lower()
    if prefix in ("kic", "kplr"):
        mis = "kepler"
    elif prefix == "tic":
        mis = "tess"
    elif mission:
        mis = mission.lower()
    else:
        raise ValueError(f"{target!r} has no KIC/TIC prefix: pass mission='kepler' or 'tess'")
    if mis not in ("kepler", "tess"):
        raise ValueError(f"unknown mission {mission!r}")
    return mis, int(m.group(2))


def target_name(mission, ident):
    return f"{'KIC' if mission == 'kepler' else 'TIC'}{ident}"


# ---------------------------------------------------------------- http
def _session():
    s = getattr(_local, "session", None)
    if s is None:
        try:
            import requests
            from requests.adapters import HTTPAdapter
            from urllib3.util.retry import Retry
        except ImportError as e:
            raise ImportError("soloist.lightcurves needs requests: uv pip install -e '.[lc]'") from e
        s = requests.Session()
        retry = Retry(total=5, connect=5, read=5, backoff_factor=0.5,
                      status_forcelist=(429, 500, 502, 503, 504), allowed_methods=None)
        s.mount("https://", HTTPAdapter(max_retries=retry, pool_connections=4, pool_maxsize=4))
        s.headers["User-Agent"] = "soloist-lightcurves"
        _local.session = s
    return s


def _mast(service, params):
    req = dict(service=service, format="json", params=params, pagesize=200000, page=1)
    r = _session().post(MAST_INVOKE, data={"request": json.dumps(req)}, timeout=300)
    r.raise_for_status()
    out = r.json()
    if out.get("status") != "COMPLETE":
        raise RuntimeError(f"MAST {service}: {out.get('status')} {out.get('msg')}")
    return out["data"]


def _fetch(url):
    """Download url into memory (bytes); raises on HTTP errors or a truncated transfer."""
    r = _session().get(url, timeout=300)
    r.raise_for_status()
    expected = r.headers.get("Content-Length")
    if expected is not None and r.headers.get("Content-Encoding") is None and int(expected) != len(r.content):
        raise OSError(f"truncated download of {url}: {len(r.content)} of {expected} bytes")
    return r.content


# ---------------------------------------------------------------- what to download
def _kepler_files(kic, cadence):
    kic9 = f"{kic:09d}"
    url = f"{KEPLER_URL}/{kic9[:4]}/{kic9}/"
    r = _session().get(url, timeout=120)
    if r.status_code == 404:
        return []
    r.raise_for_status()
    suffix = "llc" if cadence == "long" else "slc"
    names = sorted(set(re.findall(rf"kplr{kic9}-\d{{13}}_{suffix}\.fits", r.text)))
    return [dict(url=url + n, file=n, author="Kepler") for n in names]


def _tess_rows(tics):
    """All CAOM time-series rows for these TICs, in parallel chunks."""
    chunks = [tics[i:i + TESS_QUERY_CHUNK] for i in range(0, len(tics), TESS_QUERY_CHUNK)]
    params = lambda c: {"columns": "target_name,provenance_name,sequence_number,t_exptime,dataURL",
                        "filters": [{"paramName": "target_name", "values": [str(t) for t in c]},
                                    {"paramName": "dataproduct_type", "values": ["timeseries"]}]}
    with ThreadPoolExecutor(min(4, len(chunks))) as ex:
        return [row for part in ex.map(lambda c: _mast("Mast.Caom.Filtered", params(c)), chunks) for row in part]


def select_tess(rows, authors=TESS_AUTHORS, cadence="120"):
    """{tic: [file dicts]}: per (TIC, sector) the light curve of the first pipeline in `authors`."""
    rank = {a.upper(): i for i, a in enumerate(authors)}
    best = {}
    for r in rows:
        url = r.get("dataURL") or ""
        author = (r.get("provenance_name") or "").upper()
        if author not in rank or not url.endswith("lc.fits"):
            continue
        if author == "SPOC" and url.endswith("fast-lc.fits") != (cadence == "fast"):
            continue
        key = (int(r["target_name"]), int(r["sequence_number"]))
        cand = (rank[author], url)
        if key not in best or cand < best[key][0]:
            best[key] = (cand, dict(url=f"{MAST_DOWNLOAD}?uri={url}", file=url.rsplit("/", 1)[-1],
                                    author=r["provenance_name"], sector=key[1], exptime=r.get("t_exptime")))
    out = {}
    for (tic, sec), (_, f) in sorted(best.items()):
        out.setdefault(tic, []).append(f)
    return out


def _tag(mission, cadence, authors):
    return cadence if mission == "kepler" else f"{cadence}_{'-'.join(a.upper() for a in authors)}"


def store_path(mission, ident, cadence=None, authors=TESS_AUTHORS, cache=CACHE):
    """The cache file of one star: <cache>/<mission>/<id>_<selection>.parquet."""
    cad = cadence or ("long" if mission == "kepler" else "120")
    return Path(cache) / mission / f"{ident}_{_tag(mission, cad, authors)}.parquet"


def resolve(targets, mission=None, cadence=None, authors=TESS_AUTHORS, cache=CACHE, refresh=False,
            offline=False, workers=16):
    """{name: (store path, [file dicts with 'url', 'file', ...] or None)}.

    The file list is None when the cached store is used as is (no network); otherwise it
    is the current selection on MAST."""
    parsed = [parse_target(t, mission) for t in targets]
    out, todo = {}, {"kepler": [], "tess": []}
    for mis, ident in parsed:
        cad = cadence or ("long" if mis == "kepler" else "120")
        sp = store_path(mis, ident, cad, authors, cache) if cache else None      # cache=None: no cache
        name = target_name(mis, ident)
        if sp is not None and ((sp.exists() and not refresh) or offline) or (sp is None and offline):
            out[name] = (sp, None)
            if offline and (sp is None or not sp.exists()):
                warnings.warn(f"{name}: offline and nothing cached")
        else:
            todo[mis].append((ident, cad, sp))

    if todo["kepler"]:
        with ThreadPoolExecutor(workers) as ex:
            for (ident, cad, sp), files in zip(todo["kepler"], ex.map(lambda x: _kepler_files(x[0], x[1]),
                                                                      todo["kepler"])):
                out[target_name("kepler", ident)] = (sp, files)
    for cad in {c for _, c, _ in todo["tess"]}:
        group = [(i, sp) for i, c, sp in todo["tess"] if c == cad]
        sel = select_tess(_tess_rows([i for i, _ in group]), authors, cad)
        for ident, sp in group:
            out[target_name("tess", ident)] = (sp, sel.get(ident, []))
    return {target_name(m, i): out[target_name(m, i)] for m, i in parsed}


# ---------------------------------------------------------------- FITS -> raw table
def _fits_table(src, name=None):
    """A FITS light curve (path, or bytes) -> (raw DataFrame, meta).

    Raw columns: TIME, QUALITY, every flux column of FLUX_COLUMNS present (float32, as in the
    FITS) with its _ERR, FLUX_ERR if present, segment, file. Nothing is masked or normalised."""
    import io
    from astropy.io import fits

    if isinstance(src, (bytes, bytearray)):
        fobj, fname = io.BytesIO(src), name
    else:
        fobj, fname = src, name or Path(src).name
    with fits.open(fobj, memmap=False) as h:
        h0, h1 = h[0].header, h[1].header
        d = h[1].data
        cols = d.columns.names
        qcol = next((c for c in ("QUALITY", "SAP_QUALITY") if c in cols), None)
        raw = {"TIME": np.asarray(d["TIME"], dtype=np.float64),
               "QUALITY": np.asarray(d[qcol], dtype=np.int32) if qcol else np.zeros(len(d), np.int32)}
        fluxes = [c for c in FLUX_COLUMNS if c in cols]
        for c in fluxes + [f"{c}_ERR" for c in fluxes] + ["FLUX_ERR"]:
            if c in cols and c not in raw:
                raw[c] = np.asarray(d[c], dtype=np.float32)
        kepler = str(h0.get("TELESCOP", "")).strip().lower() == "kepler"
        segment = h0.get("QUARTER", h0.get("SECTOR", -1)) if kepler else h0.get("SECTOR", h0.get("QUARTER", -1))
        dt = h1.get("TIMEDEL")
    df = pd.DataFrame(raw)
    df["segment"] = np.int16(segment)
    df["file"] = fname
    meta = dict(segment=int(segment), kepler=kepler, fluxes=fluxes,
                cadence_s=None if dt is None else round(dt * 86400, 1))
    return df, meta


def _process(raw, meta, fname, flux_column=None, quality="default"):
    """Raw rows of one file -> DataFrame(time, flux [ppm], flux_err [ppm], segment)."""
    fcol = flux_column or next((c for c in FLUX_COLUMNS if c in meta["fluxes"]), None)
    if fcol is None or fcol not in meta["fluxes"]:
        raise KeyError(f"{fname}: no flux column {flux_column or FLUX_COLUMNS} (has {meta['fluxes']})")
    ecol = next((c for c in (f"{fcol}_ERR", "FLUX_ERR") if c in raw.columns and raw[c].notna().any()), None)
    t = raw["TIME"].to_numpy(np.float64)
    f = raw[fcol].to_numpy(np.float64)
    e = raw[ecol].to_numpy(np.float64) if ecol else np.full_like(f, np.nan)
    q = raw["QUALITY"].to_numpy(np.int64)
    if quality == "default":
        spoc_like = meta["kepler"] or fname.startswith(("tess", "hlsp_tess-spoc"))
        mask = (KEPLER_DEFAULT_BITMASK if meta["kepler"] else TESS_DEFAULT_BITMASK) if spoc_like else ~0
    elif quality == "none":
        mask = 0
    elif quality == "any":
        mask = ~0
    else:
        mask = int(quality)
    good = np.isfinite(t) & np.isfinite(f) & ((q & mask) == 0)
    t, f, e = t[good], f[good], e[good]
    med = np.median(f) if len(f) else np.nan
    df = pd.DataFrame({"time": t, "flux": (f / med - 1) * 1e6, "flux_err": e / abs(med) * 1e6,
                       "segment": np.full(len(t), meta["segment"])})
    df.attrs.update(file=fname, flux_column=fcol, cadence_s=meta["cadence_s"], n_dropped=int((~good).sum()))
    return df


def read(path, flux_column=None, quality="default"):
    """One FITS light curve -> DataFrame(time, flux, flux_err, segment) in ppm, plus attrs."""
    raw, meta = _fits_table(path)
    return _process(raw, meta, Path(path).name, flux_column, quality)


# ---------------------------------------------------------------- the parquet store
def _load_store(sp):
    if sp is None or not Path(sp).exists():
        return None, {}
    raw = pd.read_parquet(sp)
    return raw, raw.attrs.get("files", {})


def _save_store(sp, raw, files, attrs):
    sp = Path(sp)
    sp.parent.mkdir(parents=True, exist_ok=True)
    raw = raw.copy()
    raw["file"] = raw["file"].astype("category")
    raw.attrs = dict(attrs, files=files)
    tmp = sp.with_name(sp.name + f".part{threading.get_ident()}")
    raw.to_parquet(tmp, index=False)
    tmp.replace(sp)


def _update_stores(res, workers):
    """Download the files missing from each star's store (into memory), convert them and
    rewrite the store. Returns {name: (raw DataFrame or None, files meta)}."""
    stores = {name: _load_store(sp) for name, (sp, _) in res.items()}
    jobs = [(name, fd) for name, (sp, files) in res.items() if files
            for fd in files if fd["file"] not in stores[name][1]]

    def get(job):
        name, fd = job
        try:
            return _fits_table(_fetch(fd["url"]), fd["file"])
        except Exception as e:
            warnings.warn(f"{name}: failed {fd['file']}: {e}")
            return None

    with ThreadPoolExecutor(workers) as ex:
        got = list(ex.map(get, jobs))
    new = {}
    for (name, fd), r in zip(jobs, got):
        if r is not None:
            new.setdefault(name, []).append((fd, r))

    out = {}
    for name, (sp, files) in res.items():
        raw, meta = stores[name]
        if files is None:                                   # cached store used as is
            out[name] = (raw, meta)
            continue
        wanted = {fd["file"] for fd in files}
        parts = [raw[raw["file"].isin(wanted)]] if raw is not None else []
        meta = {k: v for k, v in meta.items() if k in wanted}
        for fd, (df, m) in new.get(name, []):
            parts.append(df)
            meta[fd["file"]] = dict(m, url=fd["url"], author=fd["author"])
        parts = [p for p in parts if len(p)]
        if not parts:
            out[name] = (None, {})
            continue
        raw = pd.concat(parts, ignore_index=True)
        raw["file"] = raw["file"].astype(str)
        if sp is not None and (new.get(name) or len(meta) != len(stores[name][1])):
            mis = "kepler" if name.startswith("KIC") else "tess"
            _save_store(sp, raw, meta, dict(name=name, mission=mis, id=int(name[3:]),
                                            time_ref="BKJD = BJD - 2454833" if mis == "kepler" else "BTJD = BJD - 2457000"))
        out[name] = (raw, meta)
    return out


def _stitch(name, raw, meta, flux_column, quality):
    pairs = []
    if raw is not None:
        for fname, rows in raw.groupby("file", sort=False, observed=True):
            try:
                pairs.append((meta[fname], _process(rows, meta[fname], fname, flux_column, quality)))
            except Exception as e:
                warnings.warn(f"{name}: cannot use {fname}: {e}")
    parts = [p for _, p in pairs]
    mission = "kepler" if name.startswith("KIC") else "tess"
    if parts:
        df = pd.concat(parts, ignore_index=True).sort_values("time", kind="stable").reset_index(drop=True)
    else:
        df = pd.DataFrame({"time": [], "flux": [], "flux_err": [], "segment": pd.Series([], dtype=int)})
    df.attrs = dict(mission=mission, id=int(name[3:]), name=name,
                    time_ref="BKJD = BJD - 2454833" if mission == "kepler" else "BTJD = BJD - 2457000",
                    files=[p.attrs["file"] for p in parts],
                    cadence_s={m["segment"]: m["cadence_s"] for m, _ in pairs},
                    authors={m["segment"]: m["author"] for m, _ in pairs},
                    flux_column=sorted({p.attrs["flux_column"] for p in parts}))
    return df


# ---------------------------------------------------------------- public API
def lightcurves(targets, mission=None, cadence=None, authors=TESS_AUTHORS, flux_column=None,
                quality="default", cache=CACHE, refresh=False, offline=False, workers=16):
    """{name: DataFrame} for a list of targets. See the module docstring for the options.
    cache=None: no parquet cache is read or written (everything from MAST, in memory)."""
    if isinstance(targets, (str, int)):
        targets = [targets]
    res = resolve(targets, mission=mission, cadence=cadence, authors=tuple(authors), cache=cache,
                  refresh=refresh, offline=offline, workers=workers)
    stores = _update_stores(res, workers)
    with ThreadPoolExecutor(min(workers, 8)) as ex:
        dfs = ex.map(lambda kv: _stitch(kv[0], kv[1][0], kv[1][1], flux_column, quality), stores.items())
        return dict(zip(stores, dfs))


def lightcurve(target, **kw):
    """DataFrame (time, flux [ppm], flux_err [ppm], segment) for one star."""
    return next(iter(lightcurves([target], **kw).values()))


def rebin(df, cadence_s=1800.0, min_fill=0.5):
    """Bin a light curve to a common cadence (default 30 min), segment by segment.

    TESS full-frame-image light curves (QLP, TESS-SPOC) are sampled at 1800 s (sectors 1-26), 600 s (27-55) and
    200 s (56 on); binned to `cadence_s` every sector has the same Nyquist frequency (277.8 μHz for 1800 s) and the
    same sinc² attenuation, so one power spectrum can be made of all of them.

    Per segment: if its cadence (df.attrs["cadence_s"], else the median time step) is already within 1% of
    `cadence_s` or longer, it is kept as is. Otherwise the points are averaged in bins of `cadence_s` on a grid
    that starts at the segment's first point; a bin is kept if it holds at least `min_fill` of the points a full
    bin would have (3 of 9 points left by a quality mask would be a 1.7x noisier bin). time = mean time of the
    bin's points, flux = mean, flux_err = sqrt(sum err²) / n.
    Returns a DataFrame like the input (time, flux, flux_err, segment; attrs kept, cadence_s set to the binned
    value per segment and the original kept in attrs["cadence_native_s"])."""
    native = {int(k): v for k, v in (df.attrs.get("cadence_s") or {}).items()}
    out, cad = [], {}
    for seg, g in df.groupby("segment", sort=True):
        t, f, e = g["time"].to_numpy(), g["flux"].to_numpy(), g["flux_err"].to_numpy()
        dt = native.get(int(seg)) or (float(np.median(np.diff(t))) * 86400 if len(t) > 1 else cadence_s)
        if dt >= 0.99 * cadence_s or len(t) < 2:
            out.append(g[["time", "flux", "flux_err", "segment"]])
            cad[int(seg)] = float(dt)
            continue
        i = np.floor((t - t[0]) * 86400 / cadence_s + 1e-6).astype(np.int64)
        n = np.bincount(i)
        keep = n >= min_fill * cadence_s / dt
        nk = n[keep]
        out.append(pd.DataFrame({"time": np.bincount(i, t)[keep] / nk, "flux": np.bincount(i, f)[keep] / nk,
                                 "flux_err": np.sqrt(np.bincount(i, e ** 2)[keep]) / nk,
                                 "segment": np.full(int(keep.sum()), seg, dtype=g["segment"].dtype)}))
        cad[int(seg)] = float(cadence_s)
    res = (pd.concat(out, ignore_index=True).sort_values("time", kind="stable").reset_index(drop=True) if out
           else df[["time", "flux", "flux_err", "segment"]].copy())
    res.attrs = dict(df.attrs, cadence_s=cad, cadence_native_s=native, rebin_s=float(cadence_s))
    return res


def _robust_sigma(x):
    return 1.4826 * float(np.median(np.abs(x - np.median(x)))) if len(x) else np.nan


def sigma_clip(df, nsig=5.0):
    """Drop the points more than `nsig` robust sigma (1.4826 MAD) from the median of their own segment.
    Returns the clipped DataFrame (attrs kept, attrs["n_clipped"] = number of points removed)."""
    f, seg = df["flux"].to_numpy(), df["segment"].to_numpy()
    keep = np.ones(len(f), bool)
    for s in np.unique(seg):
        m = seg == s
        keep[m] = np.abs(f[m] - np.median(f[m])) <= nsig * _robust_sigma(f[m])
    out = df[keep].reset_index(drop=True)
    out.attrs = dict(df.attrs, n_clipped=int((~keep).sum()) + int(df.attrs.get("n_clipped", 0)))
    return out


def highpass(df, sigma_d=1.0, nsig=5.0, gap_d=0.5, n_iter=2):
    """High-pass filter a light curve: subtract a Gaussian-smoothed copy of itself (and clip outliers).

    Meant for uncorrected photometry (e.g. QLP SAP_FLUX) whose slow systematics would otherwise leak over the
    whole spectrum. The light curve is cut into continuous stretches at gaps longer than `gap_d` days (TESS
    orbits); in each, the flux is smoothed with a Gaussian of standard deviation `sigma_d` days (missing
    points carry no weight; the kernel is truncated at the ends of the stretch) and the smooth curve subtracted.
    Away from the edges the power is multiplied by

        H²(ν) = [1 - exp(-2 π² σ² ν²)]²      (highpass_transfer; half power at ν = 0.249 / σ [c/d]: 2.9 μHz for σ = 1 d,
                                              90% at 0.388 / σ: 4.5 μHz)

    With nsig: points more than `nsig` robust sigma from zero in the filtered flux of their segment are left out
    of the smooth curve, which is recomputed (`n_iter` passes), and are dropped from the result.
    Returns DataFrame(time, flux, flux_err, segment), attrs kept plus highpass_sigma_d and n_clipped."""
    from scipy.ndimage import gaussian_filter1d

    t, f, seg = df["time"].to_numpy(), df["flux"].to_numpy(), df["segment"].to_numpy()
    good = np.ones(len(t), bool)
    res = np.zeros(len(t))
    stretches = np.split(np.arange(len(t)), np.flatnonzero(np.diff(t) > gap_d) + 1) if len(t) else []
    for _ in range(max(1, n_iter if nsig else 1)):
        for idx in stretches:
            dt = float(np.median(np.diff(t[idx]))) if len(idx) > 2 else 0.0
            if dt <= 0 or good[idx].sum() < 3:
                res[idx] = f[idx] - (np.median(f[idx][good[idx]]) if good[idx].any() else 0.0)
                continue
            k = np.round((t[idx] - t[idx[0]]) / dt).astype(np.int64)
            num, den = np.zeros(k[-1] + 1), np.zeros(k[-1] + 1)
            np.add.at(num, k, np.where(good[idx], f[idx], 0.0))
            np.add.at(den, k, good[idx].astype(float))
            s = sigma_d / dt
            smooth = gaussian_filter1d(num, s, mode="constant") / np.maximum(gaussian_filter1d(den, s, mode="constant"), 1e-9)
            res[idx] = f[idx] - smooth[k]
        if not nsig:
            break
        for sgm in np.unique(seg):
            m = seg == sgm
            r = res[m]
            good[m] = np.abs(r - np.median(r[good[m]] if good[m].any() else r)) <= nsig * _robust_sigma(r[good[m]] if good[m].any() else r)
    out = pd.DataFrame({"time": t[good], "flux": res[good], "flux_err": df["flux_err"].to_numpy()[good], "segment": seg[good]})
    out.attrs = dict(df.attrs, highpass_sigma_d=float(sigma_d),
                     n_clipped=int((~good).sum()) + int(df.attrs.get("n_clipped", 0)))
    return out


def highpass_transfer(nu, sigma_d):
    """Power transfer function H²(ν) of highpass(); nu in μHz, sigma_d in days."""
    x = np.asarray(nu, float) * 86400e-6 * sigma_d
    return (1.0 - np.exp(-2.0 * np.pi ** 2 * x ** 2)) ** 2


def flux_versions(targets, flux_columns, **kw):
    """{name: {flux_column: DataFrame}}: the light curves of lightcurves() made from several flux columns of the
    same files (one download), e.g. flux_columns=(None, "SAP_FLUX") for a pipeline's corrected flux (None = its
    default: PDCSAP / KSPSAP / DET ...) next to its simple-aperture flux. Other arguments as lightcurves()."""
    if isinstance(targets, (str, int)):
        targets = [targets]
    quality = kw.pop("quality", "default")
    workers = kw.get("workers", 16)
    kw["authors"] = tuple(kw.get("authors", TESS_AUTHORS))
    stores = _update_stores(resolve(targets, **kw), workers)
    return {name: {c: _stitch(name, raw, meta, c, quality) for c in flux_columns} for name, (raw, meta) in stores.items()}


def power_spectrum(df, fmax=None, oversample=1, fmin=None):
    """Power density spectrum (nu [μHz], psd [ppm^2/μHz]) of a light-curve DataFrame.

    soloist.spectrum.fourier(return_val="psd") (Kjeldsen & Bedding 1995
    normalisation: a sine of amplitude A has integrated power A^2, white noise integrates to
    2 var), on its default grid: spacing 1/(N · median dt)/oversample from one step up to
    the Nyquist frequency of the median cadence. fmin / fmax [μHz] restrict the grid.
    """
    from .spectrum import fourier

    c = 86400e-6                                                      # 1 μHz in cycles/day
    t = df["time"].to_numpy() - df["time"].iloc[0]                    # days
    y = df["flux"].to_numpy()                                         # ppm
    kw = dict(oversampling=oversample, freqMin=None if fmin is None else fmin * c,
              freqMax=None if fmax is None else fmax * c)
    f, p = _fourier_psd_chunked(t, y, **kw) if len(t) > PSD_CHUNK_N else fourier(t, y, return_val="psd", **kw)
    return f / c, p * c


PSD_CHUNK_N = 300_000        # light curves longer than this (Kepler short cadence: 1.5 million points) take the
PSD_CHUNK = 1_000_000        # chunked route below, this many frequencies per Lomb-Scargle call


def _fourier_psd_chunked(x, y, oversampling=1, freqMin=None, freqMax=None, chunk=None):
    """soloist.spectrum.fourier(x, y, return_val="psd") evaluated in pieces of the frequency grid: the same grid,
    the same normalisation (area of the spectral window of a sine at mid-range, summed on a 10 times finer grid
    over the whole range). Checked on KIC 6116048 in short cadence (1.57 million points, 787,479
    frequencies) against fourier(): the power differs by one constant factor of 1 + 2.6e-10 (the window area summed
    in pieces) as long as the power grid fits in one piece, as it does here. With pieces of 200,000 frequencies the
    power itself differs by up to 0.7% and the run takes 136 s instead of 28 s, because astropy's fast Lomb-Scargle
    is an approximation that depends on where a grid starts: keep PSD_CHUNK above the number of frequencies.
    fourier() itself evaluates the 10 times finer window grid in one call, which for such a light curve (7.9
    million window frequencies) needs more than 17 GB; this route peaks below 6 GB."""
    from astropy.timeseries import LombScargle
    chunk = chunk or PSD_CHUNK
    Nx = len(x)
    dx = np.median(x[1:] - x[:-1])
    dfreq = 1.0 / dx / Nx
    if freqMin is None:
        freqMin = dfreq
    if freqMax is None:
        freqMax = 0.5 / dx
    freq = np.arange(freqMin, freqMax, dfreq / oversampling)
    nu = 0.5 * (freqMin + freqMax)
    freq_window = np.arange(freqMin, freqMax, dfreq / 10)
    ls_w = LombScargle(x, np.sin(2 * np.pi * nu * x))
    area = 0.0
    for i in range(0, len(freq_window), chunk):
        area += float(np.sum(ls_w.power(freq_window[i:i + chunk], normalization="psd"))) / Nx * 4.0
    Tobs = 1.0 / (np.median(freq_window[1:] - freq_window[:-1]) * area)
    ls = LombScargle(x, y)
    p = np.concatenate([ls.power(freq[i:i + chunk], normalization="psd") for i in range(0, len(freq), chunk)])
    return freq, p / Nx * 4.0 * Tobs


WINDOW_EDGES = np.geomspace(1e-3, 283.3, 301)     # μHz: log bins of the stored spectral window


def window_spectrum(df, edges=WINDOW_EDGES):
    """Spectral window of a light curve's sampling, for soloist.background's leakage term.

    The power density spectrum (same routine and KB95 normalisation as power_spectrum) of a
    unit-amplitude sine at f0 = max(0.05 μHz, 5/T) sampled at the light curve's time stamps, so
    that it integrates to 1: W(ν) is the fraction of a narrow signal's power that the gapped
    window spreads to the offset ν - f0 (sidelobes ~ ν^-2 for sharp-edged gaps). Returned as the
    mean of W in the log bins `edges` (the fine structure from periodic gaps averaged out):
    (bin centres [μHz], W [1/μHz]); bins without frequencies are nan."""
    from .spectrum import fourier

    c = 86400e-6
    t = df["time"].to_numpy() - df["time"].iloc[0]
    f0 = max(0.05, 5.0 / (t[-1] * 86400) * 1e6)                       # μHz
    f, p = fourier(t, np.sin(2 * np.pi * f0 * c * t), return_val="psd")
    nu, w = f / c, p * c
    i = np.digitize(nu, edges) - 1
    ok = (i >= 0) & (i < len(edges) - 1)
    s = np.bincount(i[ok], w[ok], minlength=len(edges) - 1)
    n = np.bincount(i[ok], minlength=len(edges) - 1)
    return np.sqrt(edges[1:] * edges[:-1]), np.where(n > 0, s / np.maximum(n, 1), np.nan)


def log_smooth(nu, psd, n_bins=300, min_points=5):
    """Mean of psd in log-spaced frequency bins covering the whole range.

    Bins with fewer than `min_points` spectrum points (the lowest frequencies, where a log bin
    is narrower than a few frequency steps) are merged with the following bins until they
    hold at least `min_points`. Returns (geometric-mean frequency, mean psd) per bin.
    """
    nu, psd = np.asarray(nu), np.asarray(psd)
    if len(nu) < min_points:
        return nu, psd
    edges = np.geomspace(nu[0], nu[-1] * (1 + 1e-12), n_bins + 1)
    idx = np.searchsorted(nu, edges)                   # start index of each log bin
    starts = [0]
    for j in idx[1:]:
        if j - starts[-1] >= min_points:
            starts.append(j)
    if len(nu) - starts[-1] < min_points and len(starts) > 1:
        starts.pop()                                   # fold a short last bin into the previous one
    starts = np.array(starts)
    n = np.diff(np.append(starts, len(nu)))
    keep = n > 0
    starts, n = starts[keep], n[keep]
    mean_p = np.add.reduceat(psd, starts) / n
    mean_lognu = np.add.reduceat(np.log(nu), starts) / n
    return np.exp(mean_lognu), mean_p


def plot(lc, nu=None, psd=None, numax=None, path=None, title=None, smooth_bins=300):
    """Light curve (top) and power density spectrum on log-log axes (bottom) of one star.

    lc: DataFrame from lightcurve(). nu, psd: from power_spectrum(lc), computed if not given.
    numax [μHz]: optional dashed marker. path: save the figure there (any matplotlib format).
    The spectrum is drawn raw (grey) and averaged in `smooth_bins` log-spaced bins over the
    whole range (blue; see log_smooth: sparse low-frequency bins are merged).
    Returns the matplotlib Figure (not shown: call plt.show() yourself if you want a window).
    """
    import matplotlib.pyplot as plt

    if nu is None or psd is None:
        nu, psd = power_spectrum(lc)
    a = lc.attrs
    blue, light, grey, ink, muted = "#2a78d6", "#86b6ef", "#c9c8c3", "#0b0b0b", "#52514e"
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6.5), height_ratios=[1, 1.3], layout="constrained")
    for ax in (ax1, ax2):
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=muted, labelsize=8)

    # light curve: alternating shades per quarter / sector, robust y-range
    segs = sorted(set(lc["segment"]))
    for i, sgm in enumerate(segs):
        m = (lc["segment"] == sgm).to_numpy()
        ax1.plot(lc["time"].to_numpy()[m], lc["flux"].to_numpy()[m], ",", color=blue if i % 2 == 0 else light,
                 rasterized=True)
    if len(lc):
        lo, hi = np.percentile(lc["flux"], [0.1, 99.9])
        pad = 0.1 * (hi - lo)
        ax1.set_ylim(lo - pad, hi + pad)
    ax1.set_xlabel(f"time [d]  ({a.get('time_ref', '')})", fontsize=9, color=ink)
    ax1.set_ylabel("flux [ppm]", fontsize=9, color=ink)

    # power spectrum: raw + log-binned mean
    ok = (nu > 0) & (psd > 0)
    ax2.loglog(nu[ok], psd[ok], color=grey, lw=0.4, rasterized=True, label="power density")
    c, m = log_smooth(nu[ok], psd[ok], smooth_bins)
    if len(c) > 1:
        ax2.loglog(c, m, color=blue, lw=1.5, label="mean in log bins")
    if numax:
        ax2.axvline(numax, color=muted, lw=1, ls="--")
        ax2.text(numax, 0.97, " νmax", transform=ax2.get_xaxis_transform(), va="top", fontsize=8, color=muted)
    ax2.set_xlim(nu[ok][0], nu[ok][-1])
    ax2.set_ylim(np.percentile(psd[ok], 1), psd[ok].max() * 2)
    ax2.set_xlabel("frequency [μHz]", fontsize=9, color=ink)
    ax2.set_ylabel("power density [ppm²/μHz]", fontsize=9, color=ink)
    ax2.legend(frameon=False, fontsize=8, loc="lower left")

    authors = ",".join(sorted(set(a.get("authors", {}).values()))) or a.get("mission", "")
    span = lc["time"].iloc[-1] - lc["time"].iloc[0] if len(lc) else 0
    kind = ("quarter" if a.get("mission") == "kepler" else "sector") + ("s" if len(segs) != 1 else "")
    head = title or f"{a.get('name', '')}   {authors}, {len(segs)} {kind}, {span:.0f} d, {len(lc)} points"
    ax1.set_title(head, loc="left", fontsize=10, color=ink)
    if path:
        fig.savefig(path, dpi=150)
    return fig


def write(df, path):
    """Write a light curve; the format follows the suffix.

    .parquet (default of the CLI): columns time, flux, flux_err, segment, with df.attrs kept
    in the file metadata (read back with pd.read_parquet; dict keys come back as strings).
    .txt: plain text with a header.
    """
    path = Path(path)
    cols = ["time", "flux", "flux_err", "segment"]
    if path.suffix == ".parquet":
        df[cols].to_parquet(path, index=False)
        return path
    a = df.attrs
    head = (f"{a.get('name', '')} {a.get('mission', '')}  time: {a.get('time_ref', '')} [d]; "
            f"flux, flux_err: ppm\nfiles: {' '.join(a.get('files', []))}\n{' '.join(cols)}")
    np.savetxt(path, df[cols].to_numpy(), header=head, fmt=["%.7f", "%.3f", "%.3f", "%d"])
    return path


def write_psd(nu, psd, path, attrs=None):
    """Write a power spectrum (freq_uHz, psd [ppm^2/μHz]); format by suffix (.parquet or .txt).
    The project PDS/ loader (soloist.project.load_star) reads the two-column .txt form."""
    path = Path(path)
    if path.suffix == ".parquet":
        out = pd.DataFrame({"freq_uHz": nu, "psd": psd})
        out.attrs = dict(attrs or {}, units="freq_uHz: μHz; psd: ppm^2/μHz (soloist.spectrum.fourier, KB95: sine of amplitude A -> integrated power A^2)")
        out.to_parquet(path, index=False)
    else:
        np.savetxt(path, np.c_[nu, psd], fmt=["%.8f", "%.6e"],
                   header="frequency [uHz]  power density [ppm^2/uHz] (soloist.spectrum.fourier, KB95: sine of amplitude A -> integrated power A^2)")
    return path


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("targets", nargs="*", help="KIC#### / TIC#### (bare numbers need --mission)")
    p.add_argument("-f", "--file", help="text file with one target per line (first column used)")
    p.add_argument("--mission", choices=("kepler", "tess"), help="for bare numbers")
    p.add_argument("--short", action="store_true", help="Kepler short cadence (58.8 s)")
    p.add_argument("--fast", action="store_true", help="TESS SPOC 20 s cadence")
    p.add_argument("--authors", default=",".join(TESS_AUTHORS), help="TESS pipelines in order of preference")
    p.add_argument("--flux", default=None, help="flux column (default: PDCSAP / KSPSAP / ...)")
    p.add_argument("--quality", default="default", help="default | none | any | <int bitmask>")
    p.add_argument("-o", "--out", default=None, help="write <name>.lc.parquet here")
    p.add_argument("--psd", action="store_true", help="also write the power spectrum <name>.psd.parquet")
    p.add_argument("--plot", action="store_true", help="also save <name>.png: light curve + log-log power spectrum")
    p.add_argument("--txt", action="store_true", help="write plain text (.txt) instead of parquet "
                   "(the project PDS/ folder needs the .txt spectra)")
    p.add_argument("-j", "--jobs", type=int, default=16, help="parallel downloads")
    p.add_argument("--refresh", action="store_true", help="query MAST again (new TESS sectors)")
    p.add_argument("--offline", action="store_true", help="use the parquet cache only, no network")
    p.add_argument("--cache", default=str(CACHE))
    p.add_argument("--no-cache", action="store_true", help="don't read or write the parquet cache (light curves in memory only)")
    p.add_argument("--no-lc", action="store_true", help="with -o: don't write the light curves (only --psd / --plot)")
    a = p.parse_args()

    targets = list(a.targets)
    if a.file:
        targets += [l.split()[0] for l in Path(a.file).read_text().splitlines() if l.strip() and not l.startswith("#")]
    if not targets:
        p.error("no targets")
    if (a.psd or a.plot) and not a.out:
        p.error("--psd / --plot write into the -o folder: give -o DIR")
    if a.short and a.fast:
        p.error("--short is for Kepler, --fast for TESS: run them separately")
    cadence = "short" if a.short else "fast" if a.fast else None
    quality = a.quality if a.quality in ("default", "none", "any") else int(a.quality)

    t0 = time.time()
    lcs = lightcurves(targets, mission=a.mission, cadence=cadence, authors=a.authors.split(","),
                      flux_column=a.flux, quality=quality, cache=None if a.no_cache else a.cache, refresh=a.refresh,
                      offline=a.offline, workers=a.jobs)
    dt = time.time() - t0
    if a.out:
        Path(a.out).mkdir(parents=True, exist_ok=True)
    for name, df in lcs.items():
        if a.out and len(df):
            ext = "txt" if a.txt else "parquet"
            if not a.no_lc:
                write(df, Path(a.out) / f"{name}.lc.{ext}")
            if a.psd or a.plot:
                nu, ps = power_spectrum(df)
            if a.psd:
                write_psd(nu, ps, Path(a.out) / f"{name}.psd.{ext}", {"name": name})
            if a.plot:
                import matplotlib
                matplotlib.use("Agg")
                import matplotlib.pyplot as plt
                plt.close(plot(df, nu, ps, path=Path(a.out) / f"{name}.png"))
        segs = sorted(set(df["segment"])) if len(df) else []
        span = df["time"].iloc[-1] - df["time"].iloc[0] if len(df) else 0
        authors = sorted(set(df.attrs["authors"].values()))
        print(f"{name:14s} {len(df):8d} pts  {len(segs):3d} {'quarters' if name.startswith('KIC') else 'sectors '} "
              f"{span:7.1f} d  {','.join(authors) or '-':18s} rms {np.std(df['flux']) if len(df) else np.nan:8.1f} ppm"
              f"  segments {segs}")
    print(f"{len(lcs)} stars in {dt:.1f} s ({dt / len(lcs):.2f} s per star)")


if __name__ == "__main__":
    main()
