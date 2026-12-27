"""Find out which light curves MAST has of a star, and download their files.

Workflow: stage lightcurves, first step. Called by lightcurves.py. The downloaded files go to product.py.

Kepler stars: the archive folder of the star is listed. TESS stars: one query to the CAOM database serves up to 100 stars.
Its rows already contain the address of the light curve, so no second query is needed (15 s for 300 stars). Every thread
has its own connection and tries again after an error, because MAST closes idle connections. MAST was four times faster
than its mirror at AWS.
"""
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor

KEPLER = "https://archive.stsci.edu/missions/kepler/lightcurves"
INVOKE = "https://mast.stsci.edu/api/v0/invoke"
DOWNLOAD = "https://mast.stsci.edu/api/v0.1/Download/file"
AUTHORS = ("SPOC", "TESS-SPOC", "QLP")  # TESS pipelines in descending priority
STARS_PER_QUERY = 100
PAUSES = 2, 10, 30  # s, before a failed query is sent again
DEFAULT_CADENCE = {"kepler": "long", "tess": "120"}

_thread = threading.local()


def parse_target(target, mission=None):
    """Split the name of a star into mission and number.

    Accepts 'KIC 10289378', 'kplr010289378', 'TIC261136679', or a number together with a mission.
    """
    m = re.fullmatch(r"(?i)(kic|kplr|tic)?[\s_-]*0*(\d+)", str(target).strip())
    if not m:
        raise ValueError(f"cannot parse target {target!r} (use KIC#### or TIC####)")
    prefix = (m.group(1) or "").lower()
    mission = {"kic": "kepler", "kplr": "kepler", "tic": "tess"}.get(prefix) or (mission or "").lower()
    if not mission:
        raise ValueError(f"{target!r} has no KIC/TIC prefix: pass mission='kepler' or 'tess'")
    if mission not in DEFAULT_CADENCE:
        raise ValueError(f"unknown mission {mission!r}")
    return mission, int(m.group(2))


def target_name(mission, ident):
    """The standard name of a star, like KIC10289378."""
    return f"{'KIC' if mission == 'kepler' else 'TIC'}{ident}"


def _session():
    """The connection of this thread. It tries again after errors."""
    if not hasattr(_thread, "session"):
        try:
            import requests
            from requests.adapters import HTTPAdapter
            from urllib3.util.retry import Retry
        except ImportError as e:
            raise ImportError("light curves from MAST need requests: uv pip install -e '.[lc]'") from e
        retry = Retry(total=5, backoff_factor=0.5, status_forcelist=(429, 500, 502, 503, 504), allowed_methods=None)
        _thread.session = requests.Session()
        _thread.session.mount("https://", HTTPAdapter(max_retries=retry, pool_connections=4, pool_maxsize=4))
        _thread.session.headers["User-Agent"] = "soloist-lightcurves"
    return _thread.session


def fetch(url):
    """Download a file into memory. An HTTP error or an incomplete transfer raises an error."""
    r = _session().get(url, timeout=300)
    r.raise_for_status()
    expected = r.headers.get("Content-Length")
    if expected is not None and r.headers.get("Content-Encoding") is None and int(expected) != len(r.content):
        raise OSError(f"truncated download of {url}: {len(r.content)} of {expected} bytes")
    return r.content


def kepler_files(kic, cadence="long"):
    """The light-curve files of a Kepler star: a list of dict(url, file, author)."""
    kic = f"{kic:09d}"
    url = f"{KEPLER}/{kic[:4]}/{kic}/"
    r = _session().get(url, timeout=120)
    if r.status_code == 404:
        return []
    r.raise_for_status()
    kind = "llc" if cadence == "long" else "slc"
    return [dict(url=url + name, file=name, author="Kepler")
            for name in sorted(set(re.findall(rf"kplr{kic}-\d{{13}}_{kind}\.fits", r.text)))]


def _ask(request):
    """Send a query to MAST and return the rows. MAST sometimes answers a correct query with ERROR, so it is repeated."""
    for pause in (*PAUSES, 0):
        r = _session().post(INVOKE, data={"request": json.dumps(request)}, timeout=300)
        r.raise_for_status()
        answer = r.json()
        if answer.get("status") == "COMPLETE":
            return answer["data"]
        time.sleep(pause)
    raise RuntimeError(f"MAST: {answer.get('status')} {answer.get('msg')}")


def tess_files(tics, authors=AUTHORS, cadence="120"):
    """The light-curve files of TESS stars: {tic: list of dict(url, file, author, sector, exptime)}."""
    def query(part):
        """The rows for up to 100 stars."""
        filters = [{"paramName": "target_name", "values": list(map(str, part))},
                   {"paramName": "dataproduct_type", "values": ["timeseries"]}]
        columns = "target_name,provenance_name,sequence_number,t_exptime,dataURL"
        request = dict(service="Mast.Caom.Filtered", format="json", params=dict(columns=columns, filters=filters),
                       pagesize=200000, page=1)
        return _ask(request)

    parts = [tics[i:i + STARS_PER_QUERY] for i in range(0, len(tics), STARS_PER_QUERY)]
    with ThreadPoolExecutor(4) as pool:
        return select([row for rows in pool.map(query, parts) for row in rows], authors, cadence)


def select(rows, authors=AUTHORS, cadence="120"):
    """Choose one light curve per star and sector: the one of the first pipeline in `authors` that has it.

    SPOC has 120 s data and for some stars also 20 s data of the same sector. cadence "120" takes the first and "fast" the
    second. "fast-binned" takes the 20 s data where they exist and the 120 s data elsewhere.
    """
    rank = {a.upper(): i for i, a in enumerate(authors)}
    best = {}
    for r in rows:
        url, author = r.get("dataURL") or "", (r.get("provenance_name") or "").upper()
        if author not in rank or not url.endswith("lc.fits"):
            continue
        fast = url.endswith("fast-lc.fits")
        if author == "SPOC" and (fast if cadence == "120" else not fast and cadence == "fast"):
            continue
        key = int(r["target_name"]), int(r["sequence_number"])
        order = rank[author], not fast, url
        if key not in best or order < best[key][0]:
            best[key] = order, dict(url=f"{DOWNLOAD}?uri={url}", file=url.rsplit("/", 1)[-1], author=r["provenance_name"],
                                    sector=key[1], exptime=r.get("t_exptime"))
    out = {}
    for (tic, _), (_, file) in sorted(best.items(), key=lambda item: item[0]):
        out.setdefault(tic, []).append(file)
    return out
