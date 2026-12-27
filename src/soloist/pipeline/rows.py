"""Read and write CSV tables as text, so that stored results keep their exact digits.

Workflow: used by driver.py, project.py and provenance.py for every table of a run.
"""
import csv


def read_rows(path):
    """Read a table as {star: {column: text}}. A star that occurs twice is an error."""
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = {}
        for r in csv.DictReader(f):
            if r["star"] in rows:
                raise ValueError(f"duplicate star {r['star']} in {path}")
            rows[r["star"]] = r
        return rows


def write_rows(path, rows):
    """Write rows with all the columns that occur in any of them."""
    cols = dict.fromkeys(key for row in rows for key in row)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
