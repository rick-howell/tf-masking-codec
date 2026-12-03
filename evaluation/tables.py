"""Merge new result rows into an existing CSV table.

run_all.py and evaluate.py each write a table of conditions. A run that
covers only some conditions (for example ``python run_all.py --rates 64``)
must not
erase the rows of the others, so both scripts merge: a new row replaces
the old row with the same key, and every other old row is kept.
"""

import csv
from pathlib import Path

EXCERPT_ORDER = ["speech", "harpsichord", "castanets"]
PAM_ORDER = ["baseline", "improved"]   # any other PAM name sorts after these


def _rank(value, order):
    return order.index(value) if value in order else len(order)


def sort_key(row: dict) -> tuple:
    """Excerpt, then PAM, then target rate, in the report's order."""
    return (_rank(row.get("excerpt"), EXCERPT_ORDER),
            _rank(row.get("pam"), PAM_ORDER),
            int(float(row.get("target_kbps", 0))))


def read_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def merge_rows(old: list[dict], new: list[dict], key: tuple[str, ...]) -> list[dict]:
    """Old rows whose key matches no new row, plus all new rows, sorted."""
    def k(row):
        return tuple(str(row.get(f)) for f in key)
    replaced = {k(r) for r in new}
    merged = [r for r in old if k(r) not in replaced] + list(new)
    return sorted(merged, key=sort_key)


def write_rows(path: Path, rows: list[dict]) -> None:
    fields = list(rows[0])
    for r in rows[1:]:                       # keep columns of older rows too
        fields += [f for f in r if f not in fields]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, restval="")
        w.writeheader()
        w.writerows(rows)


def update_csv(path: Path, new: list[dict], key: tuple[str, ...]) -> list[dict]:
    """Merge ``new`` into the CSV at ``path``, write it, return all rows."""
    rows = merge_rows(read_rows(path), new, key)
    if rows:
        write_rows(path, rows)
    return rows
