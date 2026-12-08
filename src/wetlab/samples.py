"""A small sample and freezer-inventory registry backed by SQLite.

It models what ELN/LIMS tools such as Benchling, Labguru or eLabFTW track
for physical samples: a unique ID, where the tube is (freezer, box,
position), what it was derived from, and how many freeze-thaw cycles it
has had. Records export to CSV for bulk import into those tools.
"""

from __future__ import annotations

import sqlite3
from datetime import date
from pathlib import Path

import pandas as pd

SCHEMA = """
CREATE TABLE IF NOT EXISTS boxes (
    box_id      TEXT PRIMARY KEY,
    freezer     TEXT NOT NULL,
    shelf       TEXT,
    n_rows      INTEGER NOT NULL DEFAULT 9,
    n_cols      INTEGER NOT NULL DEFAULT 9
);
CREATE TABLE IF NOT EXISTS samples (
    sample_id     TEXT PRIMARY KEY,
    name          TEXT NOT NULL,
    sample_type   TEXT NOT NULL,
    parent_id     TEXT REFERENCES samples(sample_id),
    box_id        TEXT REFERENCES boxes(box_id),
    position      TEXT,
    volume_ul     REAL CHECK (volume_ul IS NULL OR volume_ul >= 0),
    concentration TEXT,
    created_on    TEXT NOT NULL,
    freeze_thaws  INTEGER NOT NULL DEFAULT 0,
    status        TEXT NOT NULL DEFAULT 'available'
                  CHECK (status IN ('available', 'used_up', 'discarded')),
    UNIQUE (box_id, position)
);
CREATE TABLE IF NOT EXISTS events (
    event_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    sample_id  TEXT NOT NULL REFERENCES samples(sample_id),
    on_date    TEXT NOT NULL,
    action     TEXT NOT NULL,
    detail     TEXT
);
"""

PREFIX = {"cell_pellet": "CP", "rna": "RNA", "cdna": "CDNA", "dna": "DNA",
          "protein_lysate": "LYS", "plasmid": "PL", "antibody": "AB", "other": "SMP"}


class Registry:
    def __init__(self, path: str | Path = ":memory:"):
        self.con = sqlite3.connect(str(path))
        self.con.execute("PRAGMA foreign_keys = ON")
        self.con.executescript(SCHEMA)

    # -- boxes -----------------------------------------------------------
    def add_box(self, box_id: str, freezer: str, shelf: str | None = None,
                n_rows: int = 9, n_cols: int = 9) -> None:
        with self.con:
            self.con.execute("INSERT INTO boxes VALUES (?, ?, ?, ?, ?)",
                             (box_id, freezer, shelf, n_rows, n_cols))

    def free_positions(self, box_id: str) -> list[str]:
        n_rows, n_cols = self.con.execute(
            "SELECT n_rows, n_cols FROM boxes WHERE box_id = ?", (box_id,)).fetchone()
        used = {r[0] for r in self.con.execute(
            "SELECT position FROM samples WHERE box_id = ? AND status = 'available'", (box_id,))}
        allpos = [f"{chr(65 + r)}{c + 1}" for r in range(n_rows) for c in range(n_cols)]
        return [p for p in allpos if p not in used]

    # -- samples ---------------------------------------------------------
    def _next_id(self, sample_type: str) -> str:
        prefix = PREFIX.get(sample_type, "SMP")
        n = self.con.execute("SELECT COUNT(*) FROM samples WHERE sample_id LIKE ?",
                             (f"{prefix}-%",)).fetchone()[0]
        return f"{prefix}-{n + 1:05d}"

    def add_sample(self, name: str, sample_type: str, box_id: str | None = None,
                   position: str | None = None, volume_ul: float | None = None,
                   concentration: str | None = None, parent_id: str | None = None,
                   on_date: str | None = None) -> str:
        """Register a sample; if ``box_id`` is given without ``position`` the first free slot is used."""
        on_date = on_date or date.today().isoformat()
        if box_id and position is None:
            free = self.free_positions(box_id)
            if not free:
                raise ValueError(f"box {box_id} is full")
            position = free[0]
        if box_id and position not in self.free_positions(box_id):
            raise ValueError(f"{box_id}:{position} is occupied or does not exist")
        sid = self._next_id(sample_type)
        with self.con:
            self.con.execute(
                "INSERT INTO samples (sample_id, name, sample_type, parent_id, box_id, position,"
                " volume_ul, concentration, created_on) VALUES (?,?,?,?,?,?,?,?,?)",
                (sid, name, sample_type, parent_id, box_id, position, volume_ul,
                 concentration, on_date))
            self._log(sid, on_date, "created", f"{box_id}:{position}" if box_id else None)
        return sid

    def derive(self, parent_id: str, name: str, sample_type: str, **kw) -> str:
        """Create a child sample (e.g. RNA extracted from a cell pellet)."""
        self._get(parent_id)
        return self.add_sample(name, sample_type, parent_id=parent_id, **kw)

    def aliquot(self, parent_id: str, n: int, volume_ul: float, box_id: str,
                on_date: str | None = None) -> list[str]:
        """Split a sample into ``n`` aliquots and debit the parent's volume."""
        parent = self._get(parent_id)
        need = n * volume_ul
        if parent["volume_ul"] is not None and need > parent["volume_ul"]:
            raise ValueError(f"{parent_id} has {parent['volume_ul']} µL, {need} µL requested")
        ids = [self.add_sample(f"{parent['name']} aliquot {i + 1}", parent["sample_type"],
                               box_id=box_id, volume_ul=volume_ul,
                               concentration=parent["concentration"], parent_id=parent_id,
                               on_date=on_date)
               for i in range(n)]
        self.use(parent_id, need, on_date=on_date, note=f"aliquoted into {n}")
        return ids

    def use(self, sample_id: str, volume_ul: float, on_date: str | None = None,
            note: str | None = None) -> float:
        """Withdraw volume; marks the tube used up at zero. Returns remaining volume."""
        on_date = on_date or date.today().isoformat()
        s = self._get(sample_id)
        if s["status"] != "available":
            raise ValueError(f"{sample_id} is {s['status']}")
        if s["volume_ul"] is None:
            raise ValueError(f"{sample_id} has no recorded volume")
        if volume_ul > s["volume_ul"]:
            raise ValueError(f"{sample_id} has {s['volume_ul']} µL, {volume_ul} µL requested")
        left = round(s["volume_ul"] - volume_ul, 6)
        status = "used_up" if left == 0 else "available"
        with self.con:
            self.con.execute("UPDATE samples SET volume_ul = ?, status = ? WHERE sample_id = ?",
                             (left, status, sample_id))
            self._log(sample_id, on_date, "used", f"{volume_ul} µL; {note or ''}".strip("; "))
            if status == "used_up" and s["box_id"]:
                # free the slot; the last location stays in the event log
                self.con.execute("UPDATE samples SET box_id = NULL, position = NULL "
                                 "WHERE sample_id = ?", (sample_id,))
                self._log(sample_id, on_date, "removed from box", f"{s['box_id']}:{s['position']}")
        return left

    def thaw(self, sample_id: str, on_date: str | None = None) -> int:
        on_date = on_date or date.today().isoformat()
        self._get(sample_id)
        with self.con:
            self.con.execute("UPDATE samples SET freeze_thaws = freeze_thaws + 1 WHERE sample_id = ?",
                             (sample_id,))
            self._log(sample_id, on_date, "freeze-thaw", None)
        return self._get(sample_id)["freeze_thaws"]

    def lineage(self, sample_id: str) -> list[str]:
        """IDs from the root sample down to ``sample_id``."""
        chain = []
        cur = sample_id
        while cur:
            chain.append(cur)
            cur = self._get(cur)["parent_id"]
        return chain[::-1]

    def history(self, sample_id: str) -> pd.DataFrame:
        return pd.read_sql("SELECT on_date, action, detail FROM events WHERE sample_id = ? "
                           "ORDER BY event_id", self.con, params=(sample_id,))

    def inventory(self, include_inactive: bool = False) -> pd.DataFrame:
        q = ("SELECT s.*, b.freezer, b.shelf FROM samples s LEFT JOIN boxes b USING (box_id)")
        if not include_inactive:
            q += " WHERE s.status = 'available'"
        return pd.read_sql(q + " ORDER BY s.sample_id", self.con)

    def flag(self, max_thaws: int = 3, min_volume_ul: float = 5.0) -> pd.DataFrame:
        """Samples that should be checked before use: many thaws or low volume."""
        inv = self.inventory()
        reason = pd.Series("", index=inv.index)
        reason[inv["freeze_thaws"] > max_thaws] += f">{max_thaws} freeze-thaws; "
        low = inv["volume_ul"].notna() & (inv["volume_ul"] < min_volume_ul)
        reason[low] += f"<{min_volume_ul} µL left; "
        out = inv.assign(reason=reason.str.rstrip("; "))
        return out[out["reason"] != ""][["sample_id", "name", "box_id", "position",
                                         "volume_ul", "freeze_thaws", "reason"]]

    def export_csv(self, path: str | Path) -> Path:
        """Flat CSV with one row per available sample, for bulk import into an ELN/LIMS."""
        inv = self.inventory()
        inv["location"] = inv["freezer"].fillna("") + " / " + inv["box_id"].fillna("") + \
            " / " + inv["position"].fillna("")
        cols = ["sample_id", "name", "sample_type", "parent_id", "location", "volume_ul",
                "concentration", "created_on", "freeze_thaws"]
        path = Path(path)
        inv[cols].to_csv(path, index=False)
        return path

    # -- internals -------------------------------------------------------
    def _get(self, sample_id: str) -> dict:
        cur = self.con.execute("SELECT * FROM samples WHERE sample_id = ?", (sample_id,))
        row = cur.fetchone()
        if row is None:
            raise KeyError(f"unknown sample {sample_id}")
        return dict(zip([d[0] for d in cur.description], row))

    def _log(self, sample_id: str, on_date: str, action: str, detail: str | None) -> None:
        self.con.execute("INSERT INTO events (sample_id, on_date, action, detail) VALUES (?,?,?,?)",
                         (sample_id, on_date, action, detail))
