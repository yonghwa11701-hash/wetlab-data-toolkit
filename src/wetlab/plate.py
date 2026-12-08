"""Read microplate reader exports and run assay quality control.

Most plate readers (BMG, Tecan, BioTek, Molecular Devices) can export a
plate as a grid: one row per plate row (A, B, C ...) and one column per
plate column (1, 2, 3 ...). This module reads that grid, joins it to a
plate map that says what is in each well, and computes standard assay
quality metrics.
"""

from __future__ import annotations

import string
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

PLATE_SHAPES = {96: (8, 12), 384: (16, 24)}


def well_names(n_wells: int = 96) -> list[str]:
    """Return well names in row-major order.

    >>> well_names(96)[:3], well_names(96)[-1]
    (['A1', 'A2', 'A3'], 'H12')
    """
    if n_wells not in PLATE_SHAPES:
        raise ValueError(f"unsupported plate size {n_wells}; use 96 or 384")
    n_rows, n_cols = PLATE_SHAPES[n_wells]
    rows = string.ascii_uppercase[:n_rows]
    return [f"{r}{c}" for r in rows for c in range(1, n_cols + 1)]


def read_grid(path: str | Path) -> pd.DataFrame:
    """Read a grid-layout plate export into long format (well, value).

    The file is a CSV whose first column holds row letters and whose
    header holds column numbers. Lines before the grid (instrument
    metadata) are skipped by looking for the header row that starts
    with an empty cell or "<>" followed by "1".
    """
    lines = Path(path).read_text().splitlines()
    start = None
    for i, line in enumerate(lines):
        cells = [c.strip() for c in line.split(",")]
        if len(cells) > 2 and cells[0] in ("", "<>") and cells[1] == "1":
            start = i
            break
    if start is None:
        raise ValueError(f"no plate grid header found in {path}")

    grid = pd.read_csv(path, skiprows=start, index_col=0)
    grid = grid.dropna(how="all")
    grid.index = grid.index.astype(str).str.strip()
    grid.columns = [str(c).strip() for c in grid.columns]
    n_wells = grid.shape[0] * grid.shape[1]
    if n_wells not in PLATE_SHAPES:
        raise ValueError(f"grid is {grid.shape}, not a 96- or 384-well plate")

    long = grid.stack().reset_index()
    long.columns = ["row", "col", "value"]
    long["well"] = long["row"] + long["col"]
    long["value"] = pd.to_numeric(long["value"], errors="coerce")
    return long[["well", "value"]]


def annotate(readings: pd.DataFrame, plate_map: pd.DataFrame) -> pd.DataFrame:
    """Join readings to a plate map on the ``well`` column.

    Raises if any reading has no plate-map entry, so a typo in the map
    cannot silently drop wells from the analysis.
    """
    merged = readings.merge(plate_map, on="well", how="left", validate="one_to_one")
    missing = merged[merged["role"].isna()]["well"].tolist()
    if missing:
        raise ValueError(f"wells missing from plate map: {missing[:10]}")
    return merged


@dataclass(frozen=True)
class PlateQC:
    z_prime: float
    signal_to_background: float  # high-control mean / low-control mean, whichever is higher
    cv_pos: float
    cv_neg: float
    n_pos: int
    n_neg: int

    @property
    def passes(self) -> bool:
        """Z' >= 0.5 is the usual bar for a robust screening assay."""
        return self.z_prime >= 0.5


def z_prime(pos: np.ndarray, neg: np.ndarray) -> float:
    """Z'-factor (Zhang, Chung & Oldenburg 1999, doi:10.1177/108705719900400206).

    Z' = 1 - 3 (sd_pos + sd_neg) / |mean_pos - mean_neg|

    >>> round(z_prime(np.array([100., 102, 98]), np.array([10., 11, 9])), 3)
    0.9
    """
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) < 2 or len(neg) < 2:
        raise ValueError("need at least 2 positive and 2 negative control wells")
    window = abs(pos.mean() - neg.mean())
    if window == 0:
        return float("-inf")
    return float(1 - 3 * (pos.std(ddof=1) + neg.std(ddof=1)) / window)


def cv_percent(x: np.ndarray) -> float:
    x = np.asarray(x, float)
    return float(100 * x.std(ddof=1) / x.mean())


def plate_qc(df: pd.DataFrame, pos_role: str = "pos", neg_role: str = "neg") -> PlateQC:
    """Compute QC metrics from an annotated plate (needs ``role`` and ``value``)."""
    pos = df.loc[df["role"] == pos_role, "value"].dropna().to_numpy()
    neg = df.loc[df["role"] == neg_role, "value"].dropna().to_numpy()
    return PlateQC(
        z_prime=z_prime(pos, neg),
        signal_to_background=float(max(pos.mean(), neg.mean()) / min(pos.mean(), neg.mean())),
        cv_pos=cv_percent(pos),
        cv_neg=cv_percent(neg),
        n_pos=len(pos),
        n_neg=len(neg),
    )


def normalise_percent_inhibition(
    df: pd.DataFrame, pos_role: str = "pos", neg_role: str = "neg"
) -> pd.Series:
    """Percent inhibition relative to on-plate controls.

    ``neg`` = uninhibited signal (0 %), ``pos`` = fully inhibited (100 %).
    """
    hi = df.loc[df["role"] == neg_role, "value"].mean()
    lo = df.loc[df["role"] == pos_role, "value"].mean()
    return 100 * (hi - df["value"]) / (hi - lo)


def edge_effect(df: pd.DataFrame, role: str = "neg") -> float:
    """Ratio of mean edge-well to mean interior-well signal for one role.

    Values far from 1 suggest evaporation or temperature gradients.
    """
    sub = df[df["role"] == role].copy()
    rows = sub["well"].str[0]
    cols = sub["well"].str[1:].astype(int)
    last_row = rows.max()
    last_col = cols.max() if len(cols) else 0
    n_wells = len(df)
    if n_wells in PLATE_SHAPES:
        last_row = string.ascii_uppercase[PLATE_SHAPES[n_wells][0] - 1]
        last_col = PLATE_SHAPES[n_wells][1]
    is_edge = (rows == "A") | (rows == last_row) | (cols == 1) | (cols == last_col)
    if is_edge.sum() == 0 or (~is_edge).sum() == 0:
        return float("nan")
    return float(sub.loc[is_edge, "value"].mean() / sub.loc[~is_edge, "value"].mean())
