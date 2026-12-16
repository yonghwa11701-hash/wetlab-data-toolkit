"""Four-parameter logistic (4PL) dose-response fitting.

This is the same model as GraphPad Prism's "log(inhibitor) vs. response --
Variable slope (four parameters)". Fits are done on log10 concentration
so the IC50 confidence interval is symmetric on the log scale, as in Prism.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import optimize, stats


def four_pl(log_x: np.ndarray, bottom: float, top: float, log_ic50: float, hill: float) -> np.ndarray:
    """Y = Bottom + (Top - Bottom) / (1 + 10^((LogIC50 - X) * HillSlope)).

    >>> float(four_pl(np.array([0.0]), 0, 100, 0.0, 1.0)[0])
    50.0
    """
    return bottom + (top - bottom) / (1 + 10 ** ((log_ic50 - log_x) * hill))


@dataclass(frozen=True)
class FitResult:
    bottom: float
    top: float
    log_ic50: float
    hill: float
    log_ic50_ci: tuple[float, float]
    r_squared: float
    n_points: int

    @property
    def ic50(self) -> float:
        return float(10 ** self.log_ic50)

    @property
    def ic50_ci(self) -> tuple[float, float]:
        return (float(10 ** self.log_ic50_ci[0]), float(10 ** self.log_ic50_ci[1]))

    def as_row(self) -> dict:
        return {
            "bottom": self.bottom,
            "top": self.top,
            "hill": self.hill,
            "ic50": self.ic50,
            "ic50_ci_low": self.ic50_ci[0],
            "ic50_ci_high": self.ic50_ci[1],
            "r_squared": self.r_squared,
            "n": self.n_points,
        }


# How far (in multiples of the observed response span) Bottom and Top may sit
# beyond the observed data. A cap of 1x pulled the IC50 of curves that do not
# reach their plateau back towards the tested range; 3x lets those fits recover.
PLATEAU_SPAN_LIMIT = 3.0


def _valid_points(conc, response) -> tuple[np.ndarray, np.ndarray]:
    """Points a fit can use: finite response at a finite concentration > 0."""
    conc = np.asarray(conc, float)
    y = np.asarray(response, float)
    keep = np.isfinite(conc) & np.isfinite(y) & (conc > 0)
    return conc[keep], y[keep]


def fit_4pl(conc: np.ndarray, response: np.ndarray) -> FitResult:
    """Fit a 4PL curve. ``conc`` must be > 0 (same units the IC50 is reported in)."""
    conc, y = _valid_points(conc, response)
    if len(np.unique(conc)) < 4:
        raise ValueError("need at least 4 distinct concentrations to fit 4 parameters")

    log_x = np.log10(conc)
    span = max(y.max() - y.min(), 1.0)
    p0 = [y.min(), y.max(), np.median(log_x), 1.0]
    # Keep the Hill slope and IC50 in a physically sensible range (as Prism's
    # default constraints do in practice) so flat data cannot produce a slope of 50.
    margin = PLATEAU_SPAN_LIMIT * span
    lower = [y.min() - margin, y.min() - margin, log_x.min() - 3, 0.1]
    upper = [y.max() + margin, y.max() + margin, log_x.max() + 3, 5.0]
    params, cov = optimize.curve_fit(four_pl, log_x, y, p0=p0, bounds=(lower, upper),
                                     maxfev=20000)

    resid = y - four_pl(log_x, *params)
    ss_res = float(np.sum(resid**2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    dof = max(len(y) - 4, 1)
    se = float(np.sqrt(np.diag(cov))[2])
    t = stats.t.ppf(0.975, dof)
    bottom, top, log_ic50, hill = (float(p) for p in params)
    return FitResult(
        bottom=bottom,
        top=top,
        log_ic50=log_ic50,
        hill=hill,
        log_ic50_ci=(log_ic50 - t * se, log_ic50 + t * se),
        r_squared=1 - ss_res / ss_tot if ss_tot > 0 else float("nan"),
        n_points=len(y),
    )


def fit_by_compound(df: pd.DataFrame, compound_col: str = "compound",
                    conc_col: str = "conc_uM", response_col: str = "pct_inhibition",
                    active_threshold: float = 50.0) -> pd.DataFrame:
    """Fit one curve per compound; failed fits are reported, not dropped.

    A compound whose mean response at the top concentration is below
    ``active_threshold`` is called inactive and gets no IC50, and an IC50
    outside the tested range is flagged rather than reported as a number.
    The top concentration and the tested range use only the points the fit
    can use, so a missing top-dose response, a 0 uM vehicle row or an infinite
    concentration does not change the call.
    """
    rows = []
    for name, sub in df.groupby(compound_col):
        conc, resp = _valid_points(sub[conc_col], sub[response_col])
        if len(conc):
            top_conc = conc.max()
            top_resp = resp[conc == top_conc].mean()
            if top_resp < active_threshold:
                rows.append({compound_col: name,
                             "status": f"inactive (<{active_threshold:g} % at {top_conc:g})"})
                continue
        try:
            fit = fit_4pl(conc, resp)
            row = fit.as_row()
            in_range = conc.min() <= fit.ic50 <= top_conc
            row["status"] = "ok" if in_range else "IC50 outside tested range"
        except (RuntimeError, ValueError) as exc:
            row = {"status": f"fit failed: {exc}"}
        row[compound_col] = name
        rows.append(row)
    out = pd.DataFrame(rows)
    return out[[compound_col] + [c for c in out.columns if c != compound_col]]


def to_prism_xy(df: pd.DataFrame, compound_col: str = "compound",
                conc_col: str = "conc_uM", response_col: str = "pct_inhibition") -> pd.DataFrame:
    """Reshape replicates into a Prism XY table: X = log10(conc), one Y column per replicate.

    Paste the result into a Prism XY data table with "Enter N replicate values
    in side-by-side subcolumns".
    """
    d = df.copy()
    d["rep"] = d.groupby([compound_col, conc_col]).cumcount() + 1
    wide = d.pivot_table(index=conc_col, columns=[compound_col, "rep"], values=response_col)
    wide.index = np.log10(wide.index)
    wide.index.name = "log10_conc"
    wide.columns = [f"{c}_rep{r}" for c, r in wide.columns]
    return wide.sort_index()
