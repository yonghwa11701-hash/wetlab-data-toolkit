"""Four-parameter logistic (4PL) dose-response fitting.

This is the same model as GraphPad Prism's "log(inhibitor) vs. response --
Variable slope (four parameters)". Fits are done on log10 concentration
so the IC50 confidence interval is symmetric on the log scale, as in Prism.
"""

from __future__ import annotations

import warnings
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
        return _pow10(self.log_ic50)

    @property
    def ic50_ci(self) -> tuple[float, float]:
        """95 % CI of the IC50; (nan, nan) if it cannot be estimated.

        A very wide interval gives (0.0, inf) rather than raising OverflowError.
        """
        return (_pow10(self.log_ic50_ci[0]), _pow10(self.log_ic50_ci[1]))

    @property
    def ci_estimable(self) -> bool:
        """True if the IC50 CI is a finite interval above 0."""
        lo, hi = self.ic50_ci
        return bool(np.isfinite(lo) and np.isfinite(hi) and lo > 0)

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


def _pow10(x: float) -> float:
    """10 ** x as a float: inf/0.0 on overflow/underflow instead of OverflowError."""
    with np.errstate(over="ignore", under="ignore"):
        return float(np.power(10.0, x))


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
    with warnings.catch_warnings():
        # An inestimable covariance is handled below (CI = nan), not warned about.
        warnings.simplefilter("ignore", optimize.OptimizeWarning)
        params, cov = optimize.curve_fit(four_pl, log_x, y, p0=p0, bounds=(lower, upper),
                                         maxfev=20000)

    resid = y - four_pl(log_x, *params)
    ss_res = float(np.sum(resid**2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    bottom, top, log_ic50, hill = (float(p) for p in params)
    # With 4 points there are no residual degrees of freedom, and curve_fit
    # returns an infinite covariance when it cannot estimate one: in both
    # cases the CI is not estimable and is reported as (nan, nan).
    dof = len(y) - 4
    var = float(cov[2, 2])
    if dof >= 1 and np.isfinite(var) and var >= 0:
        half = float(stats.t.ppf(0.975, dof)) * float(np.sqrt(var))
        log_ic50_ci = (log_ic50 - half, log_ic50 + half)
    else:
        log_ic50_ci = (float("nan"), float("nan"))
    return FitResult(
        bottom=bottom,
        top=top,
        log_ic50=log_ic50,
        hill=hill,
        log_ic50_ci=log_ic50_ci,
        r_squared=1 - ss_res / ss_tot if ss_tot > 0 else float("nan"),
        n_points=len(y),
    )


def fit_by_compound(df: pd.DataFrame, compound_col: str = "compound",
                    conc_col: str = "conc_uM", response_col: str = "pct_inhibition",
                    active_threshold: float = 50.0, min_effect: float = 10.0) -> pd.DataFrame:
    """Fit one curve per compound; failed fits are reported, not dropped.

    Every compound gets one row, and the columns are always the same, even
    for an empty input. ``status`` is one of, checked in this order:

    - ``inactive (...)``: mean response at the top concentration is below
      ``active_threshold``; not fitted.
    - ``fit failed: ...``: too few points, or the optimiser failed.
    - ``no dose-response across tested range``: the fitted curve rises by
      less than ``min_effect`` response units (percentage points for %
      inhibition) from the lowest to the highest tested concentration, so the
      data are flat (or falling) and the IC50 is not identifiable. A curve that
      is high at every dose, for example, passes the activity check but lands
      here.
    - ``IC50 outside tested range``: the fitted IC50 lies outside the
      lowest-to-highest tested concentration.
    - ``CI not estimable``: the 95 % CI of the IC50 is not a finite interval
      (for example with only 4 points, or a near-singular fit).
    - ``IC50 CI extends outside tested range``: the fitted IC50 is inside the
      tested range but its 95 % CI is not, so the data do not rule out an IC50
      beyond the tested concentrations.
    - ``ok``.

    ``ic50``, ``ic50_ci_low`` and ``ic50_ci_high`` are filled only when the
    status is ``ok``; for other fitted compounds they are NaN and ``bottom``,
    ``top``, ``hill``, ``r_squared`` and ``n`` are kept for diagnosis.

    The top concentration and the tested range use only the points the fit
    can use, so a missing top-dose response, a 0 uM vehicle row or an infinite
    concentration does not change the call.
    """
    columns = [compound_col, "bottom", "top", "hill", "ic50", "ic50_ci_low",
               "ic50_ci_high", "r_squared", "n", "status"]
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
        except (RuntimeError, ValueError) as exc:
            rows.append({compound_col: name, "status": f"fit failed: {exc}"})
            continue
        row = fit.as_row()
        low_conc = conc.min()
        rise = np.diff(four_pl(np.log10([low_conc, top_conc]),
                               fit.bottom, fit.top, fit.log_ic50, fit.hill))[0]
        if not rise >= min_effect:
            row["status"] = "no dose-response across tested range"
        elif not low_conc <= fit.ic50 <= top_conc:
            row["status"] = "IC50 outside tested range"
        elif not fit.ci_estimable:
            row["status"] = "CI not estimable"
        elif fit.ic50_ci[0] < low_conc or fit.ic50_ci[1] > top_conc:
            row["status"] = "IC50 CI extends outside tested range"
        else:
            row["status"] = "ok"
        if row["status"] != "ok":
            row.update(ic50=np.nan, ic50_ci_low=np.nan, ic50_ci_high=np.nan)
        row[compound_col] = name
        rows.append(row)
    return pd.DataFrame(rows, columns=columns)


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
