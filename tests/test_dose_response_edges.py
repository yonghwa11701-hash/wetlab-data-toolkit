"""Edge cases for 4PL dose-response fitting.

Data are exact model values or use a fixed seed.
"""

import numpy as np
import pandas as pd
import pytest

from wetlab import dose_response as dr

CONC = 100 / 3.0 ** np.arange(10)  # 100 uM top, 3-fold dilutions, ~0.005 uM lowest


def curve(conc, ic50, bottom=0.0, top=100.0, hill=1.0):
    return dr.four_pl(np.log10(conc), bottom, top, np.log10(ic50), hill)


def frame(**compounds):
    """Long table from name=(conc, response) pairs."""
    return pd.concat([
        pd.DataFrame({"compound": name, "conc_uM": conc, "pct_inhibition": resp})
        for name, (conc, resp) in compounds.items()
    ], ignore_index=True)


def fit_rows(**compounds):
    return dr.fit_by_compound(frame(**compounds)).set_index("compound")


COLUMNS = ["compound", "bottom", "top", "hill", "ic50", "ic50_ci_low",
           "ic50_ci_high", "r_squared", "n", "status"]


def assert_ic50_blank(row):
    assert row[["ic50", "ic50_ci_low", "ic50_ci_high"]].isna().all()


# R1: flat curves

def test_flat_curve_is_inactive_without_ic50():
    flat = np.random.default_rng(0).normal(0, 2, len(CONC))
    # The active compound makes sure the ic50 column exists.
    fits = fit_rows(ACTIVE=(CONC, curve(CONC, 1.0)), FLAT=(CONC, flat))
    assert fits.loc["ACTIVE", "status"] == "ok"
    assert fits.loc["FLAT", "status"].startswith("inactive")
    assert pd.isna(fits.loc["FLAT", "ic50"])


def test_flat_curve_with_missing_top_dose_is_inactive():
    # The activity call falls back to the highest dose that has a response.
    flat = np.zeros(len(CONC))
    flat[0] = np.nan
    status = fit_rows(FLAT=(CONC, flat)).loc["FLAT", "status"]
    assert status == f"inactive (<50 % at {CONC[1]:g})"


def test_infinite_concentration_row_does_not_make_compound_inactive():
    conc = np.append(CONC, np.inf)
    resp = np.append(curve(CONC, 1.0), 0.0)
    fits = fit_rows(ACTIVE=(conc, resp))
    assert fits.loc["ACTIVE", "status"] == "ok"
    assert fits.loc["ACTIVE", "ic50"] == pytest.approx(1.0, rel=1e-3)


# R2: missing and invalid points

def test_invalid_points_are_dropped_and_ic50_recovered():
    true_ic50 = 1.0
    conc = np.tile(CONC, 2)
    resp = curve(conc, true_ic50) + np.random.default_rng(1).normal(0, 2, len(conc))
    resp[[3, 12]] = np.nan
    # Wild responses at invalid concentrations would wreck the fit if kept.
    conc = np.append(conc, [0.0, -1.0, np.nan])
    resp = np.append(resp, [500.0, -500.0, 500.0])

    fit = dr.fit_4pl(conc, resp)

    assert fit.n_points == 18
    lo, hi = fit.ic50_ci
    assert lo <= true_ic50 <= hi
    assert hi / lo < 2  # the interval is informative, not just very wide


# R3: too few points after cleaning

@pytest.mark.parametrize("conc,resp", [
    pytest.param([1, 2, 4, 8], [10, 30, np.nan, 90], id="nan-response"),
    pytest.param([0, 1, 2, 4], [0, 10, 50, 90], id="zero-conc"),
    pytest.param([-1, 1, 2, 4], [0, 10, 50, 90], id="negative-conc"),
    pytest.param([0, 1, 1, 2, 2, 4, 4, 8], [0, 10, 12, 50, 52, 90, 91, np.nan],
                 id="replicates-do-not-count-as-distinct"),
])
def test_too_few_distinct_concentrations_after_cleaning_raises(conc, resp):
    assert len(np.unique(conc)) >= 4
    with pytest.raises(ValueError, match="at least 4 distinct concentrations"):
        dr.fit_4pl(conc, resp)


# R4: IC50 outside the tested range

@pytest.mark.parametrize("true_ic50,top", [(150, 150), (200, 200), (1000, 600)])
def test_active_compound_with_ic50_above_range_is_flagged(true_ic50, top):
    resp = curve(CONC, true_ic50, top=top)
    assert resp[0] >= 50  # passes the activity threshold, so it does get fitted
    row = fit_rows(WEAK=(CONC, resp)).loc["WEAK"]
    assert row["status"] == "IC50 outside tested range"
    assert_ic50_blank(row)
    # Clearly above the 100 uM top dose, not just over the edge.
    assert dr.fit_4pl(CONC, resp).ic50 > 1.2 * CONC[0]


def test_ic50_above_range_with_normal_plateau_is_inactive():
    status = fit_rows(WEAK=(CONC, curve(CONC, 300))).loc["WEAK", "status"]
    assert status.startswith("inactive")


def test_shallow_curve_with_ic50_above_range_is_flagged():
    # Top may lie well beyond the highest response, so a true IC50 of 200 uM
    # is not pulled back inside the tested range.
    resp = curve(CONC, 200, top=150, hill=0.3)
    row = fit_rows(WEAK=(CONC, resp)).loc["WEAK"]
    assert row["status"] == "IC50 outside tested range"
    assert_ic50_blank(row)
    assert dr.fit_4pl(CONC, resp).ic50 == pytest.approx(200, rel=0.01)


def test_ic50_below_range_is_flagged():
    resp = curve(CONC, 0.001)
    row = fit_rows(POTENT=(CONC, resp)).loc["POTENT"]
    assert row["status"] == "IC50 outside tested range"
    assert_ic50_blank(row)
    # Clearly below the ~0.005 uM lowest dose, not just under the edge.
    assert dr.fit_4pl(CONC, resp).ic50 < CONC[-1] / 2


def test_ic50_below_range_is_flagged_when_vehicle_row_present():
    # The 0 uM vehicle row is not a tested dose, so it does not lower the range.
    conc = np.append(CONC, 0.0)
    resp = np.append(curve(CONC, 0.001), 0.0)
    row = fit_rows(POTENT=(conc, resp)).loc["POTENT"]
    assert row["status"] == "IC50 outside tested range"
    assert_ic50_blank(row)


# R5: failures are reported, not dropped

def test_failed_fit_keeps_its_row():
    fits = dr.fit_by_compound(frame(
        GOOD=(CONC, curve(CONC, 1.0)),
        SPARSE=([1.0, 10.0], [40.0, 90.0]),
        EMPTY=(CONC, np.full(len(CONC), np.nan)),
    ))
    assert sorted(fits["compound"]) == ["EMPTY", "GOOD", "SPARSE"]
    fits = fits.set_index("compound")
    assert fits.loc["GOOD", "status"] == "ok"
    assert fits.loc["GOOD", "ic50"] == pytest.approx(1.0, rel=1e-3)
    for name in ("SPARSE", "EMPTY"):
        assert fits.loc[name, "status"].startswith(("fit failed", "inactive"))
        assert pd.isna(fits.loc[name, "ic50"])


def test_optimizer_failure_keeps_its_row(monkeypatch):
    real_curve_fit = dr.optimize.curve_fit

    def fail_for_bad(f, x, y, **kwargs):
        if y.max() > 110:  # only BAD has responses this high
            raise RuntimeError("Optimal parameters not found")
        return real_curve_fit(f, x, y, **kwargs)

    monkeypatch.setattr(dr.optimize, "curve_fit", fail_for_bad)
    fits = fit_rows(BAD=(CONC, curve(CONC, 1.0, top=120)), GOOD=(CONC, curve(CONC, 1.0)))
    assert len(fits) == 2
    assert fits.loc["BAD", "status"] == "fit failed: Optimal parameters not found"
    assert fits.loc["GOOD", "status"] == "ok"


# R6: Hill slope bound

def test_near_step_curve_respects_hill_bound():
    fit = dr.fit_4pl(CONC, curve(CONC, 2.0, hill=50))
    assert 4.9 < fit.hill <= 5.0  # the bound is reached but not exceeded
    # The step lies between the tested doses 1.23 and 3.70 uM.
    assert CONC[4] < fit.ic50 < CONC[3]


# R1/R2 (fix 1): the activity call and range use only the points the fit uses

@pytest.mark.parametrize("missing", [0, len(CONC) - 1], ids=["top-dose", "lowest-dose"])
def test_nan_at_extreme_dose_shrinks_tested_range(missing):
    # IC50 0.01 uM lies inside 0.005-100 uM but outside the doses that have a
    # response once the lowest one is missing (0.015-100 uM).
    resp = curve(CONC, 0.01)
    resp[missing] = np.nan
    expected = "ok" if missing == 0 else "IC50 outside tested range"
    assert fit_rows(C=(CONC, resp)).loc["C", "status"] == expected


def test_negative_concentration_row_does_not_change_range():
    conc = np.append(CONC, -1.0)
    resp = np.append(curve(CONC, 0.001), 0.0)
    assert fit_rows(C=(conc, resp)).loc["C", "status"] == "IC50 outside tested range"


# Fix 2: a CI that cannot be estimated is not ok

def test_four_points_ci_not_estimable():
    conc = np.array([1.0, 10.0, 100.0, 1000.0])
    resp = curve(conc, 50.0)
    fit = dr.fit_4pl(conc, resp)
    assert np.isnan(fit.ic50_ci).all() and not fit.ci_estimable
    row = fit_rows(C=(conc, resp)).loc["C"]
    assert row["status"] == "CI not estimable"
    assert_ic50_blank(row)
    assert row["n"] == 4


def test_five_points_ci_is_estimable():
    conc = np.array([0.1, 1.0, 10.0, 100.0, 1000.0])
    resp = curve(conc, 5.0) + np.array([1.0, -1.0, 1.0, -1.0, 1.0])
    assert fit_rows(C=(conc, resp)).loc["C", "status"] == "ok"


# Fix 3: fixed output columns

def test_all_inactive_keeps_all_columns():
    fits = dr.fit_by_compound(frame(A=(CONC, np.zeros(len(CONC))),
                                    B=(CONC, np.full(len(CONC), 10.0))))
    assert list(fits.columns) == COLUMNS
    assert fits["ic50"].isna().all()


def test_empty_input_keeps_all_columns():
    empty = pd.DataFrame({"compound": [], "conc_uM": [], "pct_inhibition": []})
    fits = dr.fit_by_compound(empty)
    assert list(fits.columns) == COLUMNS
    assert len(fits) == 0


def test_columns_are_fixed_when_fits_succeed():
    assert list(dr.fit_by_compound(frame(A=(CONC, curve(CONC, 1.0)))).columns) == COLUMNS


# Fix 5: flat, high response is not ok

@pytest.mark.parametrize("seed", [None, 2])
def test_flat_high_response_has_no_ic50(seed):
    resp = np.full(len(CONC), 90.0)
    if seed is not None:
        resp = resp + np.random.default_rng(seed).normal(0, 2, len(CONC))
    row = fit_rows(FLAT=(np.tile(CONC, 1), resp)).loc["FLAT"]
    assert row["status"] == "no dose-response across tested range"
    assert_ic50_blank(row)


def test_falling_curve_that_passes_activity_check_is_not_ok():
    # 100 % at low doses falling to 60 % at the top dose (e.g. a hook effect).
    resp = 100 - curve(CONC, 3.0, top=40)
    assert resp[0] >= 50
    row = fit_rows(HOOK=(CONC, resp)).loc["HOOK"]
    assert row["status"] == "no dose-response across tested range"


def test_shallow_and_partial_genuine_curves_stay_ok():
    # The flat-curve rule must not reject real curves: a shallow full curve
    # and a partial one (plateau 60 %) both rise far more than 10 points.
    fits = fit_rows(SHALLOW=(CONC, curve(CONC, 1.0, hill=0.5)),
                    PARTIAL=(CONC, curve(CONC, 1.0, top=60)))
    assert (fits["status"] == "ok").all()
    assert fits["ic50"].to_numpy() == pytest.approx([1.0, 1.0], rel=1e-3)


# Fix 6: very wide but finite CI does not overflow

def test_wide_finite_ci_does_not_overflow():
    fit = dr.FitResult(bottom=0, top=100, log_ic50=0.0, hill=1.0,
                       log_ic50_ci=(-500.0, 500.0), r_squared=0.9, n_points=10)
    assert fit.ic50_ci == (0.0, float("inf"))
    assert not fit.ci_estimable
    assert fit.as_row()["ic50_ci_high"] == float("inf")


def test_huge_standard_error_is_reported_not_raised(monkeypatch):
    real_curve_fit = dr.optimize.curve_fit

    def huge_cov(f, x, y, **kwargs):
        params, cov = real_curve_fit(f, x, y, **kwargs)
        cov = cov.copy()
        cov[2, 2] = 1e8  # se 1e4 on log10 IC50: finite, but 10**(t*se) overflows
        return params, cov

    monkeypatch.setattr(dr.optimize, "curve_fit", huge_cov)
    row = fit_rows(WIDE=(CONC, curve(CONC, 1.0))).loc["WIDE"]
    assert row["status"] == "CI not estimable"
    assert_ic50_blank(row)


# An IC50 whose CI leaves the tested range is not ok

def test_noisy_ic50_above_range_is_not_ok():
    # True IC50 200 uM, but noise puts the fitted value inside the range.
    conc = np.tile(CONC, 2)
    resp = curve(conc, 200, top=180) + np.random.default_rng(0).normal(0, 3, len(conc))
    fit = dr.fit_4pl(conc, resp)
    assert fit.ic50 < CONC[0] < fit.ic50_ci[1]
    row = fit_rows(WEAK=(conc, resp)).loc["WEAK"]
    assert row["status"] == "IC50 CI extends outside tested range"
    assert_ic50_blank(row)


@pytest.mark.parametrize("ci,expected", [
    ((0.1, 10.0), "ok"),
    ((CONC[-1] / 2, 10.0), "IC50 CI extends outside tested range"),
    ((0.1, CONC[0] * 2), "IC50 CI extends outside tested range"),
], ids=["inside", "below", "above"])
def test_ci_is_checked_against_both_ends_of_range(monkeypatch, ci, expected):
    fit = dr.FitResult(bottom=0, top=100, log_ic50=0.0, hill=1.0,
                       log_ic50_ci=tuple(np.log10(ci)), r_squared=0.99, n_points=10)
    monkeypatch.setattr(dr, "fit_4pl", lambda conc, resp: fit)
    assert fit_rows(C=(CONC, curve(CONC, 1.0))).loc["C", "status"] == expected
