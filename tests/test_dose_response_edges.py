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
    fit = fit_rows(WEAK=(CONC, resp)).loc["WEAK"]
    assert fit["status"] == "IC50 outside tested range"
    # Clearly above the 100 uM top dose, not just over the edge.
    assert fit["ic50"] > 1.2 * CONC[0]


def test_ic50_above_range_with_normal_plateau_is_inactive():
    status = fit_rows(WEAK=(CONC, curve(CONC, 300))).loc["WEAK", "status"]
    assert status.startswith("inactive")


def test_shallow_curve_with_ic50_above_range_is_flagged():
    # Top may lie well beyond the highest response, so a true IC50 of 200 uM
    # is not pulled back inside the tested range.
    fit = fit_rows(WEAK=(CONC, curve(CONC, 200, top=150, hill=0.3))).loc["WEAK"]
    assert fit["status"] == "IC50 outside tested range"
    assert fit["ic50"] == pytest.approx(200, rel=0.01)


def test_ic50_below_range_is_flagged():
    fit = fit_rows(POTENT=(CONC, curve(CONC, 0.001))).loc["POTENT"]
    assert fit["status"] == "IC50 outside tested range"
    # Clearly below the ~0.005 uM lowest dose, not just under the edge.
    assert fit["ic50"] < CONC[-1] / 2


def test_ic50_below_range_is_flagged_when_vehicle_row_present():
    # The 0 uM vehicle row is not a tested dose, so it does not lower the range.
    conc = np.append(CONC, 0.0)
    resp = np.append(curve(CONC, 0.001), 0.0)
    status = fit_rows(POTENT=(conc, resp)).loc["POTENT", "status"]
    assert status == "IC50 outside tested range"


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
