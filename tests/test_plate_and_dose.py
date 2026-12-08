from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from wetlab import dose_response as dr
from wetlab import plate

DATA = Path(__file__).resolve().parents[1] / "data"


def test_read_grid_skips_metadata_and_returns_96_wells():
    r = plate.read_grid(DATA / "example_plate_export.csv")
    assert len(r) == 96
    assert r["well"].tolist() == plate.well_names(96)
    assert r["value"].notna().all()


def test_annotate_rejects_incomplete_plate_map():
    r = plate.read_grid(DATA / "example_plate_export.csv")
    pmap = pd.read_csv(DATA / "plate_map.csv").iloc[:-1]
    with pytest.raises(ValueError, match="missing from plate map"):
        plate.annotate(r, pmap)


def test_z_prime_known_values():
    # perfectly separated, no noise -> Z' = 1
    assert plate.z_prime(np.array([10.0, 10.0]), np.array([0.0, 0.0])) == 1.0
    # overlapping controls -> Z' < 0
    assert plate.z_prime(np.array([1.0, 5.0, 9.0]), np.array([2.0, 4.0, 8.0])) < 0


def test_example_plate_passes_qc():
    df = plate.annotate(plate.read_grid(DATA / "example_plate_export.csv"),
                        pd.read_csv(DATA / "plate_map.csv"))
    qc = plate.plate_qc(df)
    assert qc.passes and qc.n_pos == 8 and qc.n_neg == 8
    assert qc.signal_to_background > 1


def test_percent_inhibition_controls_map_to_0_and_100():
    df = pd.DataFrame({"role": ["neg", "neg", "pos", "pos", "sample"],
                       "value": [100.0, 100.0, 0.0, 0.0, 25.0]})
    pct = plate.normalise_percent_inhibition(df)
    assert pct.tolist() == [0.0, 0.0, 100.0, 100.0, 75.0]


@pytest.mark.parametrize("ic50,hill", [(0.01, 1.0), (1.0, 0.7), (10.0, 2.0)])
def test_fit_recovers_known_ic50(ic50, hill):
    conc = 100 / 3 ** np.arange(10)
    y = dr.four_pl(np.log10(conc), 0, 100, np.log10(ic50), hill)
    fit = dr.fit_4pl(np.tile(conc, 2), np.tile(y, 2))
    assert fit.ic50 == pytest.approx(ic50, rel=1e-3)
    assert fit.hill == pytest.approx(hill, rel=1e-3)
    assert fit.r_squared > 0.999


def test_fit_needs_four_concentrations():
    with pytest.raises(ValueError):
        dr.fit_4pl([1, 2, 3], [10, 50, 90])


def test_example_screen_matches_simulation_truth():
    df = plate.annotate(plate.read_grid(DATA / "example_plate_export.csv"),
                        pd.read_csv(DATA / "plate_map.csv"))
    df["pct_inhibition"] = plate.normalise_percent_inhibition(df)
    fits = dr.fit_by_compound(df[df["role"] == "sample"]).set_index("compound")
    truth = {"CMP-001": 0.05, "CMP-002": 0.8, "CMP-003": 6.0}
    for cmp, true_ic50 in truth.items():
        lo, hi = fits.loc[cmp, ["ic50_ci_low", "ic50_ci_high"]]
        assert lo <= true_ic50 <= hi, cmp
    assert fits.loc["CMP-004", "status"].startswith("inactive")


def test_prism_table_shape():
    df = pd.DataFrame({"compound": ["A"] * 8, "conc_uM": [1, 1, 2, 2, 4, 4, 8, 8],
                       "pct_inhibition": range(8)})
    t = dr.to_prism_xy(df)
    assert list(t.columns) == ["A_rep1", "A_rep2"]
    assert t.index[0] == pytest.approx(0.0)
