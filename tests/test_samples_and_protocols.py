from pathlib import Path

import pandas as pd
import pytest

from wetlab.protocols import Protocol, Reagent, eln_entry, master_mix_table
from wetlab.samples import Registry

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def reg():
    r = Registry()
    r.add_box("B1", "-80 A", n_rows=2, n_cols=2)
    return r


def test_ids_are_typed_and_sequential(reg):
    assert reg.add_sample("x", "rna", box_id="B1") == "RNA-00001"
    assert reg.add_sample("y", "rna", box_id="B1") == "RNA-00002"
    assert reg.add_sample("z", "dna") == "DNA-00001"


def test_box_positions_fill_and_refuse_when_full(reg):
    for i in range(4):
        reg.add_sample(f"s{i}", "rna", box_id="B1")
    assert set(reg.inventory()["position"]) == {"A1", "A2", "B1", "B2"}
    with pytest.raises(ValueError, match="full"):
        reg.add_sample("extra", "rna", box_id="B1")


def test_cannot_double_book_a_position(reg):
    reg.add_sample("a", "rna", box_id="B1", position="A1")
    with pytest.raises(ValueError, match="occupied"):
        reg.add_sample("b", "rna", box_id="B1", position="A1")


def test_use_debits_volume_and_marks_used_up(reg):
    sid = reg.add_sample("a", "rna", box_id="B1", volume_ul=10)
    assert reg.use(sid, 4) == 6
    with pytest.raises(ValueError, match="requested"):
        reg.use(sid, 7)
    assert reg.use(sid, 6) == 0
    assert sid not in reg.inventory()["sample_id"].tolist()
    # used-up tube frees its box position
    assert "A1" in reg.free_positions("B1")
    assert reg.add_sample("b", "rna", box_id="B1", position="A1") == "RNA-00002"
    assert reg.history(sid)["action"].tolist()[-1] == "removed from box"


def test_aliquot_lineage_and_history(reg):
    parent = reg.add_sample("stock", "plasmid", volume_ul=50)
    kids = reg.aliquot(parent, n=3, volume_ul=10, box_id="B1")
    assert len(kids) == 3
    assert reg.lineage(kids[2]) == [parent, kids[2]]
    assert reg._get(parent)["volume_ul"] == 20
    assert reg.history(parent)["action"].tolist() == ["created", "used"]


def test_aliquot_refuses_more_than_available(reg):
    parent = reg.add_sample("stock", "plasmid", volume_ul=15)
    with pytest.raises(ValueError):
        reg.aliquot(parent, n=2, volume_ul=10, box_id="B1")


def test_flags_thaws_and_low_volume(reg):
    a = reg.add_sample("a", "rna", box_id="B1", volume_ul=2)
    b = reg.add_sample("b", "rna", box_id="B1", volume_ul=50)
    for _ in range(4):
        reg.thaw(b)
    flagged = reg.flag().set_index("sample_id")["reason"]
    assert "µL left" in flagged[a]
    assert "freeze-thaws" in flagged[b]


def test_export_csv(reg, tmp_path):
    reg.add_sample("a", "rna", box_id="B1", volume_ul=2)
    df = pd.read_csv(reg.export_csv(tmp_path / "inv.csv"))
    assert df.loc[0, "location"] == "-80 A / B1 / A1"


def test_protocol_file_loads_and_validates():
    p = Protocol.load(ROOT / "protocols" / "rt_qpcr_sybr.json")
    assert p.mix_volume_ul == 15.0
    assert len(p.steps) >= 5


def test_protocol_rejects_wrong_mix_volume():
    p = Protocol("x", "1", ["s"], [Reagent("w", 5.0)], mix_volume_ul=6.0)
    with pytest.raises(ValueError, match="sums to"):
        p.validate()


def test_master_mix_overage():
    p = Protocol("x", "1", ["s"], [Reagent("mm", 10.0), Reagent("w", 5.0)], 15.0)
    t = master_mix_table(p, 20, overage=0.1).set_index("reagent")
    assert t.loc["mm", "total_ul"] == 220.0
    assert t.loc["TOTAL", "total_ul"] == 330.0


def test_eln_entry_contains_key_sections():
    p = Protocol("PCR", "2", ["mix", "run"], [Reagent("mm", 10.0)], 10.0)
    md = eln_entry(p, "Run 1", "2026-01-01", "me",
                   pd.DataFrame({"sample_id": ["DNA-00001"]}), results={"Gel": "band at 500 bp"})
    for part in ["# Run 1", "PCR (v2)", "## Samples", "DNA-00001", "## Master mix",
                 "1. mix", "**Gel:** band at 500 bp"]:
        assert part in md
