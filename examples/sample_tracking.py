"""Walk-through: cell pellets -> RNA -> cDNA -> qPCR, tracked in the registry,
then a Markdown ELN entry for the qPCR run. All samples are fictional."""

from pathlib import Path

import pandas as pd

from wetlab.protocols import Protocol, eln_entry, master_mix_table
from wetlab.samples import Registry

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"


def main() -> None:
    OUT.mkdir(exist_ok=True)
    db = OUT / "registry.sqlite"
    db.unlink(missing_ok=True)
    reg = Registry(db)
    reg.add_box("BOX-RNA-01", freezer="-80 °C Freezer 2", shelf="3")
    reg.add_box("BOX-CDNA-01", freezer="-20 °C Freezer 1", shelf="1")

    cdna_ids = []
    for cond in ["control rep1", "control rep2", "dex rep1", "dex rep2"]:
        pellet = reg.add_sample(f"HEK293 {cond} pellet", "cell_pellet", on_date="2026-12-01")
        rna = reg.derive(pellet, f"HEK293 {cond} RNA", "rna", box_id="BOX-RNA-01",
                         volume_ul=40, concentration="180 ng/µL", on_date="2026-12-01")
        reg.use(rna, 5.5, on_date="2026-12-02", note="1 µg into RT")
        cdna = reg.derive(rna, f"HEK293 {cond} cDNA", "cdna", box_id="BOX-CDNA-01",
                          volume_ul=20, concentration="50 ng/µL eq.", on_date="2026-12-02")
        cdna_ids.append(cdna)

    # one RNA tube has been thawed a lot, one cDNA tube has been mostly used
    for _ in range(4):
        reg.thaw("RNA-00001", on_date="2026-12-03")
    reg.use(cdna_ids[0], 17, on_date="2026-12-03", note="extra qPCR plate")

    aliquots = reg.aliquot("RNA-00003", n=3, volume_ul=10, box_id="BOX-RNA-01", on_date="2026-12-03")

    print("Lineage of", aliquots[0], ":", " -> ".join(reg.lineage(aliquots[0])))
    print("\nFlagged before use:\n", reg.flag().to_string(index=False))
    reg.export_csv(OUT / "inventory_for_eln_import.csv")

    protocol = Protocol.load(ROOT / "protocols" / "rt_qpcr_sybr.json")
    # one master mix per primer pair: 4 samples x triplicate + 1 NTC + 1 no-RT control
    n_reactions = len(cdna_ids) * 3 + 2
    print("\nMaster mix:\n", master_mix_table(protocol, n_reactions).to_string(index=False))

    used = reg.inventory()[lambda d: d["sample_id"].isin(cdna_ids)][
        ["sample_id", "name", "box_id", "position", "volume_ul", "freeze_thaws"]]
    entry = eln_entry(protocol, "qPCR: GAPDH and FKBP5 in dex-treated HEK293",
                      on_date="2026-12-03", operator="(your name)", samples=used,
                      n_reactions=n_reactions,
                      results={"Raw data": "results/qpcr_run.csv (not included in example)",
                               "Analysis": "ΔΔCq vs GAPDH, control as calibrator",
                               "Master mix": f"made twice (GAPDH and FKBP5 primer pairs), "
                                             f"{n_reactions} reactions each"},
                      notes="CDNA-00001 below 5 µL after this run; re-make before next plate.")
    (OUT / "eln_entry_qpcr.md").write_text(entry)
    print(f"\nWrote {OUT/'eln_entry_qpcr.md'} and {OUT/'inventory_for_eln_import.csv'}")


if __name__ == "__main__":
    pd.set_option("display.width", 120)
    main()
