"""Generate a simulated 96-well inhibition-assay export and its plate map.

Layout
  column 1      : negative control (DMSO, 0 % inhibition), rows A-H
  column 12     : positive control (reference inhibitor, 100 % inhibition), rows A-H
  columns 2-11  : 10-point 3-fold dilution series, top concentration 30 µM
  rows A/B, C/D, E/F, G/H : compounds CMP-001 .. CMP-004 in duplicate

The data are simulated with known IC50 values (see TRUE_IC50) so the
analysis can be checked against ground truth. No real assay data are used.
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TRUE_IC50 = {"CMP-001": 0.05, "CMP-002": 0.8, "CMP-003": 6.0, "CMP-004": None}  # µM; None = inactive
HILL = {"CMP-001": 1.0, "CMP-002": 1.2, "CMP-003": 0.9, "CMP-004": 1.0}
TOP_UM, DILUTION = 30.0, 3.0
SIGNAL_HI, SIGNAL_LO = 52000.0, 4000.0  # raw luminescence (RLU)


def main(seed: int = 7) -> None:
    rng = np.random.default_rng(seed)
    rows = "ABCDEFGH"
    concs = TOP_UM / DILUTION ** np.arange(10)
    grid = np.zeros((8, 12))
    plate_map = []
    for i, r in enumerate(rows):
        compound = list(TRUE_IC50)[i // 2]
        for c in range(1, 13):
            well = f"{r}{c}"
            if c == 1:
                frac = 0.0
                plate_map.append({"well": well, "role": "neg", "compound": "DMSO", "conc_uM": 0.0})
            elif c == 12:
                frac = 1.0
                plate_map.append({"well": well, "role": "pos", "compound": "REF", "conc_uM": 0.0})
            else:
                conc = concs[c - 2]
                ic50 = TRUE_IC50[compound]
                frac = 0.0 if ic50 is None else 1 / (1 + (ic50 / conc) ** HILL[compound])
                plate_map.append({"well": well, "role": "sample", "compound": compound,
                                  "conc_uM": round(conc, 6)})
            mean = SIGNAL_HI - frac * (SIGNAL_HI - SIGNAL_LO)
            grid[i, c - 1] = rng.normal(mean, 0.04 * mean)
    # mild evaporation on the outer columns of the sample area
    grid[[0, 7], 1:11] *= 1.03

    out = ROOT / "data"
    out.mkdir(exist_ok=True)
    header = ["Instrument,Simulated luminescence reader", "Protocol,Kinase-Glo endpoint",
              "Read date,2026-12-01", "Gain,3600", ""]
    body = pd.DataFrame(np.round(grid).astype(int), index=list(rows), columns=range(1, 13))
    with open(out / "example_plate_export.csv", "w") as f:
        f.write("\n".join(header) + "\n")
        body.to_csv(f, index_label="<>")
    pd.DataFrame(plate_map).to_csv(out / "plate_map.csv", index=False)
    print(f"wrote {out/'example_plate_export.csv'} and {out/'plate_map.csv'}")


if __name__ == "__main__":
    main()
