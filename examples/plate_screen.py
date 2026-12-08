"""Plate-reader export -> QC -> % inhibition -> 4PL fits -> figures + Prism table."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from wetlab import dose_response as dr
from wetlab import plate

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
FIG = ROOT / "docs" / "figures"


def main() -> None:
    OUT.mkdir(exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)

    readings = plate.read_grid(ROOT / "data" / "example_plate_export.csv")
    pmap = pd.read_csv(ROOT / "data" / "plate_map.csv")
    df = plate.annotate(readings, pmap)

    qc = plate.plate_qc(df)
    print(f"Z' = {qc.z_prime:.2f}  S/B = {qc.signal_to_background:.1f}  "
          f"CV pos = {qc.cv_pos:.1f} %  CV neg = {qc.cv_neg:.1f} %  -> "
          f"{'PASS' if qc.passes else 'FAIL'}")

    df["pct_inhibition"] = plate.normalise_percent_inhibition(df)
    samples = df[df["role"] == "sample"]
    fits = dr.fit_by_compound(samples)
    fits.round(4).to_csv(OUT / "ic50_table.csv", index=False)
    dr.to_prism_xy(samples).to_csv(OUT / "prism_xy_table.csv")
    print(fits[["compound", "ic50", "ic50_ci_low", "ic50_ci_high", "hill", "r_squared", "status"]]
          .round(3).to_string(index=False))

    _heatmap(df, qc)
    _curves(samples, fits)


def _heatmap(df: pd.DataFrame, qc: plate.PlateQC) -> None:
    grid = df["value"].to_numpy().reshape(8, 12)
    fig, ax = plt.subplots(figsize=(7, 4))
    im = ax.imshow(grid, cmap="viridis")
    ax.set_xticks(range(12), [str(i) for i in range(1, 13)])
    ax.set_yticks(range(8), list("ABCDEFGH"))
    ax.set_title(f"Raw signal (RLU)   Z' = {qc.z_prime:.2f}, S/B = {qc.signal_to_background:.1f}")
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(FIG / "plate_heatmap.png", dpi=150)
    plt.close(fig)


def _curves(samples: pd.DataFrame, fits: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    xs = np.logspace(np.log10(samples["conc_uM"].min()) - 0.5,
                     np.log10(samples["conc_uM"].max()) + 0.3, 200)
    for (name, sub), color in zip(samples.groupby("compound"), plt.cm.tab10.colors):
        ax.scatter(sub["conc_uM"], sub["pct_inhibition"], s=14, color=color)
        row = fits.set_index("compound").loc[name]
        if row["status"] == "ok":
            y = dr.four_pl(np.log10(xs), row["bottom"], row["top"], np.log10(row["ic50"]), row["hill"])
            ax.plot(xs, y, color=color, label=f"{name}  IC50 {row['ic50']:.3g} µM")
        else:
            ax.plot([], [], color=color, label=f"{name}  {row['status'].split(' (')[0]}")
    ax.set_xscale("log")
    ax.set_xlabel("Concentration (µM)")
    ax.set_ylabel("% inhibition")
    ax.axhline(0, color="grey", lw=0.5)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "dose_response.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
