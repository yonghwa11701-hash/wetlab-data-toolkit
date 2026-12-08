# wetlab-data-toolkit

Python and R tools for the data side of wet-lab work: reading plate-reader exports, checking assay quality, fitting dose-response curves, tracking samples through a freezer, writing ELN entries from versioned protocols, and running an RNA-seq differential-expression analysis with DESeq2.

Each part mirrors a task that lab software usually covers (GraphPad Prism, Benchling or eLabFTW, protocols.io, DESeq2, IGV), written as small, tested code so the steps are visible and reproducible.

| Folder / module | What it does | Lab-software equivalent |
|---|---|---|
| `src/wetlab/plate.py` | Reads 96/384-well grid exports, joins a plate map, computes Z′, signal/background, CVs, edge effect, % inhibition | Plate-reader software export + QC sheet |
| `src/wetlab/dose_response.py` | 4-parameter logistic fit with IC50 and 95 % CI, inactive/out-of-range calls, Prism-style XY table | GraphPad Prism "log(inhibitor) vs response, variable slope" |
| `src/wetlab/samples.py` | SQLite sample registry: typed IDs, freezer/box/position, parent-child lineage, aliquots, volume use, freeze-thaw counts, flags, CSV export | Sample/inventory module of an ELN or LIMS (Benchling, Labguru, eLabFTW) |
| `src/wetlab/protocols.py` + `protocols/` | JSON protocols kept in git, master-mix scaling with overage, Markdown ELN entry | protocols.io versioning + ELN experiment page |
| `R/airway_deseq2.R` | DESeq2 on a public RNA-seq dataset, PCA/MA/volcano plots, BED + IGV batch file of top genes | DESeq2 workflow, IGV / UCSC Genome Browser |

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[test]"
pytest -q                                  # 27 tests incl. doctests

python examples/make_example_plate.py      # regenerate the simulated plate (optional)
python examples/plate_screen.py            # QC + IC50s + figures
python examples/sample_tracking.py         # registry walk-through + ELN entry

# RNA-seq (needs R with Bioconductor DESeq2 and airway)
Rscript R/airway_deseq2.R
```

## 1. Plate reader to IC50

Input: `data/example_plate_export.csv`, a 96-well luminescence read with instrument metadata above the grid, and `data/plate_map.csv`. The plate is **simulated** with known IC50s (0.05, 0.8 and 6 µM, plus one inactive compound) so the analysis can be checked against ground truth; see `examples/make_example_plate.py` for the layout.

```
Z' = 0.95  S/B = 13.1  CV pos = 3.4 %  CV neg = 1.2 %  -> PASS
compound  ic50   95 % CI          hill  r_squared  status
CMP-001   0.049  0.040 – 0.060    0.98  0.995      ok
CMP-002   0.808  0.670 – 0.976    1.10  0.994      ok
CMP-003   4.854  2.971 – 7.930    0.89  0.990      ok
CMP-004   –      –                –     –          inactive (<50 % at 30 µM)
```

All three true IC50s fall inside their 95 % confidence intervals (checked in `tests/test_plate_and_dose.py`). The plate passes the usual Z′ ≥ 0.5 bar (Zhang et al. 1999, [doi:10.1177/108705719900400206](https://doi.org/10.1177/108705719900400206)).

<img src="docs/figures/plate_heatmap.png" width="48%"> <img src="docs/figures/dose_response.png" width="48%">

Outputs: `results/ic50_table.csv` and `results/prism_xy_table.csv` (log10 concentration as X, replicates side by side, ready to paste into a Prism XY table).

Design choices:
- A plate-map typo raises an error rather than silently dropping wells.
- A compound below 50 % inhibition at the top concentration is called inactive and gets no IC50; an IC50 outside the tested range is flagged instead of reported as a number.
- The Hill slope is bounded to 0.1–5 so flat or noisy data cannot produce a nonsense fit.

## 2. Sample tracking and ELN entry

`examples/sample_tracking.py` follows four fictional HEK293 samples from cell pellet → RNA → cDNA → qPCR:

```
Lineage of RNA-00005 : CP-00003 -> RNA-00003 -> RNA-00005

Flagged before use:
 sample_id   name                     box_id       position  volume_ul  freeze_thaws  reason
CDNA-00001   HEK293 control rep1 cDNA BOX-CDNA-01  A1        3.0        0             <5.0 µL left
 RNA-00001   HEK293 control rep1 RNA  BOX-RNA-01   A1        34.5       4             >3 freeze-thaws
 RNA-00003   HEK293 dex rep1 RNA      BOX-RNA-01   A3        4.5        0             <5.0 µL left
```

The registry refuses to double-book a box position, to withdraw more volume than a tube holds, or to aliquot more than is left. A used-up tube frees its slot, and its last location stays in the event log.

It then loads `protocols/rt_qpcr_sybr.json`, scales the SYBR Green master mix for the run with 10 % overage, and writes [`results/eln_entry_qpcr.md`](results/eln_entry_qpcr.md), a Markdown experiment page with the samples used (and their locations, volumes and thaw counts), master mix, steps and results. `results/inventory_for_eln_import.csv` is a flat file for bulk import into an ELN; the column mapping is done in that tool's import screen.

## 3. RNA-seq with DESeq2

Data: the Bioconductor `airway` package, from Himes et al. 2014 ([doi:10.1371/journal.pone.0099625](https://doi.org/10.1371/journal.pone.0099625), GEO GSE52778). Four human airway smooth-muscle cell lines, untreated or treated with dexamethasone. The design `~ cell + dex` pairs samples by cell line.

- 16,139 genes kept after filtering (≥ 10 reads in ≥ 4 samples)
- 4,081 genes at padj < 0.05 (2,190 up, 1,891 down); 951 of these with |log2FC| > 1
- Known glucocorticoid-response genes come out strongly up, as expected: FKBP5, TSC22D3, PER1, KLF15, DUSP1 (log2FC 2.9 to 4.5, all padj < 1e-18)

<img src="docs/figures/rnaseq_pca.png" width="32%"> <img src="docs/figures/rnaseq_ma.png" width="32%"> <img src="docs/figures/rnaseq_volcano.png" width="32%">

Outputs in `results/rnaseq/`: the top 100 genes, `top_genes.bed` (top 50 genes as a BED track; load it in IGV or as a UCSC custom track on hg19), `igv_batch.txt` (opens hg19, loads the track and jumps to the top gene), and `sessionInfo.txt` with package versions.

## Limits

- The plate data are simulated. The code reads the common grid export format; other reader layouts (list format, multi-read kinetic files) would need their own parser.
- The sample registry is single-user SQLite, with no user accounts, audit signatures or 21 CFR Part 11 controls. It shows the data model, not a production LIMS.
- The qPCR ELN entry is a worked example with fictional samples; no Cq analysis is included.

## License

MIT
