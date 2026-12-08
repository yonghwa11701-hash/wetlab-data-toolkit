# qPCR: GAPDH and FKBP5 in dex-treated HEK293

- **Date:** 2026-12-03
- **Operator:** (your name)
- **Protocol:** Two-step RT-qPCR, SYBR Green, 20 µL reactions (v1.2) — Adapted from the manufacturer's SYBR Green master mix insert; MIQE checklist (Bustin et al. 2009, doi:10.1373/clinchem.2008.112797)

## Samples

| sample_id | name | box_id | position | volume_ul | freeze_thaws |
|---|---|---|---|---|---|
| CDNA-00001 | HEK293 control rep1 cDNA | BOX-CDNA-01 | A1 | 3.0 | 0 |
| CDNA-00002 | HEK293 control rep2 cDNA | BOX-CDNA-01 | A2 | 20.0 | 0 |
| CDNA-00003 | HEK293 dex rep1 cDNA | BOX-CDNA-01 | A3 | 20.0 | 0 |
| CDNA-00004 | HEK293 dex rep2 cDNA | BOX-CDNA-01 | A4 | 20.0 | 0 |

## Master mix (14 reactions + 10 % overage)

| reagent | stock | per_reaction_ul | total_ul |
|---|---|---|---|
| 2x SYBR Green master mix | 2x | 10.0 | 154.0 |
| Forward primer | 10 µM | 0.6 | 9.24 |
| Reverse primer | 10 µM | 0.6 | 9.24 |
| Nuclease-free water |  | 3.8 | 58.52 |
| TOTAL |  | 15.0 | 231.0 |

## Steps

1. Thaw cDNA on ice; record each tube's freeze-thaw in the sample registry.
2. Dilute cDNA 1:10 in nuclease-free water.
3. Prepare one master mix per primer pair for N reactions + 10 % overage (see Master mix table); vortex briefly and spin down.
4. Dispense 15 µL master mix per well of a 96-well qPCR plate.
5. Add 5 µL diluted cDNA per well; include no-template (water) and no-RT controls for each primer pair.
6. Seal, spin 1 min at 1,000 x g.
7. Run: 95 °C 2 min; 40 cycles of 95 °C 15 s, 60 °C 1 min; then melt curve 65-95 °C.
8. Check single melt peak per primer pair; NTC Cq > 35 or undetermined.

## Results

- **Raw data:** results/qpcr_run.csv (not included in example)
- **Analysis:** ΔΔCq vs GAPDH, control as calibrator
- **Master mix:** made twice (GAPDH and FKBP5 primer pairs), 14 reactions each

## Notes / deviations

CDNA-00001 below 5 µL after this run; re-make before next plate.
