# Mission 1 to Mission 2 calibration control and limited adaptation

## Result

Limited target adaptation did not improve every source model or seed. For pooled Mission 2 system events under the primary anomaly-only definition, C improved short-no-roll in two of three seeds and expanded-input short-no-roll in two of three (one tie). It reduced all three masked-pretrained scores to zero. The test set contains only six anomaly IDs, and this Mission 2 benchmark had been examined before this study. These are exploratory results, not evidence of robust target-unseen generalization.

## Design and verification

The study reused all nine context-arm Mission 1 checkpoints: three techniques and seeds 42, 43, and 44. Arm B kept source weights fixed and selected a Mission 2 calibration rule. Arm C began from the matching source checkpoint and adapted only `channel_emb.weight`, `out_head.weight`, and `out_head.bias` for 10 epochs, batch 32, learning rate 1e-4. The fixed, training-derived 13-channel mapping was preserved. Target training used Mission 2 calendar year 2000, calibration used January–September 2001, and assessment used October 2001–June 2003.

Calibration selected the corrected anomaly-only event F0.5 rule subject to nominal-time FPR ≤1%. All 18 B/C selections were jointly frozen before assessment began. An independent replay checked all 18 rules and model/calibration hashes, replayed all 18 prediction arrays from saved scores, recalculated all 288 corrected metric rows, and checked detected/missed IDs for each row. Metric version: `esa-ew-id-duration-v1`. The verification receipt records the exact file hashes.

The previous unchanged-weight direct-transfer result (Arm A) is reported separately in [the 25 November cross-mission results](cross-mission-results-2026-11-25.md). It is not counted among the 288 B/C rows.

## Recorded execution failures

The first preparation attempt stopped before any fit with a KeyError for the nested historical training receipt. The loader was fixed and regression-tested before the frozen run began; no historical data or scientific setting changed. During computation, nine invocations stopped after C fits because the unchanged runtime inventory detected 16 setuptools bundled metadata entries after AdamW construction (inventory count 65 to 81). Fresh-process checks showed the actual frozen runtime was unchanged. Each stop was retained and recovered by restarting only the same service with progress preserved. All nine C fits and all 18 calibration choices completed; no assessment ran until the joint freeze.

## Pooled anomaly-only system results

F0.5 and TPR use the corrected event evaluator. TPR is detected anomaly IDs divided by six. Time FPR is false-alarm duration divided by nominal time. C − B is paired within each source seed.

| Technique | Seed | B F0.5 | B detected | B time FPR | C F0.5 | C detected | C time FPR | C−B F0.5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Short-no-roll | 42 | 0.0176 | 1/6 | 0.991% | 0.0300 | 1/6 | 0.321% | 0.0125 |
| Short-no-roll | 43 | 0.0000 | 0/6 | 0.120% | 0.0372 | 1/6 | 0.254% | 0.0372 |
| Short-no-roll | 44 | 0.0163 | 1/6 | 1.279% | 0.0000 | 0/6 | 0.034% | -0.0163 |
| Masked pretraining + short-no-roll | 42 | 0.0242 | 1/6 | 0.408% | 0.0000 | 0/6 | 0.002% | -0.0242 |
| Masked pretraining + short-no-roll | 43 | 0.0216 | 1/6 | 2.460% | 0.0000 | 0/6 | 0.063% | -0.0216 |
| Masked pretraining + short-no-roll | 44 | 0.0639 | 1/6 | 0.406% | 0.0000 | 0/6 | 0.002% | -0.0639 |
| Expanded-input short-no-roll | 42 | 0.0000 | 0/6 | 0.066% | 0.2777 | 1/6 | 0.018% | 0.2777 |
| Expanded-input short-no-roll | 43 | 0.0000 | 0/6 | 0.000% | 0.0000 | 0/6 | 0.827% | 0.0000 |
| Expanded-input short-no-roll | 44 | 0.0061 | 1/6 | 2.704% | 0.3571 | 1/6 | 0.010% | 0.3510 |

## Pooled anomaly-only fixed-base results

The fixed-base scope contains anomaly IDs assigned to the mapped Mission 1 channels 40–47. These results remain distinct from all-system detection.

| Technique | Seed | B F0.5 | B detected | B time FPR | C F0.5 | C detected | C time FPR | C−B F0.5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Short-no-roll | 42 | 0.0000 | 0/2 | 0.991% | 0.0308 | 1/2 | 0.321% | 0.0308 |
| Short-no-roll | 43 | 0.0000 | 0/2 | 0.120% | 0.0384 | 1/2 | 0.254% | 0.0384 |
| Short-no-roll | 44 | 0.0000 | 0/2 | 1.279% | 0.0000 | 0/2 | 0.034% | 0.0000 |
| Masked pretraining + short-no-roll | 42 | 0.0000 | 0/2 | 0.408% | 0.0000 | 0/2 | 0.002% | 0.0000 |
| Masked pretraining + short-no-roll | 43 | 0.0000 | 0/2 | 2.460% | 0.0000 | 0/2 | 0.063% | 0.0000 |
| Masked pretraining + short-no-roll | 44 | 0.0000 | 0/2 | 0.406% | 0.0000 | 0/2 | 0.002% | 0.0000 |
| Expanded-input short-no-roll | 42 | 0.0000 | 0/2 | 0.066% | 0.3571 | 1/2 | 0.018% | 0.3571 |
| Expanded-input short-no-roll | 43 | 0.0000 | 0/2 | 0.000% | 0.0000 | 0/2 | 0.827% | 0.0000 |
| Expanded-input short-no-roll | 44 | 0.0000 | 0/2 | 2.704% | 0.5000 | 1/2 | 0.010% | 0.5000 |

## Three-seed summaries

Entries are mean ± sample standard deviation across seeds 42, 43, and 44. They describe this small reused benchmark and are not confidence intervals.

| Scope | Technique | Arm B F0.5 | Arm C F0.5 | Mean paired C−B F0.5 | C improves / ties / declines |
|---|---|---:|---:|---:|---:|
| system_all_channels | Short-no-roll | 0.0113 ± 0.0098 | 0.0224 ± 0.0197 | 0.0111 ± 0.0268 | 2 / 0 / 1 |
| system_all_channels | Masked pretraining + short-no-roll | 0.0365 ± 0.0237 | 0.0000 ± 0.0000 | -0.0365 ± 0.0237 | 0 / 0 / 3 |
| system_all_channels | Expanded-input short-no-roll | 0.0020 ± 0.0035 | 0.2116 ± 0.1875 | 0.2096 ± 0.1852 | 2 / 1 / 0 |
| fixed_base_channels | Short-no-roll | 0.0000 ± 0.0000 | 0.0230 ± 0.0203 | 0.0230 ± 0.0203 | 2 / 1 / 0 |
| fixed_base_channels | Masked pretraining + short-no-roll | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0 / 3 / 0 |
| fixed_base_channels | Expanded-input short-no-roll | 0.0000 ± 0.0000 | 0.2857 ± 0.2575 | 0.2857 ± 0.2575 | 2 / 1 / 0 |

## W&B evaluations

All 18 B/C evaluation runs are finished in the [W&B group](https://wandb.ai/kamyarfaz-politecnico-di-torino/esa-thesis-finetuning/groups/mission1-mission2-limited-adaptation-20261129-v1). The 288 rows and 13 numeric metrics per row were checked against the independently replayed table. Run links and check record are in `docs/research/tables/transfer-adaptation-2026-11-29/wandb-verification-20261201.json`.

## Interpretation and limits

The calibration cap applies to calibration, not assessment. Assessment time FPR is therefore reported as an outcome and may exceed 1%. Target training labels excluded annotated and unavailable windows and supported target normalization, so C is limited target-data adaptation rather than zero-shot transfer. Five calibration anomalies and six assessment anomalies were available. The Mission 2 data and event labels had already been examined, and physical channel identities are anonymized with unstable seasonal mapping. The experiment uses only three seeds, adds target-side training compute, and has no matched random-initialized Mission 2 model. It cannot isolate a general benefit of Mission 1 pretraining or support robust generalization claims.

The 288-row file contains all annual 2001, 2002, and 2003 plus continuously pooled results for both scopes and both event definitions. The detected/missed ID file carries matching IDs for every row. The verification covered all rows and predictions; files below are checksummed.

## Verified artifacts

- Independent verification: `docs/research/tables/transfer-adaptation-2026-11-29/independent-verification-20261201T022050Z.json` (SHA-256 `9a4b5c893466b1ce03966c0df2562081decc648b94259b25949b7aa7154981a9`).
- All 288 metric rows: `docs/research/tables/transfer-adaptation-2026-11-29/verified_metrics_20261201.csv` (SHA-256 `4fa5665b73c825549a7284a569f50b74d9f956d68ecb934f6794b3c729af7233`).
- Detected and missed IDs: `docs/research/tables/transfer-adaptation-2026-11-29/verified_detected_missed_ids_20261201.json` (SHA-256 `013d1b6a35735a4533403799bf7fa3aba517cbb64ca7237f76354aa009d183ce`).
- Joint selection receipt: `results_longrun/transfer_adaptation_20261129_v1/selection_complete.json` (18 selections, SHA-256 `5f67ca97ed9471508c6817a104dc1b791ad3015843468f98f66fcf04cddb1e3e`).
- Computation receipt: `results_longrun/transfer_adaptation_20261129_v1/complete.json` (288 metric rows, independent verification now passed).


## Workbook

An additive copy of the approved historical workbook contains a paired 18-row summary and all 288 verified metric rows on new sheets; its original five sheets were checked for identical values and formulas. [Download the updated workbook](../../outputs/transfer-adaptation-20261201/ESA_thesis_results_full_and_historical_20261201.xlsx). Verification and SHA-256 are in `docs/research/tables/transfer-adaptation-2026-11-29/workbook-verification-20261201.json`.

## Release backup

[GitHub Release: verified study backup](https://github.com/kamyarfaz/ESA-ADB/releases/tag/transfer-adaptation-20261129-v1). The 134 MiB archive contains model/checkpoint outputs, calibration and assessment evidence, all failure/recovery records, report and tables; prepared raw arrays are excluded. It was freshly downloaded and its outer SHA-256 and 341 internal file checksums passed. Archive SHA-256: `ff58de32f49b7893794683df7ed9f994f5a40b820d3fc815e21bb98ecee905de`.
