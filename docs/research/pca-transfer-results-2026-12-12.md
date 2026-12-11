# Source-only PCA transfer results — 12 December 2026

## Finding

PCA did not make the Mission 1 models transfer successfully to Mission 2 under the frozen historical channel map and source-only preprocessing. All 18 target prediction arrays are positive at every assessment timestamp: nine PCA models and nine matched controls, covering all three techniques and all three seeds. Corrected whole-system anomaly F0.5 is 0.000 and nominal-time false-positive rate is 100% for every model. The same zero F0.5 and 100% FPR hold in both event definitions and both scopes.

All six whole-system target anomalies overlap an alarm, but this is the consequence of continuous alarms. It is not useful anomaly discrimination or successful transfer. No best seed is selected and no target thresholds, normalization or channel map were adjusted after seeing these results.

On Mission 1, the three-seed mean PCA-minus-control F0.5 changes are small and mixed, with substantial individual-seed changes. PCA variance retention is a compression property and did not establish transferability.

## Design and periods

- Eighteen fresh Mission 1 fits: three techniques × seeds 42/43/44 × matched control/PCA arms. Each fit used 40 epochs and batch 32; the masked technique used 20 masked-pretraining plus 20 fine-tuning epochs. These are source-trained models, with no Mission 2 fitting.
- Scaler and PCA fit only on Mission 1 2000–2005 nominal training data. Model/checkpoint/alarm-rule selection used Mission 1 2006, corrected whole-system anomaly F0.5 under a 1% nominal-time calibration FPR cap. All 18 selections were jointly frozen on 11 December at 17:57:15 CET before either assessment was prepared.
- Mission 1 assessment: 1 January 2007–31 December 2013. Mission 2 assessment: 1 October 2001–30 June 2003. Whole-system means all eligible event IDs within those assessment periods; training/calibration years are not assessment.
- The first two techniques use ten inputs, reduced to four PCA components retaining 96.2765586131% of source training variance. Expanded-input uses thirteen inputs, reduced to five components retaining 97.3733070021%. PCA is not whitened.
- Both arms use source median/IQR scaling, clipping at ±10 and identical physical input panels. At inference, reconstruction is evaluated in the original scaled channel coordinates after inverse PCA, including discarded-subspace residual. Window errors are averaged over overlaps per channel before taking the channel maximum.

The historical ordered Mission 1 → Mission 2 map is 40→59, 41→76, 42→81, 43→77, 44→85, 45→73, 46→84, 47→86, 33→87, 49→90; the expanded panel also uses 14→58, 21→89, 29→91. The fixed scope consists of the first eight mapped inputs, not PCA components. The all-system denominator is never restricted to observed inputs.

## Pooled whole-system anomalies: all three seeds

F0.5 is the corrected event metric. Event TPR is detected event IDs divided by eligible event IDs. Time FPR is false-alarm duration divided by nominal duration. Means and sample standard deviations use all three seeds. Detection counts are listed explicitly in seed order 42, 43, 44.

| Mission | Technique | Arm | F0.5 mean ± SD | Mean event TPR | Mean time FPR | Detected IDs (seed42;43;44) | Eligible IDs |
|---|---|---|---:|---:|---:|---|---:|
| M1 | Short-no-roll | control | 0.752899 ± 0.076882 | 43.030% | 0.0499% | 26; 26; 19 | 55 |
| M1 | Short-no-roll | pca | 0.740486 ± 0.043047 | 37.576% | 0.0305% | 23; 17; 22 | 55 |
| M1 | Masked pretraining + short-no-roll | control | 0.745607 ± 0.070928 | 41.818% | 0.0440% | 19; 26; 24 | 55 |
| M1 | Masked pretraining + short-no-roll | pca | 0.755989 ± 0.019059 | 46.667% | 0.1196% | 26; 26; 25 | 55 |
| M1 | Expanded-input short-no-roll | control | 0.656480 ± 0.185673 | 59.394% | 4.2248% | 39; 27; 32 | 55 |
| M1 | Expanded-input short-no-roll | pca | 0.651379 ± 0.180237 | 58.182% | 5.8997% | 25; 28; 43 | 55 |
| M2 | Short-no-roll | control | 0.000000 ± 0.000000 | 100.000% | 100.0000% | 6; 6; 6 | 6 |
| M2 | Short-no-roll | pca | 0.000000 ± 0.000000 | 100.000% | 100.0000% | 6; 6; 6 | 6 |
| M2 | Masked pretraining + short-no-roll | control | 0.000000 ± 0.000000 | 100.000% | 100.0000% | 6; 6; 6 | 6 |
| M2 | Masked pretraining + short-no-roll | pca | 0.000000 ± 0.000000 | 100.000% | 100.0000% | 6; 6; 6 | 6 |
| M2 | Expanded-input short-no-roll | control | 0.000000 ± 0.000000 | 100.000% | 100.0000% | 6; 6; 6 | 6 |
| M2 | Expanded-input short-no-roll | pca | 0.000000 ± 0.000000 | 100.000% | 100.0000% | 6; 6; 6 | 6 |

## Paired effects, retaining every seed

Positive Δ F0.5 favors PCA; positive Δ time FPR means more false-alarm time. These are paired descriptive differences, not evidence of robust generalization. The calibration FPR cap does not guarantee assessment FPR.

| Mission | Technique | Seed | Control F0.5 | PCA F0.5 | Δ F0.5 | Control time FPR | PCA time FPR |
|---|---|---:|---:|---:|---:|---:|---:|
| M1 | Short-no-roll | 42 | 0.797252 | 0.761402 | -0.035850 | 0.0556% | 0.0387% |
| M1 | Short-no-roll | 43 | 0.797322 | 0.690977 | -0.106345 | 0.0424% | 0.0208% |
| M1 | Short-no-roll | 44 | 0.664124 | 0.769079 | +0.104956 | 0.0518% | 0.0320% |
| M1 | Masked pretraining + short-no-roll | 42 | 0.664252 | 0.742306 | +0.078053 | 0.0204% | 0.1082% |
| M1 | Masked pretraining + short-no-roll | 43 | 0.778117 | 0.777758 | -0.000359 | 0.0625% | 0.1311% |
| M1 | Masked pretraining + short-no-roll | 44 | 0.794453 | 0.747903 | -0.046551 | 0.0492% | 0.1195% |
| M1 | Expanded-input short-no-roll | 42 | 0.695667 | 0.446469 | -0.249198 | 5.9060% | 5.7672% |
| M1 | Expanded-input short-no-roll | 43 | 0.454341 | 0.785367 | +0.331026 | 0.8811% | 5.8905% |
| M1 | Expanded-input short-no-roll | 44 | 0.819431 | 0.722301 | -0.097129 | 5.8874% | 6.0412% |
| M2 | Short-no-roll | 42 | 0.000000 | 0.000000 | +0.000000 | 100.0000% | 100.0000% |
| M2 | Short-no-roll | 43 | 0.000000 | 0.000000 | +0.000000 | 100.0000% | 100.0000% |
| M2 | Short-no-roll | 44 | 0.000000 | 0.000000 | +0.000000 | 100.0000% | 100.0000% |
| M2 | Masked pretraining + short-no-roll | 42 | 0.000000 | 0.000000 | +0.000000 | 100.0000% | 100.0000% |
| M2 | Masked pretraining + short-no-roll | 43 | 0.000000 | 0.000000 | +0.000000 | 100.0000% | 100.0000% |
| M2 | Masked pretraining + short-no-roll | 44 | 0.000000 | 0.000000 | +0.000000 | 100.0000% | 100.0000% |
| M2 | Expanded-input short-no-roll | 42 | 0.000000 | 0.000000 | +0.000000 | 100.0000% | 100.0000% |
| M2 | Expanded-input short-no-roll | 43 | 0.000000 | 0.000000 | +0.000000 | 100.0000% | 100.0000% |
| M2 | Expanded-input short-no-roll | 44 | 0.000000 | 0.000000 | +0.000000 | 100.0000% | 100.0000% |

## Event definitions, scopes and coverage

The primary tables above use anomaly-only, whole-system events. The full tables separately retain anomaly-only and anomaly-plus-rare-event definitions, each for whole-system and fixed-original-eight-channel scopes, for every annual and pooled period. Rare events and out-of-scope annotations are treated as neutral for nominal-time FPR in the corresponding restricted evaluation. Pooled scores are recomputed continuously, not averaged from annual scores.

Mission 2 contains six eligible whole-system anomalies and two within the fixed-eight scope in this assessment period. With rare events included, the counts are 362 and 28 respectively. None of the whole-system anomalies was removed because its channel was not an input. Every model alarms continuously, so every eligible ID overlaps an alarm and no eligible IDs are missed in these target reports. This does not constitute successful detection.

Whole-system target anomaly IDs: `id_612`, `id_615`, `id_622`, `id_631`, `id_635`, `id_644`.

Inputs use split-contained causal 30-second grids with a 600-second maximum observation age. Missing assessment inputs are imputed using saved source medians; timestamps and events remain in the denominator. Per-model coverage records are preserved with the results. Input availability or an alarm overlapping an event must not be interpreted as physical relevance of the mapped signals.

## Independent verification and interruptions

Before training, 224 tests, 32 raw-input fingerprints, independent source preparation/PCA checks and six actual-GPU resume configurations passed. Final verification confirmed all 120 calibration grids (11,880 candidate settings), all 18 selections, 198 deterministic source-calibration inference spots, and 846 assessment inference spots (522 source, 324 target). Independent pandas forward reindexing matched every assessment input value and availability flag: 95,734,080 Mission 1 cells and 23,886,720 Mission 2 cells.

Independent interval postprocessing replay matched all 36 full prediction arrays. The corrected reference-parity-tested evaluator and separate detected/missed-ID enumeration matched all 864 annual/pooled metric rows and event-ID sets, with both definitions/scopes and coverage records. The final source/runtime/service/raw/preparation check passed. Neural inference was checked at deterministic spots, not by replaying every scoring window. Seven added audit-tool tests cover boundaries, pre-freeze read barriers and evidence-chain mismatches.

One host reboot on 9 December interrupted training. The unchanged enabled service resumed from its preserved checkpoint; no assistant restart or scientific-setting change was made. The underlying driver changed from 595.99.02 to 595.112.07 across the reboot; driver version was not part of the frozen runtime inventory. Captured runtime fields match, but the underlying driver was not identical. The initiator is not established by the available user journal. No further training failure was observed, and computation exited with status 0 on 11 December at 18:23:23 CET. Stopped time is not training time.

## Limits and interpretation

These benchmark years have been reused. There are only three seeds and six target anomalies. The historical channel map was derived from training-period data from both missions, is seasonally unstable, and does not identify physical temperature, power or other signal meanings. Source-only model/scaler/PCA learning is conditional on that target-informed map; it is not wholly target-unseen domain generalization.

This campaign changes causal preparation, source calibration, batch size and score mechanics relative to older studies. PCA also changes representation dimension, loss geometry and channel embeddings; expanded panels increase score sources. Eighteen fresh source fits add compute. Cross-study improvements cannot be attributed solely to PCA or extra channels. The matched control/PCA comparisons here are the relevant contrasts.

The result supports a narrow negative conclusion: the frozen PCA approach did not solve this Mission 1 → Mission 2 transfer problem. It does not show that every form of dimensionality reduction or domain adaptation must fail. No new method or target-driven correction was tested, and no robust thesis-target, deployment or generalization claim is justified.

## Evidence and publication status

[All 864 verified metric rows](tables/pca-transfer-2026-12-05/verified_results.csv), [all detected/missed IDs](tables/pca-transfer-2026-12-05/verified_event_ids.csv), [432 paired comparisons](tables/pca-transfer-2026-12-05/paired_changes.csv), [all three-seed summaries](tables/pca-transfer-2026-12-05/seed_summary.csv), [assessment audit](tables/pca-transfer-2026-12-05/assessment-results-20261212.json), [compact-table verification](tables/pca-transfer-2026-12-05/compact-results-verification-20261212.json), and [approved protocol](pca-transfer-protocol-2026-12-05.md).

Local computation, independent verification and this report are complete. W&B publication, additive approved workbook sheets and the essential GitHub Release backup with fresh-download checksum verification remain pending. The completed service has not yet been disabled and the twelve-hour follow-up remains active pending verified delivery. Migration artifacts remain preserved; destination-copy verification is unresolved.
