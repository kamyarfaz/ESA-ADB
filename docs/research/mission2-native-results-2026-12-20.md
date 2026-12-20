# Mission2 native baseline: verified assessment results

20 December 2026

## Abstract

Fourteen target-trained Mission2 model collections were evaluated using settings fixed before assessment. Reference-panel Isolation Forest detected one of six systemwide anomaly IDs in each seed (corrected event F0.5 about 0.50). Every model missed id_631, the sole anomaly annotated on reference channels 18-28. Full-panel robust and regime models detected two IDs but generated 3410-3422 false-alarm events. These results establish a reproducible baseline, not a satisfactory Mission2 anomaly detector or robust generalization.

## Design and methods

Training used Mission2 data from 2000, calibration January-September 2001, and assessment October 2001-June 2003. The two fixed panels were the official 11-channel reference (18-28) and all 47 target channels in 13 metadata groups. The 14 collections comprise one deterministic robust model plus Isolation Forest and PCA/K-means/LOF seeds 42, 43, 44 for each panel; there are 112 group components. This is target-trained learning, not Mission1-to-Mission2 transfer and not an exact reproduction of an external implementation.

Observations were causally aligned to an 18-second grid with a 600-second maximum age. Sixty-four-step windows provide eight features per channel, including levels, changes, local moments, group residuals and availability. Positive raw/feature IQRs were retained even for tiny units. True-anomaly and communication-gap training windows were excluded with a 600-second post-event margin; rare events remained benign training evidence. Training annotation use is explicit. Sampling was capped at 50,000 windows per group, with disjoint fitting and score-normalization rows; overlapping temporal windows still limit independence.

Calibration used corrected unique-ID anomaly-only event F0.5 under a 1% nominal-time false-alarm cap, with predeclared empirical quantiles, a no-alarm candidate and causal persistence 1, 3, 10. All 14 selections were jointly frozen before assessment. Thresholds, model parameters, channel panels and seeds were not changed after seeing assessment. The calibration cap is not a guarantee of assessment false-alarm rate. Annual figures slice continuous predictions without new selection or persistence resets.

## Primary assessment results

Whole-system scope, October 2001-June 2003. Every model and seed is retained. Nominal FPR is a duration fraction expressed as percent.

| Panel | Method | Seed | Anomaly F0.5 | Detected | FP events | Nominal FPR (%) | All-event F0.5 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Reference | Robust | det. | 0.357126 | 1/6 | 1 | 0.008426 | 0.975983 |
| Reference | Isolation Forest | 42 | 0.500000 | 1/6 | 0 | 0.000062 | 0.917768 |
| Reference | Isolation Forest | 43 | 0.500000 | 1/6 | 0 | 0.000062 | 0.890302 |
| Reference | Isolation Forest | 44 | 0.500000 | 1/6 | 0 | 0.000062 | 0.901386 |
| Reference | PCA/K-means/LOF | 42 | 0.000000 | 0/6 | 1 | 0.003153 | 0.636719 |
| Reference | PCA/K-means/LOF | 43 | 0.166662 | 1/6 | 5 | 0.003798 | 0.834761 |
| Reference | PCA/K-means/LOF | 44 | 0.166662 | 1/6 | 5 | 0.003729 | 0.822877 |
| Full | Robust | det. | 0.000686 | 2/6 | 3410 | 6.303586 | 0.017822 |
| Full | Isolation Forest | 42 | 0.499998 | 1/6 | 0 | 0.000923 | 0.956543 |
| Full | Isolation Forest | 43 | 0.357141 | 1/6 | 1 | 0.000996 | 0.935344 |
| Full | Isolation Forest | 44 | 0.192307 | 1/6 | 4 | 0.000480 | 0.928568 |
| Full | PCA/K-means/LOF | 42 | 0.000685 | 2/6 | 3418 | 6.300161 | 0.017782 |
| Full | PCA/K-means/LOF | 43 | 0.000685 | 2/6 | 3417 | 6.299407 | 0.017787 |
| Full | PCA/K-means/LOF | 44 | 0.000684 | 2/6 | 3422 | 6.298996 | 0.017762 |

## Scope, input coverage and event identities

Whole-system evaluation credits a predicted interval that overlaps an annotated event ID, regardless of which input channel generated the alarm; it does not establish localization or causation. Reference-input coverage includes only id_631 (1/6 anomalies), while all 47 targets cover 6/6. Reference models receive systemwide id_635 temporal-overlap credit even though its annotations are outside 18-28. All 14 models score 0 for the sole reference-scope anomaly. Score availability is 99.992816% of assessment grid timestamps for every model, which is not an anomaly-detection rate.

The assessment contains six anomaly IDs: id_612, id_615, id_622, id_631, id_635, id_644. Reference robust and all Isolation Forest models detected id_635; reference regime seed 42 detected none and seeds 43/44 detected id_635. Full robust and all full regime models detected id_622 and id_635. No model detected id_612, id_615, id_631 or id_644. Whole-system combined evaluation contains 362 anomaly-or-rare-event IDs; reference-scope combined evaluation contains 350. High combined scores are dominated by rare-event detection and must not be interpreted as reliable anomaly detection.

| ID | Annotated channels | Reference input coverage | Full input coverage |
| --- | --- | --- | --- |
| id_612 | 97 | False | True |
| id_615 | 97 | False | True |
| id_622 | 96 | False | True |
| id_631 | 9, 11, 12, 13, 14, 18, 19, 20 | True | True |
| id_635 | 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85 | False | True |
| id_644 | 81 | False | True |

## Calibration results

Calibration used corrected unique-ID anomaly-only event F0.5 under a 1% nominal-time false-alarm cap, with predeclared empirical quantiles, a no-alarm candidate and causal persistence 1, 3, 10. All 14 selections were jointly frozen before assessment. Thresholds, model parameters, channel panels and seeds were not changed after seeing assessment. The calibration cap is not a guarantee of assessment false-alarm rate. Annual figures slice continuous predictions without new selection or persistence resets.

| Panel | Method | Seed | Anomaly F0.5 | Detected | FP events | Persistence |
| --- | --- | --- | --- | --- | --- | --- |
| Reference | Robust | det. | 0.769215 | 2/5 | 0 | 1 |
| Reference | Isolation Forest | 42 | 0.555556 | 1/5 | 0 | 3 |
| Reference | Isolation Forest | 43 | 0.555556 | 1/5 | 0 | 1 |
| Reference | Isolation Forest | 44 | 0.555556 | 1/5 | 0 | 1 |
| Reference | PCA/K-means/LOF | 42 | 0.769213 | 2/5 | 0 | 10 |
| Reference | PCA/K-means/LOF | 43 | 0.769215 | 2/5 | 0 | 1 |
| Reference | PCA/K-means/LOF | 44 | 0.769215 | 2/5 | 0 | 1 |
| Full | Robust | det. | 0.020042 | 1/5 | 60 | 10 |
| Full | Isolation Forest | 42 | 0.769217 | 2/5 | 0 | 10 |
| Full | Isolation Forest | 43 | 0.769215 | 2/5 | 0 | 10 |
| Full | Isolation Forest | 44 | 0.769218 | 2/5 | 0 | 3 |
| Full | PCA/K-means/LOF | 42 | 0.018553 | 1/5 | 65 | 10 |
| Full | PCA/K-means/LOF | 43 | 0.018833 | 1/5 | 64 | 10 |
| Full | PCA/K-means/LOF | 44 | 0.018833 | 1/5 | 64 | 10 |

## Both evaluation scopes and event definitions

| Model | Scope | Definition | F0.5 | Detected / IDs | FP events |
| --- | --- | --- | --- | --- | --- |
| reference_robust_det | whole_system | anomaly_only | 0.357126 | 1/6 | 1 |
| reference_robust_det | whole_system | all_events | 0.975983 | 326/362 | 1 |
| reference_robust_det | reference | anomaly_only | 0.000000 | 0/1 | 1 |
| reference_robust_det | reference | all_events | 0.979127 | 320/350 | 1 |
| reference_iforest_42 | whole_system | anomaly_only | 0.500000 | 1/6 | 0 |
| reference_iforest_42 | whole_system | all_events | 0.917768 | 250/362 | 0 |
| reference_iforest_42 | reference | anomaly_only | 0.000000 | 0/1 | 0 |
| reference_iforest_42 | reference | all_events | 0.920060 | 244/350 | 0 |
| reference_iforest_43 | whole_system | anomaly_only | 0.500000 | 1/6 | 0 |
| reference_iforest_43 | whole_system | all_events | 0.890302 | 224/362 | 0 |
| reference_iforest_43 | reference | anomaly_only | 0.000000 | 0/1 | 0 |
| reference_iforest_43 | reference | all_events | 0.891980 | 218/350 | 0 |
| reference_iforest_44 | whole_system | anomaly_only | 0.500000 | 1/6 | 0 |
| reference_iforest_44 | whole_system | all_events | 0.901386 | 234/362 | 0 |
| reference_iforest_44 | reference | anomaly_only | 0.000000 | 0/1 | 0 |
| reference_iforest_44 | reference | all_events | 0.903328 | 228/350 | 0 |
| reference_regime_42 | whole_system | anomaly_only | 0.000000 | 0/6 | 1 |
| reference_regime_42 | whole_system | all_events | 0.636719 | 95/362 | 1 |
| reference_regime_42 | reference | anomaly_only | 0.000000 | 0/1 | 1 |
| reference_regime_42 | reference | all_events | 0.633694 | 91/350 | 1 |
| reference_regime_43 | whole_system | anomaly_only | 0.166662 | 1/6 | 5 |
| reference_regime_43 | whole_system | all_events | 0.834761 | 192/362 | 5 |
| reference_regime_43 | reference | anomaly_only | 0.000000 | 0/1 | 5 |
| reference_regime_43 | reference | all_events | 0.836293 | 187/350 | 5 |
| reference_regime_44 | whole_system | anomaly_only | 0.166662 | 1/6 | 5 |
| reference_regime_44 | whole_system | all_events | 0.822877 | 184/362 | 5 |
| reference_regime_44 | reference | anomaly_only | 0.000000 | 0/1 | 5 |
| reference_regime_44 | reference | all_events | 0.822530 | 178/350 | 5 |
| full_robust_det | whole_system | anomaly_only | 0.000686 | 2/6 | 3410 |
| full_robust_det | whole_system | all_events | 0.017822 | 54/362 | 3410 |
| full_robust_det | reference | anomaly_only | 0.000000 | 0/1 | 3410 |
| full_robust_det | reference | all_events | 0.016533 | 50/350 | 3410 |
| full_iforest_42 | whole_system | anomaly_only | 0.499998 | 1/6 | 0 |
| full_iforest_42 | whole_system | all_events | 0.956543 | 295/362 | 0 |
| full_iforest_42 | reference | anomaly_only | 0.000000 | 0/1 | 0 |
| full_iforest_42 | reference | all_events | 0.959489 | 289/350 | 0 |
| full_iforest_43 | whole_system | anomaly_only | 0.357141 | 1/6 | 1 |
| full_iforest_43 | whole_system | all_events | 0.935344 | 272/362 | 1 |
| full_iforest_43 | reference | anomaly_only | 0.000000 | 0/1 | 1 |
| full_iforest_43 | reference | all_events | 0.937051 | 265/350 | 1 |
| full_iforest_44 | whole_system | anomaly_only | 0.192307 | 1/6 | 4 |
| full_iforest_44 | whole_system | all_events | 0.928568 | 273/362 | 4 |
| full_iforest_44 | reference | anomaly_only | 0.000000 | 0/1 | 4 |
| full_iforest_44 | reference | all_events | 0.930959 | 267/350 | 4 |
| full_regime_42 | whole_system | anomaly_only | 0.000685 | 2/6 | 3418 |
| full_regime_42 | whole_system | all_events | 0.017782 | 54/362 | 3418 |
| full_regime_42 | reference | anomaly_only | 0.000000 | 0/1 | 3418 |
| full_regime_42 | reference | all_events | 0.016497 | 50/350 | 3418 |
| full_regime_43 | whole_system | anomaly_only | 0.000685 | 2/6 | 3417 |
| full_regime_43 | whole_system | all_events | 0.017787 | 54/362 | 3417 |
| full_regime_43 | reference | anomaly_only | 0.000000 | 0/1 | 3417 |
| full_regime_43 | reference | all_events | 0.016501 | 50/350 | 3417 |
| full_regime_44 | whole_system | anomaly_only | 0.000684 | 2/6 | 3422 |
| full_regime_44 | whole_system | all_events | 0.017762 | 54/362 | 3422 |
| full_regime_44 | reference | anomaly_only | 0.000000 | 0/1 | 3422 |
| full_regime_44 | reference | all_events | 0.016478 | 50/350 | 3422 |

## Verification and retained failures

The implementation passed 245 thesis tests. Full independent train/calibration preparation replay covered 26 group/split combinations, 144,158,400 raw values and 1,153,267,200 feature entries, with 52 saved sample plans. Assessment replay covered 47 channels, 13 groups, 143,932,800 raw values and 1,151,462,400 feature entries. Calibration execution verification covered 504 grid rows and 112 components. The final independent audit passed all 280 metric records and 280 detected/missed-ID records, full prediction and aggregation replay, and predetermined inference spots across 112 components. Inference spots are not full independent model-inference replay.

The first preparation attempt failed rolling-variance parity due to numerical cancellation; it was preserved and replaced before fitting/freezing, with unchanged test tolerances. The first calibration auditor failed the centroid-distance IQR check for full-panel group 27 in all three regime seeds. A near-constant channel 96 feature has scale about 1.33e-15, yielding standardized values around 1e14-1e15. Native library arithmetic reproduces the saved values, whereas more stable coordinate-difference arithmetic does not. A separate auditor reproduces the frozen norm/dot operation order at unchanged tolerances. This verifies execution, not numerical robustness; the original failure remains. A pre-assessment-freeze duplicate import-path metadata failure was also preserved and corrected before freeze without changing installed packages or the runtime guard. No real fit or scoring execution failure occurred.

## Compute

The fit/calibration service ran 19 December 11:18:18–12:03:39 UTC (2,721.718 seconds including checks and calibration). Actual component fit calls plus serialization totaled 77.373 seconds. Assessment scoring ran 19 December 23:53:12 to 20 December 01:47:05 UTC (about 6,833 seconds), with 6,750.150 seconds summed component score-call time. Systemd recorded 12,167.499 CPU seconds, 4.6 GiB peak memory and 0 swap for scoring. Two CPU threads were used; no GPU or additional neural training was required. Waiting between stages is excluded from training/scoring compute.

## Limitations and next research step

These are reused benchmark periods with five calibration and six assessment anomalies, three stochastic seeds, anonymized channel metadata, annotation-assisted training and target-label calibration. There is no fresh external holdout. The study changes preparation, features, detector families, score aggregation and selection together, so it does not isolate a causal benefit of small-unit normalization. Full-panel numerical sensitivity and high false-alarm rates remain material limitations. Neither high combined-event scores nor successful verification establishes the thesis F0.5>=0.85 target, deployment readiness or robust generalization.

A defensible next step is a separately declared training/calibration-only investigation of near-constant engineered-feature scaling and group score dominance, followed by a matched numerical-stability ablation. The existing frozen models/results must remain intact. Any new detector should compare against these baselines under a protocol fixed before assessment, label reused-assessment findings as exploratory, and seek genuinely new temporal or mission validation before a generalization claim. Prior fixed-mapping and PCA transfer failures do not prove every transfer method impossible; a shared channel-independent temporal representation remains a hypothesis, not a demonstrated solution.

## Reproducibility and references

- [Frozen protocol](mission2-native-baseline-protocol-2026-12-18.md) and [external evidence review](mission2-solution-research-2026-12-18.md).
- [All 280 verified metrics](tables/mission2-research-2026-12-18/verified_metrics_20261220.csv), [all 280 ID records](tables/mission2-research-2026-12-18/verified_event_ids_20261220.csv), and [joined records](tables/mission2-research-2026-12-18/verified_results_with_ids_20261220.csv). Annual and calibration detail are retained.
- [Independent assessment verification](tables/mission2-research-2026-12-18/assessment-verification.json) and [input-coverage inventory](tables/mission2-research-2026-12-18/assessment-input-coverage-20261220.json).
- [Official ESA-ADB benchmark paper](https://data.mlr.press/assets/pdf/v03-23.pdf), including the Mission2 reference panel.
- [Scikit-learn Euclidean-distance documentation](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.pairwise.euclidean_distances.html), explaining norm/dot numerical cancellation. The installed library was inspected directly during the retained diagnostic.

The historical report receipt remains marked unverified by design; the separate, later audit receipt establishes verification. Migration artifacts remain preserved; no destination-copy verification is claimed.
