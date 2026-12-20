# Mission2 training/calibration diagnostic results

The saved native models have a concrete conditioning problem and concentrated
calibration-score dominance. This is evidence for a controlled follow-up, not
evidence that a correction improves anomaly detection. No new models were fit,
and the diagnostic did not read assessment data or annotations.

The [read-only protocol](mission2-native-diagnostic-protocol-2026-12-20.md)
covered all 14 panel collections and 112 group components. Its four synthetic
tests passed. The diagnostic completed on 20 December at 12:04:51 UTC.
Independent verification passed at 17:44:56 UTC: all 14 saved calibration pool
hit counts, group27 dominance on every threshold hit in the four collections
below, seven training-feature checks, and all 389 recorded input hashes.

| Collection | Strict calibration threshold-hit timestamps | Uniquely dominated by group27 |
|---|---:|---:|
| Full robust, deterministic | 3,273 | 3,273 |
| Full regime, seed42 | 3,264 | 3,264 |
| Full regime, seed43 | 3,266 | 3,266 |
| Full regime, seed44 | 3,267 | 3,267 |

These are pre-persistence pointwise score counts at the original selected
thresholds. They are not event detections, nominal false-positive rates or
channel localization. Group27 contains channels96,97,98; group dominance alone
does not identify which member causes an alarm.

Channel96's window-standard-deviation feature has a saved scale of approximately
1.33e-15. In the robust model's sampled training rows its standard deviation is
approximately 0.01394 and its maximum standardized magnitude is 1.476e15.
The six stochastic full-panel models show the same tiny scale, with maximum
magnitudes between 1.854e14 and 1.338e15. This is not a generally justified
reason to round every small physical-unit scale to one: unit invariance and
the variability of each engineered feature still matter.

The first independent-verifier attempt failed because its code incorrectly
asserted that group27 contained only channel96. The failed source, log and
receipt are preserved under `outputs/mission2-native-diagnostics-20261220`.
The replacement resolves the channel-major feature index from saved metadata,
checks the feature identity, and passed six tests for indexing, reordering,
duplicates and missing labels. The second real-data verification used unchanged
numerical tolerances. No frozen experiment file or detector was changed.

Evidence: [verification receipt](tables/mission2-research-2026-12-18/diagnostic-verification-20261220.json),
[failure receipt](tables/mission2-research-2026-12-18/diagnostic-verification-failure-20261220.json),
[indexing checks](tables/mission2-research-2026-12-18/diagnostic-verifier-index-tests-20261220.json).
Full diagnostic output remains under
`results_longrun/mission2_native_diagnostics_20261220`.

Next specify a matched study that separates numerical scaling changes from
group-score aggregation changes using training/calibration evidence only.
Test near-constant engineered features, unit changes, offsets, causality and
missingness before any fitting. Preserve all original models and report all
seeds/failures. This diagnostic neither starts nor authorizes new training.
The already reused assessment interval cannot provide fresh independent
validation of a later method. The objective of a usable Mission2 detector
remains open.
