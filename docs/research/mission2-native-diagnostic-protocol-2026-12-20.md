# Mission2 native baseline: training/calibration diagnostics

This is a read-only follow-up to the completed native baseline. It investigates
the numerical instability already observed during calibration verification and
the effect of maximum aggregation across metadata groups. It is not a new model
fit, threshold search, channel selection or assessment experiment.

Use only the original saved models, sampled training features, calibration
group scores and calibration-selected thresholds. Include all 14 collections
and all 112 components. Do not read assessment arrays, predictions, metrics or
labels. Preserve every frozen source, model and output. Write new diagnostic
artifacts under `results_longrun/mission2_native_diagnostics_20261220`.

For every training feature, report the saved location/scale, sampled standard
deviation, scale-to-standard-deviation ratio (undefined for exact constants),
maximum standardized magnitude and channel/feature identity. Report the saved
regime part normalizers and score normalizers without replacing them. These
summaries describe conditioning; they do not justify a universal scale floor.

For calibration scores, report group availability, positive maximum-score
dominance, score quantiles and contributions to strict hits above the already
selected threshold. Split tied maxima equally across the tying groups. Report
positive maxima separately from zero-score ties. These are pointwise score
diagnostics before persistence, not event detection, false-positive rates or
localization. Do not optimize the threshold or use labels to choose groups.

Before execution, test tie handling, unavailable groups, zero maxima and the
no-alarm threshold using small synthetic arrays. Record the diagnostic source,
protocol and input hashes, both completed service states, and process/resources.
Run one read-only diagnostic process. Record its actual completion and retain
any failure. The original source and artifact hashes must remain unchanged.

After the diagnostic evidence is reviewed, specify any proposed numerical
stability ablation as a new, matched protocol. Test invariance to unit changes,
near-constant engineered features, offsets, causality and missingness before
fitting. Preserve all old models. A numerical correction is not proof of better
anomaly detection. Because this benchmark has already been assessed, later
results on the same interval are exploratory; new held-out evidence is needed
for a credible generalization claim. This document does not authorize or start
new training, and it does not claim migration destination verification.
