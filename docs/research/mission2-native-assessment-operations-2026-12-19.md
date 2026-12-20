# Mission2 native baseline: assessment execution and verification

**20 December completion:** all 14 assessment collections finished at 01:47:05
UTC and the scoring service exited successfully. Reporting finished at 02:48:09
UTC. The frozen independent auditor passed at 05:52:14 UTC: all 280 metric/ID
records, full prediction/aggregation replay, and inference spots across 112
components. See `assessment-verification.json` in the run and its compact copy
in the research tables. Both completed services must remain stopped. The
[results report](mission2-native-results-2026-12-20.md) preserves numerical
limitations and all seeds. Earlier snapshots below are retained as history.

**23:53UTC execution update:** assessment preparation completed and its full
independent replay passed at23:52:33UTC (47 channels,13 groups,143,932,800 raw
values,1,151,462,400 feature entries). The frozen scoring-only unit was installed,
verified and started once at23:53:12UTC, initial PID285066. Inspect current service
and receipts; do not launch a duplicate foreground score stage. All14 fits and
selections remain complete, with the original fit service stopped successfully.
The subsequent report and independent results audit are still required.

**19December update:** all14 fits/selections finished at12:03:39UTC. The
original service exited successfully and remains stopped. The first independent
calibration auditor failed a group27 normalization comparison; its source,
failure and diagnostics are retained. The separately versioned execution-
faithful auditor passes all14 collections,112 components and504 calibration grid
rows with unchanged tolerances. Read the numerical qualification below.
The assessment draft was revised before its first freeze to use this auditor.
A first freeze attempt rejected duplicate local package metadata caused by
duplicate import paths; no installed package changed or data were accessed.
That draft/failure was retained, imports corrected, and11 assessment tests plus
six versioned-calibration-auditor tests passed. Use the current receipts/commands
below; older status snapshots are retained as history.

This supplements the unchanged18December frozen protocol. It does not change
detectors, inputs, sampling, normalization, thresholds, persistence or evaluation
definitions. The19December user approval covers this study on the current
machine; no new permission question is needed. Migration evidence is preserved
and destination verification remains unresolved.

As of11:45UTC on19December, the original worker is active, with12/14 panel fits
and11/14 selections complete. These counts are historical snapshots. No new
assessment observation has been materialized or scored, and the actual
calibration auditor has not run. The nine new assessment tests use synthetic
fixtures only; they supplement the earlier245 thesis tests and five calibration-
auditor tests. No detection performance is established by these checks.

## Stage order

Use the research interpreter and the same two-thread environment for every
Python command below. Check the original service through the user bus:

```bash
DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1015/bus systemctl --user show esa-mission2-native.service -p ActiveState -p SubState -p MainPID -p Result -p ExecMainStatus
```

Require all14 joint selections, a successful service exit and no runner before
the following work. A service exit at this gate is expected, not a reason to
restart it. Preserve all logs and failed audit attempts. Do not rerun the
prelaunch-only readiness checker after freeze. Use the original runner's verify
command when a fresh full verification is needed.

1. Run the existing independent calibration auditor, with a new output receipt
   and retained log. Its actual-data pass is required before assessment freeze.
2. Freeze the assessment implementation against the passing calibration audit,
   tested source hashes and original experiment freeze. Exact source and evidence
   are copied to `assessment-frozen-source`; the original snapshot is unchanged.
3. Prepare the October2001–June2003 assessment once, using frozen training scales
   and causal features. No labels enter preparation and no split-boundary history
   is borrowed. The same47 inputs and13 metadata groups remain fixed.
4. Independently replay every assessment raw value, age, count, availability mask
   and feature. The audit uses pandas alignment and direct NumPy windows, with
   unchanged rtol2e-5/atol2e-5 feature tolerances. It must pass before scoring.
5. Score all112 components from their saved models, with frozen score scaling,
   panel aggregation and selected thresholds/persistence. Group score receipts
   allow unchanged recovery; incomplete files are retained. The original model
   files are read only. No fitting or calibration is available in this stage.
6. Produce every calibration and assessment result, then independently verify
   full predictions and group aggregation, predetermined checkpoint inference
   spots, all280 corrected metric records and280 detected/missed-ID records.
   The independent metric implementation does not call EventEvaluator. Source
   and artifact fingerprints tie the audits to the actual evaluated results.

Each assessment operation holds the original study's exclusive worker lock.
Only one sequential operation should be launched at a time. The separate
`esa-mission2-native-assessment.service` candidate runs the score stage only,
with two CPU threads,8GiB memory-high/12GiB maximum, no swap and Restart=no.
Its source is included in the assessment implementation freeze. Install it only
after the independent preparation audit passes, verify installed bytes against
the frozen candidate, check resources/no worker, and start it once. It is not
configured to start at boot. The original frozen service remains unchanged and
stopped. Check exact cause and fingerprints before any interrupted-stage resume.

## Commands after their preceding gates pass

Every command requires this environment prefix:

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 /home/k_faz/miniforge3/envs/esa-thesis/bin/python
```

Append the relevant invocation below to that interpreter command. Redirect both
streams to a new stage-specific log under
`outputs/mission2-research-20261218/logs/`; never overwrite an earlier failed log.

```text
scripts/research/verify_mission2_native_calibration_v2.py --output results_longrun/mission2_native_20261218_v1/calibration-verification-v2.json

scripts/research/mission2_native_assessment.py freeze --calibration-audit results_longrun/mission2_native_20261218_v1/calibration-verification-v2.json --tests docs/research/tables/mission2-research-2026-12-18/assessment-tests-v3-20261219.json

scripts/research/mission2_native_assessment.py prepare

scripts/research/verify_mission2_native_assessment.py preparation --output results_longrun/mission2_native_20261218_v1/assessment-preparation-verification.json

scripts/research/mission2_native_assessment.py score

scripts/research/mission2_native_assessment.py report

scripts/research/verify_mission2_native_assessment.py results --output results_longrun/mission2_native_20261218_v1/assessment-verification.json
```

The report writes280 records:14 collections × two definitions × two scopes ×
five periods (calibration pooled; assessment pooled,2001,2002,2003). Annual
results slice the continuous fixed prediction; they do not reset persistence or
reselect settings. Reference-scope excluded annotation rows remain neutral.
Unavailable scores remain in the period denominator. Duration coverage and
alarm durations are reported separately from event-ID detection.

The report receipt is explicitly unverified until the final auditor passes.
Predictions and aggregation are replayed in full; checkpoint inference uses
predeclared chronological/month-boundary spots and is not full neural/model
inference replay. No additional fitting compute is introduced by this stage.

## Numerical qualification retained alongside execution verification

The original auditor independently used direct coordinate differences for
centroid distances. Three full-panel regime components (group27,seeds42/43/44)
failed the training-distance IQR check at its unchanged rtol2e-5/atol1e-6.
The other36 full-panel regime components passed. In group27, channel96's
trailing-standard-deviation feature has a training normalization scale around
1.33e-15, resulting in some standardized values around1e14–1e15. The native
library reproduces every saved part-location/scale in this diagnostic exactly.
Its distance arithmetic and a direct coordinate-difference calculation are
sensitive to floating-point rounding; neither this reproduction nor a passing
execution audit establishes numerical robustness of these models.

The [official scikit-learn distance documentation](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.pairwise.euclidean_distances.html)
describes the norm/dot distance formula and its cancellation risk. The installed
library source was inspected directly. Version2 independently implements that
same float64 operation order without calling the production model/scoring or
library distance wrapper. Six synthetic tests include a large-offset case that
matches native arithmetic while explicitly failing the more stable formula.
Every original grid, saved tensor/model/normalizer and threshold remains
unchanged. All14 execution audits then passed; the original direct-difference
failure is not relabeled a pass and remains part of the final limitations.

Evidence: `calibration-verification-failure01.json`,
`calibration-normalization-diagnostic-20261219.json`,
`calibration-verification-v2.json`, and retained logs under the study namespace.
The original auditor/source snapshot and pre-assessment draft are preserved.
Any numerical-stability repair to the detector itself would require a separately
declared experiment; it is not silently applied here.

Only then prepare verified W&B evaluations, the academic report, additive
approved workbook sheets, compact source/result Git publication and essential
GitHub Release backup with fresh-download checksum checks. Report all seeds and
failures, input coverage versus detection, target-training/annotation use,
benchmark reuse, five calibration/six assessment anomalies and measured compute.
Passing synthetic tests or calibration does not establish a validated Mission2
detector or robust generalization.
