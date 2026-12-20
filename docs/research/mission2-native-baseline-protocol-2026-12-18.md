# Mission2 native baseline: preparation-stage protocol

Status: fit/calibration implementation and service candidate complete;
full independent preparation verification and245 tests passed;
current-machine authorization pending; **not frozen, not launched**.
Read `mission2-solution-research-2026-12-18.md` for the evidence and limitations.
No changes to previous protocols, services or model weights are authorized by
this document. Output namespace reserved: `results_longrun/mission2_native_20261218_v1`.

## Question and comparisons

Can correct small-unit normalization, metadata-group modeling and chronological
calibration produce useful true-anomaly detection on Mission2? Establish this
before another neural or transfer campaign. A target-trained detector is allowed
by the user's18December instruction; it must not be called source-only transfer.

Two fixed input arms: official channels18–28 and all47 metadata `Target=YES`
channels. Use all members of each group present in each arm, without correlation-
or assessment-based representative selection. Score every target channel; report
group/channel attribution descriptively. Whole-system assessment always counts
all eligible anomaly IDs. The reference-panel scope is an additional diagnostic.

Initial CPU candidates (14 panel-model collections total,112 group components):

| Method | Configuration | Fits |
|---|---|---:|
| Robust temporal/relational baseline | Deterministic robust standardized level/change and within-group residual scores | 2 panels |
| Windowed Isolation Forest | 200 trees, max_samples256, seeds42/43/44, training windows only | 2 panels ×3seeds |
| Group operating-regime baseline | Per-group PCA retaining95% training variance, K-means8 centers, LOF20 neighbors with novelty scoring, seeds42/43/44 | 2 panels ×3seeds |

Reference and full arms contain3 and13 metadata groups respectively. Each of the
seven recipes is fitted separately in each arm, yielding16 deterministic,
48 Isolation Forest and48 regime group components. Report collections/14 as the
user-facing progress count and separately disclose component counts and compute.

These are controlled adaptations of method families, not exact reproductions of
external reported scores. PCA here is fitted on Mission2 training and does not
claim cross-mission alignment. RecurRef test-selected thresholds/rules are not
imported. No ensemble is selected after assessment. The executable feature,
score and selection definitions below must be frozen before any real-data fit.

## Data and preparation

- Keep the existing dataset v1; record all source hashes. Training:2000.
  Calibration:January–September2001. Assessment:October2001–June2003. These
  reused periods are fixed for comparison, not newly untouched holdouts.
- Use an18-second grid and only observations at or before each grid timestamp.
  A held finite value expires after600seconds. Keep a mask, age, raw count and
  finite count. No backward fill, future interpolation, label-driven alteration
  or global complete-window intersection across all47 channels.
- Preserve float64 raw scaling calculations. Every positive nominal-training IQR
  is a valid scale even below1e-8. Zero-IQR nonconstant channels use nominal
  standard deviation. Exact constants retain a separate departure indicator;
  no channel is dropped because of small units or assessment variance.
- Causal windows:64 grid steps (19.2minutes of bin support;18.9minutes between
  first/last sample timestamps), prediction at the final timestamp. No history
  is borrowed across split boundaries. A group's first63 rows are unavailable.
  Require a complete finite window within each group; other groups continue
  independently. No available group means no alarm, and missing coverage remains
  in the whole-period denominator rather than being dropped.
- Exclude training windows overlapping true-anomaly or communication-gap
  annotations, across the mission, with a600second post-event exclusion margin
  to prevent stale annotated values entering nominal training. A time bin is
  excluded if it touches such an interval; the64-step eligibility window must
  contain no excluded bin. Values themselves are unchanged. Retain rare-event
  windows as benign operating-state evidence.
  This is annotation-assisted preparation and differs from earlier studies that
  excluded all annotated events. No calibration/assessment labels fit a detector.
- Bound fitting to at most50,000 eligible training windows per group,
  using each declared seed; for neighborhood computations use at most10,000
  training references per group. Sampling must be saved/replayed. No silent
  fitting fallback when a group has insufficient samples.
- Command-context/latency features are a later declared ablation, not an implicit
  alarm suppression rule in this initial comparison.

## Executable features, models and scores

Eight features per channel, in channel-major order: standardized endpoint level,
endpoint minus first-window level, trailing mean, trailing standard deviation
(ddof0), endpoint minus contemporaneous within-group median, log1p finite-sample
age in seconds, log1p raw observations in the last18seconds, and an exact-constant
training-channel departure indicator. The raw grid also retains finite counts
and availability for auditing. Numeric features are saved as float32 after
float64 calculations; trailing variance uses a local two-pass centered calculation
in bounded chunks, avoiding subtraction of cumulative second moments. Every
valid feature must remain finite. No clipping or
test-derived channel exclusion is used.

Sampling uses sorted eligible indices. The deterministic method uses evenly
spaced indices when above the50,000 cap. Stochastic methods use seed
`base_seed + 1000*metadata_group`; base seeds are42/43/44. Save every index.
Fewer than500 eligible group windows fails the study rather than changing the
panel or sampling rule. Feature median/scale are fitted on that sample using the
same unit-invariant rule as raw scaling.

Use the first80% of a seeded permutation for detector fitting and the remaining
20% for training-score normalization; deterministic method uses chronological
sample order. Require at least100 normalization windows. These are training
subsets, not additional independent validation. The regime LOF reference is at
most the first10,000 fitting indices; its normalization queries are disjoint
from its reference observations. Temporal windows can overlap, a limitation
that remains even with disjoint row indices.

- Robust method: maximum absolute standardized feature value.
- Isolation Forest:200 trees, max_samples=min(256, fitting rows), automatic
  contamination setting, two CPU jobs; anomaly score is negative score_samples.
- Regime method: full-SVD PCA retaining95% variance; K-means8 centers,
  n_init10, max_iter300, Lloyd algorithm; novelty LOF20 neighbors. Fail if fewer
  than8 distinct fitting representations. Standardize negative LOF score and
  nearest-centroid distance on disjoint training normalization rows, then blend
  0.7/0.3. PCA has no whitening and no assessment-selected dimension count.

Standardize each group's raw detector score using its training normalization
subset. Apply `max(0, standardized_score, 100*constant_departure)` identically
to all methods. The explicit departure guard avoids relying on trees/PCA to
learn a feature that never changed during nominal training; it is part of the
calibrated score, not a bypass of the false-alarm cap. Combine available group
scores by maximum. No learned ensemble weights or assessment-driven channel votes.

## Calibration and assessment gate

Freeze every detector before calibration; calibrate thresholds/postprocessing
using the corrected event-ID evaluator, anomaly-only primary objective and a
1% nominal-time false-positive cap. Do not substitute pointwise F0.5, per-channel
annotation counts or per-detected-segment precision. Keep rare annotations
neutral for false-alarm evaluation as the evaluator specifies.

Threshold candidates are empirical quantiles of finite calibration scores at
0.90,0.95,0.97,0.98,0.99,0.995,0.9975,0.999,0.9995,0.9999,1.0, deduplicated.
An additional null threshold represents always-no-alarm, including on assessment.
Compare causal consecutive-exceedance persistence1,3,10 samples. Use strict
score>threshold; never backfill the earlier exceedances or bridge future gaps.
Ties prefer less nominal false-positive duration, then higher threshold (null
ranks as infinity), then smaller persistence. The cap uses nominal-time FPR,
not total alarm fraction. Include the no-alarm candidate so an infeasible cap
never triggers an unannounced relaxation. Record
all grid rows and flag calibration failure when no candidate detects an anomaly
under the cap. Jointly freeze all14 selections before any new assessment scores.

Report all seeds, full-period and annual results, both event definitions and
both whole-system/reference scopes, duration-based nominal FPR, false alarms/day,
prediction coverage, and detected/missed IDs. A panel cannot earn whole-system
credit merely because input coverage overlaps an annotation. No blind reference
to a high all-event score as evidence of anomaly detection.

Reporting definitions are anomaly-only and anomaly-plus-rare-event. Whole-system
scope includes every supplied annotation ID in the period. Reference scope marks
annotation rows outside channels18–28 as out-of-scope/neutral, retaining their
intervals when calculating nominal time, as in the previous corrected reports.
It evaluates unique IDs from in-scope rows, not their channel-instance count.
The same prediction is used in both scopes. Report calibration's full period
(56 metric records:14 models ×2 definitions ×2 scopes), and assessment's pooled
period plus its2001,2002,2003 portions (224 records). Expected total is280 metric
records and280 detected/missed-ID records. Annual results are descriptive;
they do not authorize a new per-year threshold.

Primary feasibility gate for considering a larger neural study: at least one
method detects a calibration anomaly within the1% cap; failure stops progression
for diagnosis rather than tuning on assessment. This gate is not evidence that
the thesis target or robust generalization has been achieved. Retain all methods'
assessment results once assessed; do not publish only the best seed.

## Required before launch

1. Resolve the current-machine migration exception for this new study; preserve
   migration evidence and never claim destination verification without running it.
2. Complete: executable feature/scoring/selection specification and245 tests,
   including synthetic constant-channel faults and scaling-unit invariance.
3. Complete: independent full train/calibration replay, masks, nominal eligibility,
   metadata groups and52 sampling plans; no assessment preparation or detector fit.
4. Freeze source, settings, dependencies, service, all raw inputs and preparation
   hashes. Verify resources and no competing research worker, then start exactly
   one sequential service. Do not alter frozen settings to recover failures.
5. Before publication independently verify every selection, full predictions,
   corrected metrics and ID sets. Publish reports and backups only with accurate
   status; test-set reuse and small anomaly counts remain explicit limitations.

## Operation and recovery

Candidate unit: `scripts/research/esa-mission2-native.service`; it is not installed
or enabled yet. It limits the process to12GiB RAM with no swap, two BLAS/OpenMP
threads, no automatic restart, and holds an exclusive worker lock. The machine
has sufficient free RAM/disk for the candidate at the checked snapshot; its
nearly full system swap is not evidence that these future fits are running.

`mission2_native_runner freeze` refuses without explicit current-machine
authorization, a passing independent preparation receipt, exact source/data
fingerprints and a fresh-process runtime inventory. Freeze also records the
candidate service. Verify installed unit equality before starting it.

The runner saves a model and sample-index receipt after each group fit, and a
separate calibration-score receipt. Resume validates completed artifacts and
uses those checkpoints. An interrupted unfinished sklearn fit has no partial
optimizer checkpoint: only that unfinished group is restarted with the same
seed/settings; incomplete files and failure logs are retained. Completed model
collections also fingerprint their component models. No completed service is
repurposed and no frozen settings are changed to bypass a failure.

The service stops after jointly freezing all14 selections. Independent grid/
selection verification and a separately recorded assessment preparation gate
must precede assessment. Read-only verification/publication scripts may be added
without changing frozen detector code or model settings; assessment must invoke
the frozen feature/model/prediction functions. It must not extend fitting or
retune thresholds. The experiment is not complete at this service's exit.

Preparation currently completed:104 raw-file fingerprint matches,47 training-
only descriptive channel profiles,16 independently matched annotation-coverage
sets, full training/calibration materialization and synthetic detector/runner
tests. Independent full preparation replay passed all26 group/split combinations,
144,158,400 raw-value cells and1,153,267,200 feature entries, including explicit
missing rows. Every group has1,700,693 eligible training windows; each planned
sample is capped at50,000, and all52 distinct group/seed plans are recorded.
All245 thesis tests pass. Runtime/service freeze,
current-machine authorization and all14 actual fits remain outstanding.

## Pre-freeze preparation failure retained

The first full independent replay rejected group5 training features because the
initial cumulative second-moment variance lost precision after large earlier
observations. Its maximum mismatch in the failing chunk was0.00213685. The
rtol2e-5/atol2e-5 audit limits were not relaxed. That preparation, source snapshot,
log and failure receipt are preserved under the new study directory. No detector
fit, experiment freeze or assessment had occurred.

The replacement computes centered variance separately within each trailing
window. Regression tests include a large historical prefix followed by nearly
constant windows, complete-feature invariance under changes in physical units,
causality, unchanged completed checkpoints on resume, corruption detection and
rejection of a training sample set that differs from the independent audit.
The rebuilt train/calibration preparation passed full independent replay with
unchanged tolerances. Receipt: `results_longrun/mission2_native_20261218_v1/preparation-verification.json`.
The failed attempt remains preserved as `prepared_attempt01_numerical_variance`.

Operational note: this desktop shell inherits a separate D-Bus session. Query
the existing user service manager with
`DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1015/bus systemctl --user ...`.
An initial query to the inherited desktop bus failed; the direct user-bus query
confirmed the historical services disabled/inactive and the new unit absent.
No systemd manager, driver or package was restarted or changed.
