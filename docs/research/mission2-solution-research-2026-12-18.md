# Mission 2: evidence review and route to a usable detector

**20 December verified result:** the approved native study completed all 14
fits/selections and 112 components. Independent assessment verification passed
all 280 metrics and event-ID records at 05:52:14 UTC. The best reference
Isolation Forest results detect only 1/6 systemwide anomalies; every model
misses the sole reference-panel anomaly, id_631. Full robust/regime models
detect 2/6 with over 3,400 false alarm events. This establishes a reproducible
baseline, not a satisfactory Mission2 detector. Read the
[complete results and limitations](mission2-native-results-2026-12-20.md).
Publication is underway; no new model fitting has begun. Older readiness and
approval statements below describe historical stages, not current blockers.

**19December,23:53UTC execution update:** full independent assessment preparation
passed all47 channels/13 groups,143,932,800 raw values and1,151,462,400 feature
entries. The separately frozen scoring-only service started at23:53:12UTC after
installed-unit, resource and duplicate-worker checks. All14 fits and selections
were already complete; this stage only applies their saved models and rules.
Performance verification and publication remain pending. The numerical-sensitivity
limitation below remains; no frozen detector or threshold was changed.

**19December,17:47UTC execution update:** all14 panel fits and selections are
complete and jointly frozen; the original service stopped successfully at12:03UTC.
Independent calibration verification covers112 components and504 grid rows.
The first direct-distance auditor found a numerical-sensitivity issue in metadata
group27 for all three full-panel regime seeds. A separately versioned auditor
reproduces the frozen library arithmetic at unchanged tolerances; the original
failure remains a limitation. No detector, threshold or normalization was changed.
Assessment implementation tests and its separate source/runtime freeze passed;
causal assessment preparation has started. Full preparation/assessment verification
and publication remain outstanding. Read the current handoff and
[assessment operations record](mission2-native-assessment-operations-2026-12-19.md)
for exact evidence and the numerical qualification. Older status paragraphs below
describe earlier checkpoints and do not establish current running status.

**19 December execution update:** the user explicitly approved this14-model
study on the current machine, extending the earlier migration exception.
Authorization is recorded separately in the study directory. Fresh raw/prepared
fingerprints, source/runtime, resource and duplicate-worker checks passed.
The final freeze and fresh-process verification passed; the sole service started
at12:18:18 CET on19December. It begins with full fingerprint checks before fitting;
inspect the current handoff, logs and artifacts for completed-fit counts.
Historical pending-approval statements below describe18December.
GPU use is permitted if needed; these tested baseline implementations use CPU.
Migration artifacts remain preserved and destination verification is unresolved.

## Decision and current status

The next step should be a Mission2-specific baseline, starting with the official
channels18–28 reference panel and extending to all47 target channels through
their metadata groups. Transfer remains a research option; our failed fixed
channel mapping and PCA experiments do not establish that every form of transfer
is impossible. A target-trained control is necessary before spending another
large budget on transfer architectures.

This review has **not produced a newly validated Mission2 detector**. Completed
work comprises primary-source research, pinned GitHub code inspection, local
input verification, training-only profiles, independent annotation-coverage
checks, a historical-scaler diagnostic, and an implemented and tested native
baseline pipeline. Full independent preparation replay and245 tests passed;
the new study awaits current-machine authorization and its final freeze.
No third-party training code was executed, no packages/drivers were installed,
and no completed service was restarted. Research snapshots are local evidence,
not endorsements or independently reproduced external scores.

The user authorized this investigation on18December2026, including a separate
Mission2 model if needed. Automation `mission-2-model-research-and-validation`
is active every three hours, including healthy-progress reports. Migration
destination verification remains unresolved; no destination-verification claim
is made. Before new fitting, resolve whether the earlier current-machine
exception also covers this study, then complete and freeze its executable
protocol. Read-only research and implementation can proceed meanwhile.

## The reference point: channels18–28

The [official ESA-ADB paper](https://data.mlr.press/assets/pdf/v03-23.pdf)
defines Mission2's lightweight panel as channels18–28. Its Mission1 panel is
41–46; our historical40–47 panel was a project-specific extension. The panel is
a starting benchmark, not an assertion that these sensors have the same physical
meaning as Mission1's channels. In Table19, Mission2 anomaly-only event F0.5 is
near zero for the original baselines, despite much higher combined anomaly/rare
event scores. The paper's narrative anomaly count and some table denominators
also differ; use the precise local dataset version and ID inventory when
reproducing a result.

The verified local metadata places all11 reference channels in `subsystem_1`:

| Channels | Metadata group | Disclosed physical unit |
|---|---:|---|
| 18–20 | 5 | Blank |
| 21–24 | 2 | `physical_unit_9`, anonymized |
| 25–28 | 1 | Blank |

All11 are target channels in our v1 metadata. The public data do not establish
which are temperature, power, or particular spacecraft components. Neither
channel numbering nor statistical similarity licenses those physical claims.

Training/calibration annotations provide the following **coverage, not detection**:

| Panel | Inputs | Training2000 anomaly IDs covered / all | Calibration Jan–Sep2001 anomaly IDs covered / all |
|---|---:|---:|---:|
| Official reference18–28 | 11 | 15/21 | 4/5 |
| All Mission2 target channels | 47 | 21/21 | 5/5 |
| Historical mapped transfer base | 8 | 6/21 | 1/5 |
| November representative expansion | 26 | 21/21 | 4/5 |

The reference panel was selected from the external benchmark, before this audit;
it was not optimized from these counts. No assessment annotations entered this
new coverage analysis. Whole-system assessment must retain anomalies outside a
panel, rather than silently excluding them to improve a score.

Evidence: [initial coverage audit](tables/mission2-research-2026-12-18/reference-panel-audit.json)
and [independent datetime/input/profile audit](tables/mission2-research-2026-12-18/independent-input-profile-audit.json).
The latter matches all104 previously fingerprinted Mission2 raw/metadata files,
independently reproduces all16 category/split/panel ID sets, and profiles all47
target channels using values from2000 only. Full pickle deserialization is
unavoidable; values are restricted before computing statistics.

## A concrete problem in our previous preparation

The official reference channels are heterogeneous even within one subsystem.
For training2000, channels21–24 repeat their previous value about83.6% of the
time, whereas25–28 repeat only about0.5%. All have median raw spacing18seconds.
The latter group's nonzero IQRs are approximately1.26–1.89×10^-12. Those are
small numerical units, not evidence that the channels are uninformative.

Our historical `RobustChannelScaler` substitutes scale1.0 whenever IQR<1e-8.
The saved checkpoints confirm scale1.0 for channel27 in allnine November
Mission2 models, and additionally channel26 in the three expanded models.
Consequently their normalized variation remains around10^-12 instead of order1.
This is a defensible preprocessing weakness to test. It is **not a causal proof**
that correcting it solves detection, and does not explain the separate source-
scaling saturation on the different channels used in December's PCA transfer.

Evidence: [checkpoint scaler audit](tables/mission2-research-2026-12-18/historical-scaler-audit.json).
Historical code/checkpoints remain unchanged. New isolated preparation utilities
preserve every positive IQR in float64, distinguish exact constants, and forbid
fallback to annotated rows when nominal samples are insufficient. Tests check
invariance when numerical units are multiplied by10^-12.

## What other work actually demonstrates

This is a targeted review of official resources, Kaggle solution reports, recent
papers and public implementations—not an exhaustive claim about every source.
Scores below are authors' reports, not locally reproduced results. Different
event definitions, periods, dataset versions and metrics prevent a leaderboard
comparison. Repository commit identifiers and acquisition hashes are retained in
the source inventory.

| Source | Relevant evidence | Limitation and useful next step |
|---|---|---|
| [Kaggle official final solutions](https://ai4gs.space-codev.org/esa-adb/competitions/) | Winning methods combine statistical thresholds, Telemanom errors and ensembles. | These are Mission1 challenge results, not proof of Mission2 transfer. Borrow controlled statistical baselines, not headline scores. |
| [Pablo Verde solution](https://ai4gs.space-codev.org/esa-adb/papers/PablovVerde.pdf) | Dynamic IQR thresholds on residuals. | Its centered window uses future context. A causal adaptation requires a separately declared implementation. |
| [Hierarchical ensemble, Allegrini/Pompei](https://arxiv.org/abs/2605.06681) | Shapelet/statistical features and model ensembles. | Mission1-specific engineering; not a Mission2 success demonstration. |
| [Alcarria et al., structure-aware EVT](https://arxiv.org/abs/2609.10017) | Mission2 PCA/K-means/LOF-style regime scoring and adaptive thresholds; reported cumulative F0.5=0.698. | Combined events and a different monthly updating protocol. Complete-dataset characterization and annotation-informed short-event preservation complicate a strict label-free interpretation. Reimplement a causal, train-only regime baseline; do not copy assessment-informed preparation. |
| [JSempereH implementation](https://github.com/JSempereH/ESA-ADB-anomaly-detection/tree/809b32c205a65f0ff5cbc5f12685087e377e0102) | Broad reproducible-looking baseline infrastructure and monthly comparisons. | Inspected evaluator counts annotation rows and detected segments instead of our unique-ID event convention. High published repository scores are not metric-equivalent. Source ideas require our evaluator and causal preparation. No exact equivalence to the preceding paper is established. |
| [RecurRef-AD](https://github.com/jirungx/RecurRef-AD/tree/8eef53f9a2a1253414b1311087e886eda77bb7d7) | Expected-output file reports M2 anomaly-only F0.5=0.57579, 3/6 IDs detected, using reference-window distances. | Configuration explicitly identifies test-based exploratory design selection and no independent validation. Different dataset version too. Interesting memory/recurrence hypothesis, not a validated solution or a threshold recipe to import. |
| [Cross-mission AE repository](https://github.com/shataksha45-shiiii/esa-adb-cross-mission/tree/88640118c1afc8ab51235b647d2cbe635fdd5123) | Shared univariate encoder avoids requiring fixed matching channel counts. | Target normalization/calibration is adaptation; anomaly-only performance remains weak. Supports an architecture direction, not successful unchanged-source transfer. |
| [TGDN/Capstone](https://github.com/shreyaskodithyala2/Capstone/tree/a9e9ee2686ad63e47c658836daea54806f439513) | Graph/time-series modeling, observation counts/age and command context; README advertises high M2 event scores. | Inspected instructions use lightweight panels, mission-specific settings and allowed latency. No independently checked M2 prediction artifacts or anomaly-only headline were established. Useful raw-availability features, unverified performance. |
| [DP-MSFF-Net](https://www.mdpi.com/2226-4310/13/11/1051) | Group-based ConvLSTM/CNN; reported full M2 combined-event F0.5=0.326. | Code not publicly supplied; anomaly-only supplement could not be retrieved. Cannot assert a verified true-anomaly solution. Group-based modeling is relevant. |
| [SMED PHM2025](https://papers.phmsociety.org/index.php/phmap/article/download/4465/phmap_2025_4465) | Similarity-search alternative. | M2 lightweight anomaly-only F0.5 is0 in its table. Subsequent [SMED/QGPR code](https://github.com/Alessandro-Lucchetti/esa-adb-benchmarking/tree/ba095353913465c9974c3999ad26fdb3ca93cef9) reports primarily M1 work; do not transplant its numbers to M2. |
| [Deployable detection benchmark](https://arxiv.org/abs/2607.07335) | Supervised CNN/GNN and unsupervised baselines, including M2. | Supervised label use, aggregate event reporting and metric conventions need reconciliation before comparison; not demonstrated M1→M2 transfer. |
| [Adaptive federated learning](https://www.publications.scrs.in/chapter/pdf/view/652) | Explicitly uses M2 channels18–28 and reports strong personalized classification. | Supervised overlapping-window classification with stratified splits. Its F0.5 is binary classification, not our corrected chronological event-ID measure; not evidence of solving this task. |
| [Zero-shot TSFM repository](https://github.com/niwhashini/Zero_Shot_TSFMs_on_ESA-ADB/tree/bc7963f339212c67a5bd292e7ef564e04816b961) | Foundation-model candidate implementations. | Inspected metric path fits thresholds on test scores, uses test variability for channel filtering, and can pad/truncate score mismatches. It cannot serve unchanged as our strict transfer baseline. |

Additional discovery included MSTF-AD, hitshrink, matrix-profile repositories,
PHAD and an incremental-online-learning proceedings entry. No extra verified,
directly comparable Mission2 anomaly-only solution was established from them.
The PHAD preview and inaccessible supplementary material remain evidence gaps,
not negative results. Kaggle discussion-page access was incomplete; the official
organizer's published solution papers supplied the auditable competition record.

The strongest apparent anomaly-only result found, RecurRef-AD, is expressly
post-hoc. This suggests patterns may be detectable; it does not establish that
the same performance survives settings chosen without assessment feedback.
Likewise, high combined-event performance is not interchangeable with reliable
true-anomaly detection on Mission2's small anomaly inventory.

## Execution route

1. **Establish an honest Mission2 baseline.** Use18–28 as the fixed reference and
   all47 target channels for the whole-system arm. Preserve metadata groups;
   retain low-amplitude channels and observation availability. First compare a
   robust statistical detector, windowed Isolation Forest, and a group-based
   operating-regime detector. These are cheaper diagnostics than another large
   Transformer campaign and can expose whether representation/scaling is the
   immediate obstacle.
2. **Use benign operating modes as training evidence.** For an anomaly-focused
   detector, predeclare whether rare events remain in normal training, rather
   than treating every unusual but benign mode as a fault. True-anomaly labels
   may exclude training intervals; label use must be disclosed. Do not edit raw
   values using labels or automatically suppress every alarm near a command.
3. **Retest a grouped Transformer only after preparation is validated.** The
   existing baseline already uses Transformers. Compare any new neural model
   against the cheap baselines on identical inputs, periods and alarm rules.
4. **Transfer a temporal representation, not an assumed sensor identity.** A
   channel-independent shared encoder with mission-specific scaling/aggregation
   is a plausible later experiment. Compare source-only use, explicitly labeled
   target adaptation, and target-trained control. Do not claim that generic PCA
   creates equivalent physical sensors across missions.

The first executable study design is in
[the baseline protocol](mission2-native-baseline-protocol-2026-12-18.md).
It is a preparation-stage design, not a frozen or running campaign. All final
settings, source/data/runtime checks and selection gates must exist before fits.
No ETA is asserted and successful detection is not promised in advance.

## Implemented comparison, still before model fitting

The new implementation compares a robust statistical detector, windowed
Isolation Forest, and a PCA/K-means/LOF operating-regime detector on the official
11-channel panel and all47 targets. This is14 panel-model collections, comprising
112 group components, with all stochastic seeds42/43/44 retained. It is a
Mission2-trained control, not a successful Mission1 transfer claim or an exact
reproduction of external authors' scores.

Training2000 and calibration January–September2001 have been materialized from
raw observations. Causal64-step features retain standardized levels, changes,
local mean/variance, group residuals, observation age/count and constant-channel
departures. Raw and feature scales preserve tiny positive IQRs. Training excludes
true-anomaly intervals plus a600second stale-observation margin; rare events
remain benign training evidence. All annotation use is explicit. Thresholds use
whole-system, anomaly-only corrected F0.5 under a1% nominal-time calibration FPR
cap. All14 selections must be frozen before assessment; missing coverage remains
in the evaluation period, and all seeds/failures are reported.

The full245-test thesis suite passed, including synthetic fitting/checkpoint
recovery, changed sample-plan rejection, corrected evaluator parity, causal
features and invariance under changes in physical units. Synthetic fixtures do
not count as any of the14 real-data fits.

The first full preparation audit caught numerical cancellation in the initial
rolling-variance calculation. Its preparation, source snapshot and failure log
are preserved. A local two-pass variance calculation replaces the cumulative
second-moment subtraction; an adversarial large-prefix/flat-window regression
passes. The independent replay retains its original rtol2e-5/atol2e-5 limits.
This correction happened before any freeze or real detector fit.

The replacement preparation now passes all26 group/split checks:144,158,400 raw
value cells, all observation ages/counts/availability flags, training masks and
1,153,267,200 feature entries including missing rows. All104 raw fingerprints
match. The52 distinct group/seed sampling plans are also independently recorded
and enforced by the runner. Every group has1,700,693 eligible training windows,
with a predeclared50,000-window fitting cap. This verifies preparation, not
anomaly-detection performance.

The candidate service is checked but uninstalled. It saves each group model and
calibration-score receipt, rejects changed artifacts, and stops after the joint
calibration freeze. Independent inference/selection verification, assessment,
all280 planned metric/ID records, and verified publication remain subsequent
work. Five calibration and six previously used assessment anomalies, target
annotation use and only three stochastic seeds limit any resulting claim.
No current-machine permission for this new study or migration destination
verification has been inferred from the previous PCA exception.

Implementation evidence: [test receipt](tables/mission2-research-2026-12-18/implementation-test-receipt-20261218.json)
and [retained preparation failure](tables/mission2-research-2026-12-18/preparation-failure01.json),
plus the [complete preparation audit](tables/mission2-research-2026-12-18/native-preparation-verification.json).

## Verification and reproducibility

- At20:32UTC the new current-machine authorization remains pending:0/14 real
  fits,0/14 selections, no installed worker or experiment freeze. No destination
  verification is claimed. The17:29 approval question is still the operative gate.
- A separate independent calibration auditor is implemented and passes five
  synthetic regression tests. It checks all14 selections and112 group components,
  every calibration candidate, training normalization and predetermined inference
  spots, including independent PCA/centroid/LOF arithmetic. It rejects altered
  artifacts, incomplete joint selections and metric/parameter corruption. These
  are software checks, not Mission2 performance results; actual calibration
  verification awaits fitted models. See the
  [verifier-test receipt](tables/mission2-research-2026-12-18/calibration-verifier-tests-20261218.json).
- Reproducer: `scripts/research/audit_mission2_reference_panel.py`.
- New isolated preparation module: `esa_thesis/mission2_features.py`; it does not
  alter historical scaler behavior or any frozen experiment.
- Nine new tests cover future-data invariance, no backward filling, stale limits,
  raw/finite counts, empty/nonfinite inputs, irregular-time loop parity, unit
  invariance, nominal-only normalization and constant-channel handling.
- Seven corrected-evaluator parity/regression tests passed. One initial new
  empty-stream test failed because an age variable was uninitialized; it was
  corrected before the final nine-test pass. No experiment was running then.
- Local PDFs, extracted text, repository trees and selected source files live
  under `outputs/mission2-research-20261218/sources/`; compact hashes/provenance
  belong in the research tables. Do not publish third-party full texts/code as
  our source contribution. Missing/unclear code licenses require care before
  redistribution; this review only inspects the code.
- Preserve every historical result. Current benchmark reuse, small target anomaly
  counts and validation-label use limit inference even if a future model improves.
  The thesis target has not been robustly achieved.
