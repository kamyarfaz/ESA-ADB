# AI handoff — ESA satellite anomaly-detection thesis

**21 December 2026 — external VGCL recipe audited; initial preparation and author parity checked.**

Continue the user's external-paper/reproduction direction, not a new local
scaling campaign. Read `docs/research/mission2-vgcl-source-audit-2026-12-21.md`
and the draft `mission2-vgcl-reproduction-protocol-2026-12-21.md`. The pinned
Kuhn et al. source now has23 inventoried files. Twelve synthetic source checks,
12 adapter/preparation tests and245 existing thesis tests passed. No real model
fit, forward scoring, package installation or experiment freeze occurred.

New non-fitting adapter explicitly tracks forecast/replay indices, annotation
availability and retrospective detector delay; corrected views retain unique
IDs, clipped boundaries and both scopes/definitions. Source quirks are retained:
warm-up future residual use;100-sample backward/forward alarm dilation; replay
validation cutoff applied after removing rows; constant-positive channels erased
by the author metric wrapper; cache key lacks last_16_weeks/input fingerprints.
Do not silently correct these and call it exact reproduction. Full publisher
Mission2 results are still inaccessible; abstract0.929 is not an M2 anomaly score.

Initial author preparation:537,600 rows,2001-06-11 00:00:18–2001-10-01 00:00:00UTC,
422,599 training/106,326 validation rows,415,865/103,736 windows. Independent raw
replay matched5,913,600 values and5,913,600 labels, masks and segment/window counts.
The subsequent float64-vs-float32 normalization check FAILED at00:06:44UTC:
max mean difference0.00031585 standard deviations versus fixed5e-6 tolerance.
Preserve `verification-attempt01.json`, source/log and unchanged tolerance.
The original author loader separately PASSED bitwise segment/mean/std parity at
00:08:54UTC. This establishes source arithmetic, not overall numerical-check pass;
do not erase the failure or turn this into an unsolicited scaling-only campaign.
Artifacts: `results_longrun/mission2_vgcl_initial_20261221_v1`; logs/snapshot:
`outputs/mission2-vgcl-audit-20261221`; compact receipts in the21December table folder.

Draft first comparison:12 static/fine-tuning/ER/SER trajectories at42/43/44,
sharing three identical initial states (author Figure8 uses ten seeds; disclose
reduction). Oracle-feedback benchmark reproduction, retrospective alarms;
no fresh-validation/real-time claim. Finish isolated wrapper/resume/inference
tests, independently review preparation arithmetic qualification, establish a
separate Python3.12 runtime, verify resources/GPU and freeze before any fit.
Original19December native approval is not automatically every future campaign's
authorization; complete concrete reviewable work before any necessary question.
Both completed native services remain stopped. No destination verification.
RecurRef remains the next exploratory external reference. Three-hour follow-up
continues; usable-Mission2 objective is open.

**20 December 2026 — user redirects next work to papers and external-method reproduction.**

The user explicitly corrected the scaling-focused direction: read papers and
others' Mission2 work to find a viable approach. Prioritize external methods;
defer the proposed local numerical-stability ablation as the next campaign.
See `docs/research/mission2-external-methods-review-2026-12-20.md` and its source
inventory. New read-only research reviewed official ESA/Kaggle materials,
primary-paper methods/results and pinned code; no new fitting or scoring ran.

New lead: Kuhn et al., Validation-gated continual learning, Acta Astronautica
2026; public code pinned d69444b64d885c95f6165a4deb0c0237efbe4573. Sixteen source/
config files audited. The M2 recipe uses channels18–28 and static/fine-tuning/
ER/SER comparisons, with validation-gated replay. Publisher preview and code
were accessible; full M2 figure/results were not. Do not assign the abstract's
0.929 headline to M2 anomaly-only detection. Code uses observed-stream annotation
flags to filter replay: label-feedback timing must be declared. Evaluation is
input-panel scoped, and output smoothing/buffering needs an explicit latency
audit. This is target-trained continual adaptation, not unchanged M1 weights.

RecurRef-AD pinned8eef53f9a2a1253414b1311087e886eda77bb7d7 remains a useful second
candidate: author expected output reports3/6 M2 anomalies (615/631/635), F0.5
0.57579, but config openly states post-hoc official-test design/no independent
validation and uses datasetv2. Reproduce only as an exploratory external reference;
never call this our verified success or use the known test to tune a new model.
Adaptive EVT M2 headline0.698 is not established anomaly-only performance and
uses monthly updating unlike our static grouped baseline. Kaggle winning
recipes are M1; centered-window thresholding is not causal without adaptation.

Next concrete work: audit/reproduce the authors' continual-learning M2 recipe,
starting with dataset-version/evaluator/label-feedback/latency checks and a
reviewable protocol; then the RecurRef exploratory reference. No new training
has started; preserve frozen experiments and migration artifacts, never restart
completed services. Finish necessary tests, independent preparation and freeze,
and establish applicable current-machine authorization before a new fit. Keep
three-hour updates focused on external evidence and reproduction progress.


**20 December 2026 — native baseline delivery complete; read-only diagnosis independently checked.**

All 14 fits/selections and 14 assessment collections are complete. Both services
remain successful/inactive, with no worker; never restart them. Baseline delivery
is verified: report/PDF, 280 metric and ID records, all 14 W&B runs, additive
workbook preserving 10 historical sheets, separate PR #2, and the published
13-asset Release. Fresh downloads matched all four archive hashes and all 1,194
member hashes, direct deliverables and uploaded verification receipts. See
`docs/research/mission2-native-delivery-2026-12-20.md` and the table receipt
`delivery-completion-20261220.json`. No migration destination was verified.

The follow-up read-only diagnostic completed all 112 components/14 collections;
no new fitting, annotation access or assessment access occurred. Independent
checks passed at 17:44:56 UTC: all 14 saved calibration pool hit counts, unique
group27 dominance on every threshold hit for full robust and all three full
regime models, seven channel96 training-feature checks, and all 389 input hashes.
Group27 contains channels96/97/98; channel96 window_std has saved scale about
1.33e-15 and standardized magnitudes up to about 1.48e15. These are calibration
score/conditioning findings, not event detection or proof of a useful correction.

Preserve the first diagnostic verifier failure: it incorrectly asserted group27
contained only channel96. Its source/log/failure receipt were saved before a
metadata-based indexing fix; six indexing checks passed. The second verification
passed with unchanged numerical tolerances. No frozen detector/source/settings
were changed. See `docs/research/mission2-native-diagnostic-results-2026-12-20.md`.

The usable-Mission2-model objective remains open: reference Isolation Forest
finds 1/6 systemwide anomalies, full robust/regime 2/6 with 3,410–3,422 false
alarm events; all miss id_631. Next prepare a separately documented matched
numerical-stability/group-score investigation using training/calibration only,
with meaningful tests, independent preparation and source/settings/data/runtime
freeze before any new fitting. Establish applicable new-study authorization;
the read-only diagnostic protocol does not authorize a new training campaign.
Reused assessment cannot become independent validation. Three-hour updates
remain active. No new training is running.


**20 December 2026 — report/workbook/W&B/Git verified; Release download checks underway.**

All 14 W&B evaluation runs finished; fresh downloads matched all 280 metric
records, 280 event-ID records and 1,680 summary values at 06:03:21 UTC.
`wandb-cloud-verification.json` records the group URL and checks. The additive
workbook passed all historical-cell/style/formula/view preservation checks for
10 original sheets, plus 280 metric/ID rows and 14 linked summary rows. Three
new sheets were added, and the canonical root workbook was updated only after
these checks. The four-page PDF was rendered and visually inspected.

Native-study commit `1c987ffb18180ca7555acd7c9b2b98706731373e` was pushed to
`codex/mission2-native-baseline`; PR https://github.com/kamyarfaz/ESA-ADB/pull/2
is stacked on the existing PCA PR #1, whose branch remains unchanged. Remote
Git object hashes for all 80 changed files and six fresh downloads matched.

All 11 assets uploaded to the draft Release `mission2-native-20261218-v1`.
Four essential archives contain 1,194 files, including all 112 models and
evaluation evidence (2,477,528,948 compressed bytes). Fresh download directory:
`/home/k_faz/project-backups/mission2-native-20261218-v1/fresh-download-20261220`.
Do not declare backup/delivery complete until `release-verification.json` and
direct-deliverable checks pass and the draft is published. No training is active.

The next read-only conditioning/group-dominance protocol and implementation
are prepared with four passing synthetic tests; they have not run on real data.
See `docs/research/mission2-native-diagnostic-protocol-2026-12-20.md`. It uses
only saved training features and calibration scores, not assessment evidence,
and performs no fit, retuning or model replacement. Preserve all old artifacts.

**20 December 2026 — independent native Mission2 results audit passed; publication underway.**

At 05:52:14 UTC, the frozen independent results auditor passed all 280 metric
records and 280 detected/missed-ID records, full prediction/aggregation replay,
and predetermined inference spots across all 112 components. Receipt:
`results_longrun/mission2_native_20261218_v1/assessment-verification.json`
(SHA256 `779b0c75d038fd421e9fa966421656fda04d4ebb34b0d59b1ab34836a41d3708`).
The older report receipt intentionally retains its original unverified status;
this separate later receipt establishes verification. Both completed services
remain stopped and must not restart. There are no new fit/scoring failures.

The result is a reproducible baseline, not a satisfactory Mission2 detector.
Reference Isolation Forest seeds 42/43/44 each detected 1/6 systemwide anomaly
IDs (F0.5 approximately 0.50). Full robust/regime models detected 2/6 with
3,410–3,422 false alarm events. Every model missed id_631, the sole anomaly
annotated on reference channels 18–28. Reference models' id_635 systemwide
credit is temporal overlap with an anomaly outside those inputs, not localization.
High combined anomaly/rare-event scores must not be presented as anomaly success.
Preserve the earlier group27/channel96 numerical-sensitivity qualification.

Compact verified CSVs, an academic Markdown report and a visually checked
four-page PDF have been generated. Additive historical-workbook verification
and W&B publication/download verification are underway. Git/Release delivery
is not yet complete. Artifacts are in `outputs/mission2-native-20261220` and
`docs/research/tables/mission2-research-2026-12-18`; report:
`docs/research/mission2-native-results-2026-12-20.md`. Do not claim all delivery
steps complete without their receipts. The overall usable-model research
objective remains open; no new training has been started.

**20 December 2026, 05:49 UTC — report complete; independent results audit started.**

The report finished successfully at02:48:09UTC with280 metric records and280
event-ID records; the report receipt deliberately remains
`not_yet_independently_verified`. No new execution failure occurred. Both fit
and scoring services remain complete and must not restart. The time between
report completion and this follow-up was not training or scoring time.

The frozen independent results auditor is now running, with log
`outputs/mission2-research-20261218/logs/assessment-results-verification-attempt01-20261220.log`
and intended receipt `results_longrun/mission2_native_20261218_v1/assessment-verification.json`.
Inspect its actual result before publishing. It checks all280 metric/ID records,
full predictions/aggregation and112 components' predetermined inference spots.
Preserve any failed attempt; do not modify frozen settings, source or tolerances
to obtain a pass. No result has been published for this study yet.

**20 December 2026, 02:46 UTC — all assessment scoring complete; reporting started.**

Fresh inspection confirmed14/14 assessment collections and112/112 components
complete. The last collection receipt is01:47:05UTC; the scoring service is
inactive/PID0 with Result=success. Its journal records3h22m47.499s CPU time,
4.6GiB peak memory and0 swap. Summed component score-call wall time is6750.150s;
this is scoring, not training, and excludes stopped time. All378 completed
artifact hashes, original model references, assessment source and both installed
units matched. No new execution failure occurred. Evidence:
`docs/research/tables/mission2-research-2026-12-18/assessment-completion-observed-20261220.json`.
Do not restart either completed service.

The report stage has started with retained log
`outputs/mission2-research-20261218/logs/assessment-report-attempt01-20261220.log`.
After successful report completion, run the frozen independent results auditor
with a new log and `assessment-verification.json`. All280 metrics/ID sets, full
prediction/aggregation replay and112 components' inference spots remain required
before publication. No verified assessment-performance claim is made yet.

**19 December 2026, 23:53 UTC — independent assessment preparation passed; scoring launched.**

The full independent assessment replay passed at23:52:33 UTC: all47 raw channels,
13 groups,143,932,800 raw-value cells and1,151,462,400 feature entries, including
observation counts/ages/availability and complete-window masks. Original and
assessment source/runtime/input/artifact gates passed; no new fit or annotation
use occurred. Receipt: `assessment-preparation-verification.json` in the run;
its SHA256 is `9caa72753bad4bcc6958edd8ea895491ac5aae9f31a2bb92f6aef458207c1f8e`.
The compact copy and prelaunch/start receipts are in the Mission2 research tables.

The frozen scoring-only `esa-mission2-native-assessment.service` was installed,
its exact bytes/resource settings/no drop-ins verified, and started once at
23:53:12 UTC (20December00:53:12 CET), initial PID285066. It is static/not enabled
at boot, Restart=no, two CPU threads,8GiB high/12GiB max and no swap. About20GiB
RAM and543GiB disk were available; no duplicate worker was present. The original
fit service remains successful/inactive and must not restart. Scoring first
rechecks full fingerprints; launch does not imply any completed assessment.
Inspect live service and `assessment-scores/*/complete.json` before reporting.
Log: `/home/k_faz/project-backups/run-logs/mission2-native-assessment-20261219.log`.

At23:54:44UTC the sole worker was active:1/14 assessment collections and3/112
components complete, no new failures. The completed score hashes and frozen
assessment source/installed unit matched. This is a historical progress snapshot;
inspect live state on the next heartbeat. Receipt:
`docs/research/tables/mission2-research-2026-12-18/assessment-progress-20261219-2355.json`.

Next: let this sole worker score the frozen14 collections/112 components, then
run `mission2_native_assessment.py report`, followed by the independent results
auditor for all280 metrics/ID sets, full predictions/aggregation and predetermined
inference spots. No assessment performance or new publication is verified yet.
Preserve the numerical qualification and all earlier failure receipts below.

**19 December 2026, 23:47 UTC — assessment prepared; independent audit running.**

Fresh inspection confirmed the assessment preparation manifest completed at
17:50:27 UTC: 47 channels, 13 groups and 3,062,400 grid timestamps. No assessment
scores or performance results have been produced. The original fit service is
inactive with successful exit; all 14 fits/selections remain complete. The new
scoring-only assessment unit is not installed yet. No training restart occurred.

The full independent assessment preparation audit was launched at approximately
23:47 UTC, with log `outputs/mission2-research-20261218/logs/assessment-preparation-verification-attempt01-20261219.log`.
Check its actual process and `assessment-preparation-verification.json` before
proceeding; this records launch, not a pass. It must finish successfully before
installing and starting the frozen scoring-only unit. About 20 GiB RAM and
544 GiB disk were available; system swap was nearly full, as previously noted.
The original numerical audit failure and pre-freeze import failure are retained.
The three-hour automation was refreshed to remove its stale 11:45 fit counts.

**19 December 2026, 17:47 UTC — all14 fits/selections complete; assessment preparation started.**

The original service completed successfully at the joint gate at12:03:39UTC
(14/14 panel fits,14/14 selections,112 components). It remains inactive/PID0;
do not restart it. Start-to-joint wall time was2721.718seconds; the sum of actual
component fit calls/serialization was77.373seconds, excluding calibration scoring,
hashing and all stopped time. Receipt: `joint-completion-observed-20261219.json`
in the Mission2 research tables. No training execution failure was recorded.

The first actual calibration auditor failed a group27 regime distance-IQR
comparison. Diagnostic replay checked all39 full-panel regime components:
36 passed; group27 failed for each seed42/43/44. Channel96's near-constant
trailing-std feature has scale around1.33e-15, giving very large standardized
values and floating-point-sensitive centroid distances. Native library arithmetic
exactly reproduces saved values; a more stable direct-difference formula does
not. Preserve this as a numerical-stability limitation, not a passed check.
Original auditor, models, settings and tolerances are unchanged; failure/logs
and training-only diagnostic are retained. Assessment was blocked during diagnosis.

Separate `verify_mission2_native_calibration_v2.py` independently replays the
frozen sklearn float64 norm/dot distance operation order, without calling the
library distance or model-scoring wrapper. All14 collections,112 components and
504 calibration grid rows pass at the original tolerances. This certifies the
frozen execution, not numerical robustness. Six synthetic verifier tests include
an explicitly ill-conditioned distance case. Use the actual receipt
`results_longrun/mission2_native_20261218_v1/calibration-verification-v2.json`.
The original failure and `calibration-normalization-diagnostic-20261219.json`
must accompany reporting. See the assessment operations document for details.

The assessment draft was revised before freeze to use this versioned auditor and
the new scoring-only service candidate. An initial freeze attempt rejected
duplicate local timeeval metadata caused by duplicate import paths; no installed
package changed. That draft and `assessment-failures.jsonl` entry are preserved.
Imports were corrected, with the original runtime guard unchanged. Eleven
assessment tests now pass, including the inventory regression; receipt:
`docs/research/tables/mission2-research-2026-12-18/assessment-tests-v3-20261219.json`.
Earlier tested drafts are retained under `assessment_draft_20261219_v1` and
`assessment_draft_20261219_v2_import_failure`.

The assessment source/test/runtime/evidence freeze succeeded at17:46:49UTC:
SHA256 `24596a3b0d96a267bb74d0f7d047227f12d42bc39101e276b6f87004c0a30464`.
Exact source/evidence is in `assessment-frozen-source`. Do not change those
scripts or the scoring service candidate after this freeze. Preparation is now
running as `mission2_native_assessment.py prepare`; log:
`outputs/mission2-research-20261218/logs/assessment-preparation-attempt01-20261219.log`.
Inspect actual process/receipts: this note records launch, not completion.
Next: full independent assessment preparation audit, then install/verify/start
the single scoring-only `esa-mission2-native-assessment.service` (not yet installed
at this snapshot), using `/home/k_faz/project-backups/run-logs/mission2-native-assessment-20261219.log`.
Do not run a duplicate foreground score stage. It shares the original worker lock,
uses two CPU threads/8GiB high/12GiB max/no swap/Restart=no and never fits or tunes.
After all scoring, report and independently verify all280 metrics/ID sets before
publication. The study is not yet a validated Mission2 detector; no assessment
results or new W&B/workbook/Git/Release publication exist at this snapshot.

**19 December 2026, 11:45 UTC — native baseline running; assessment implementation tested.**

Actual snapshot: **12/14 panel fits, 11/14 calibration selections, 86/112 group
components**. The first full-panel regime model had finished fitting and was
still scoring/calibrating. The sole worker remained PID3661618, active/running;
no new failure file, no joint14 gate and no assessment access. Frozen source
and installed service still matched, no drop-ins, and409 completed-collection
artifact hashes passed. Counts can advance; inspect live state before reporting.
Receipt: `docs/research/tables/mission2-research-2026-12-18/progress-20261219-114522.json`.

The separate assessment implementation and independent auditor now pass nine
synthetic tests, including a complete280-record report fixture, all three saved
detectors without refitting, checkpoint reuse/corruption rejection, audit gates,
raw/feature replay, unique-ID metrics, neutral out-of-reference intervals and
annual slicing without persistence reset. These do not constitute actual
assessment results. Receipt: `docs/research/tables/mission2-research-2026-12-18/assessment-implementation-tests-20261219.json`.
All three test iterations passed (7,8,9 tests as coverage was added); logs retained.
No original frozen source, protocol, service, parameters or model was changed.

Next: after all14 selections are jointly frozen and the original service exits
successfully, independently audit actual calibration using
`scripts/research/verify_mission2_native_calibration.py`. If it passes, the new
`scripts/research/mission2_native_assessment.py` has explicit freeze/prepare/score/
report stages; `scripts/research/verify_mission2_native_assessment.py` independently
checks full preparation, all predictions/280 metrics/ID sets, and112 components'
predetermined inference spots. The assessment implementation requires its own
source/test/runtime record and preserved source snapshot before data access.
It uses the original worker lock and frozen feature/model/prediction functions;
it never fits, tunes, changes panels or replaces the original service. It has
not yet been frozen or run on real assessment data. Detailed guarded commands:
`docs/research/mission2-native-assessment-operations-2026-12-19.md`.
Three-hour reporting remains active; migration destination remains unverified.

**19 December 2026 — current-machine Mission2 study explicitly approved.**

The user answered the pending question: “Approve running this Mission2 study
here (Recommended)”. The migration exception now explicitly covers the prepared
14-model native Mission2 study on this machine, using one sequential CPU worker
and preserving migration artifacts. Authorization is recorded in
`results_longrun/mission2_native_20261218_v1/authorization.json`. Earlier pending-
approval notes below are superseded; do not ask again. No destination integrity
verification is implied. Fresh launch checks and source/settings/runtime freeze
passed, and the sole `esa-mission2-native.service` worker started on19December
at12:18:18 CET (11:18:18UTC), initial PID3661618. It first rechecks all frozen
inputs before fitting; do not infer completed fits from service uptime. Inspect
actual logs/artifacts for progress. GPU use was permitted if needed; the tested
native baselines retain their CPU implementations and settings.

Freeze SHA256: `9a0c93c578cedbbca8b1e101df06a8554b061bb632b8f5d1e3feaaf6ba952692`.
Fresh readiness rechecked104 raw/552 prepared files,52 sampling plans, source and
runtime. A new fresh-process full freeze verification passed. Exact frozen source
and evidence are preserved in `results_longrun/mission2_native_20261218_v1/frozen_source`
(17 source/test/audit files plus freeze/authorization/preparation receipts).
Installed service bytes match the frozen candidate, no drop-ins, two CPU threads,
8GiB memory-high/12GiB maximum, no swap and Restart=no. The unit is intentionally
not enabled at boot; it is started explicitly. After interruption, inspect cause,
resources, frozen source/runtime/data/installed service and completed artifacts,
confirm no worker, then resume only this same unchanged service/checkpoints.

Launch receipts are in `docs/research/tables/mission2-research-2026-12-18/`:
`launch-readiness-approved-20261219.json`, `launch-freeze-20261219.json`,
`launch-authorization-20261219.json`, `frozen-source-snapshot-20261219.json`,
`service-launch-20261219.json` and `service-start-confirmation-20261219.json`.
The old readiness checker's static awaiting-status label is historical; its
authorization-present field and the explicit authorization receipt establish the
new state. Do not rerun this prelaunch-only checker after freeze: use the frozen
runner's `verify` command with the three thread variables set to2, and separately
check installed service/receipts. Keep the18December protocol bytes unchanged;
its prelaunch status text is superseded by this authorization and launch record.
The service still stops after all14 calibration selections are jointly frozen.
No assessment or publication is authorized before the prescribed independent
checks. Three-hour progress reporting remains active.

Post-launch check at12:19:46 CET:2/14 panel fits and2/14 selections complete;
7/112 group components fitted, with reference Isolation Forest seed43 underway.
Exactly one worker was confirmed, no new failure file, source/installed service
still matched the freeze, and38 completed-collection artifact hashes passed.
Receipt: `docs/research/tables/mission2-research-2026-12-18/postlaunch-progress-20261219.json`.
These are completion/integrity counts, not independently verified detection
results. The all14 calibration audit and assessment remain pending. For progress,
count a panel fit when all its group `complete.json` receipts exist; count its
selection when the panel's own `complete.json` exists. Do not equate group fits
with the14 panel collections, or service stopped time with fitting compute.

**18 December 2026, 20:32 UTC — launch still pending; independent calibration auditor prepared.**

No explicit answer to the17:29 current-machine question has arrived. Fits remain
**0/14**, selections **0/14**; no authorization, experiment freeze or installed
worker. Keep awaiting that answer without repeating the question or launching.
The migration restriction and preservation requirements below remain in force.

New standalone `scripts/research/verify_mission2_native_calibration.py` requires
the joint14-selection gate, validates artifact/source/runtime/input fingerprints,
replays every calibration grid and selection under the unchanged1% cap, checks
training normalization/sampling and112 components' inference at predetermined
timestamps, and recomputes selected detected/missed IDs. PCA projection, centroid
distance and LOF arithmetic are independent of production scoring wrappers;
Isolation Forest uses its saved fitted sklearn API. It does not fit models or
access assessment data, and spot checks are not claimed as full inference replay.

Five new synthetic verifier tests passed, including all three saved detectors,
selection/metric/model-parameter corruption rejection, incomplete joint-gate
rejection, causal persistence and unique-ID/endpoint cases. This supplements the
previous245-test pass; no actual study calibration verification is claimed.
Receipt: `docs/research/tables/mission2-research-2026-12-18/calibration-verifier-tests-20261218.json`.
The candidate detector/preparation/runner/protocol/service files were unchanged.
Fresh readiness again passed104 raw and552 prepared hashes,52 sampling plans,
runtime and resource checks;20.3GiB RAM and552.7GiB disk were available. The new
unit remains absent/inactive and historical services disabled/inactive. Receipt:
`docs/research/tables/mission2-research-2026-12-18/launch-readiness-2032.json`.
Once approved and all14 selections are frozen, run the auditor with the same
two-thread research environment, saving a new audit receipt; never overwrite a
failed receipt or change frozen settings to bypass a mismatch.

**18 December 2026, 17:29 UTC — native Mission2 baseline ready; current-machine approval requested.**

Implementation and independent preparation are complete. Real-data fits **0/14**,
selections **0/14**; no new model performance results. The new service is absent,
not installed or launched, and no experiment freeze exists. The user has been
asked whether to extend the prior PCA-only migration exception to this new
Mission2 study. Await explicit approval; heartbeat/time passage is not approval.
AGENTS.md still says “Do not start training or delete artifacts during migration.”
No destination copy has been verified. Do not repeatedly re-ask the pending
question or restart any historical service.

Read the solution-research report and native-baseline protocol dated18December.
The design is14 panel-model collections (112 group components): reference18–28
and all47 targets; robust statistics, Isolation Forest, and PCA/K-means/LOF regime
models; seeds42/43/44 for the stochastic methods. This is target-trained control,
not source-only transfer. Training2000, calibration January–September2001,
assessment October2001–June2003. Preserve all seeds and failures. Jointly freeze
all14 corrected anomaly-only selections under the1% nominal-time FPR cap before
assessment. Report both event definitions and scopes,280 metric/ID records.

Completed checks:
- All245 thesis tests passed (21 new native-study tests, including synthetic
  detector/runner fits, causality, unit invariance, resume without refitting,
  corrupted-artifact rejection and mismatched sampling rejection).
- Full independent preparation replay passed all26 group/split combinations,
  144,158,400 raw-value cells and1,153,267,200 feature entries, all observation
  ages/counts/availability flags, training masks and52 distinct sampling plans.
  Every group has1,700,693 eligible training windows; sample cap50,000.
- Fresh readiness at17:29 rechecked104 raw hashes,552 prepared-file hashes,
  source/test/log hashes, runtime and service configuration. About20.5GiB RAM
  available and553GiB disk free; CPU study needs no GPU. Three historical services
  remain disabled/inactive, MainPID0; no competing thesis worker was found.
- The first preparation audit failed numerical rolling-variance parity. The
  original arrays/source/log are preserved under `prepared_attempt01_numerical_variance`
  and `preparation_failure01_source` in the new output directory. Local two-pass
  centered variance fixes it; audit tolerances remain rtol2e-5/atol2e-5. This was
  pre-freeze, before any real-data detector fit. Keep this failure in reporting.

Output: `results_longrun/mission2_native_20261218_v1`; compact receipts under
`docs/research/tables/mission2-research-2026-12-18/`, especially
`native-preparation-verification.json`, `implementation-test-receipt-20261218.json`,
`launch-readiness-1728.json` and `preparation-failure01.json`. A checked prelaunch
source snapshot is preserved too; it is not the final experiment freeze.
Readiness reproducer: `scripts/research/check_mission2_native_readiness.py`.
Logs: `outputs/mission2-research-20261218/logs/`.

After explicit current-machine approval: record the actual authorization in
`authorization.json`; recheck resources/duplicates and freeze using the research
Python with OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2:
`python -m esa_thesis.mission2_native_runner freeze`, then `... verify`.
Preserve the freeze and exact source snapshot. Install ONLY the new candidate
`scripts/research/esa-mission2-native.service`, verify installed bytes against
that frozen candidate, and start one sequential worker. Use
`DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1015/bus` for systemctl; the inherited
desktop D-Bus address cannot query this user's systemd manager. No package,
driver or manager changes are required. Service log is
`/home/k_faz/project-backups/run-logs/mission2-native-20261218.log`.

The service checkpoints individual groups and stops after jointly freezing14
selections. Independent calibration/grid and inference checks, gated assessment
preparation, prediction/metric/ID replay and verified publication remain required.
Read-only assessment/audit scripts can be added separately; do not change frozen
feature/model/runner code or settings. Recover only the same service/checkpoints
after exact-cause/resource/fingerprint checks, retaining partial attempts.

Three-hour automation remains active and must report actual stage, completed
fits/selections, findings/failures and next action even while healthy or waiting.
Research objective is not achieved merely by this readiness milestone. Earlier
18December implementation-pending statements below are superseded. Git remains
on `codex/pca-transfer-study`; no new publication occurred. Do not push this new
study into the historical PCA PR accidentally. Preserve migration evidence and
regenerate the transfer manifest immediately before any future full copy.

**18 December 2026 — new Mission2 solution research; no new model fits yet.**

After the supervisor meeting, the user authorized independent research across
papers/GitHub/Kaggle toward a model that works on Mission2, including a separate
Mission2 model if transfer remains ineffective. They requested status every
three hours. New automation `mission-2-model-research-and-validation` is ACTIVE
on this chat, every3hours, including healthy progress. Preserve unrelated
automations and all completed-study services/artifacts.

Read `docs/research/mission2-solution-research-2026-12-18.md` and the linked
`mission2-native-baseline-protocol-2026-12-18.md`. The latter is a concrete
preparation-stage design, **not an implementation freeze or running experiment**.
It proposes14 inexpensive CPU baseline fits (two fixed panels, three methods;
deterministic baseline and three seeds for stochastic methods). Feature/score/
selection details still need completion before launch. Do not start it from an
incomplete protocol or silently treat this investigation as successful detection.

Verified findings:
- The official Mission2 reference is channels18–28, not a physical equivalent of
  M1's channels40–47. All11 are target channels in subsystem1, groups5/2/1.
- Those inputs cover15/21 training and4/5 calibration anomaly IDs. All47 target
  channels cover all21 and5 respectively. Coverage is not detection; retain
  whole-system evaluation even for the reference-panel arm.
- Fresh hashes match all104 previously fingerprinted M2 raw/metadata files.
  An independent datetime calculation matches all16 training/calibration
  category/panel ID sets. All47 training-only channel profiles are saved.
- Small numerical units are a concrete preparation concern: training IQR for
  channels25–28 is about1.26–1.89e-12. Allnine old M2 checkpoints saved scale1
  for channel27; expanded checkpoints also did so for26, following the historical
  IQR<1e-8 rule. This leaves variation tiny, not standardized. It is not proof
  that correcting the scaler solves detection or explains every transfer failure.
- Several external scores are not comparable: combined rare/anomaly events,
  binary windows, row-based event metrics, target adaptation, or test selection.
  RecurRef's reported anomaly-only0.57579 is explicitly post-hoc test-selected;
  no independently validated solution was reproduced here.

New isolated `esa_thesis/mission2_features.py` preserves tiny positive scales,
explicit constants and causal raw observation features. Nine new tests and all
seven corrected-evaluator tests passed. One initial empty-stream test failed
and was fixed before that pass. No frozen historical source was edited.
Reproducer: `scripts/research/audit_mission2_reference_panel.py`. Compact audits
and source inventory: `docs/research/tables/mission2-research-2026-12-18/`.
Read-only external snapshots: `outputs/mission2-research-20261218/sources/`;
do not publish third-party full texts/code as our source contribution.

Next: finish executable causal feature/scoring/selection specification, implement
the CPU baseline comparison, independently verify complete preparation, and
freeze inputs/source/runtime/service before any fit. Resolve applicability of
the earlier current-machine migration exception to this new study before launch;
the user's prior explicit exception was for PCA. Do all independent preparation
work first. No destination verification is claimed. Regenerate the migration
manifest immediately before any future full-project transfer. The old PCA,
cross-mission and adaptation services were checked inactive, MainPID0; no new
research worker was started. Do not restart a completed experiment.

**12 December 2026, 16:50 UTC — PCA study delivered; service and follow-up closed.**

The authorized study is complete: 18/18 source fits and 18/18 jointly frozen
selections, 36 assessments, and all 864 corrected metric rows and event-ID sets
have passed independent verification. PCA did not solve Mission 2 transfer under
this setup: every control and PCA model alarmed continuously, with corrected
F0.5 = 0 and nominal-time FPR = 100%. Retain every seed and the limitations in the
report; no robust generalization or thesis-target achievement is established.

Verified deliverables have been published and linked to the user:
- Report: https://github.com/kamyarfaz/ESA-ADB/blob/codex/pca-transfer-study/docs/research/pca-transfer-results-2026-12-12.md
- W&B: https://wandb.ai/kamyarfaz-politecnico-di-torino/esa-thesis-finetuning/groups/source-only-pca-transfer-20261205-v1-evaluation
- Public Release: https://github.com/kamyarfaz/ESA-ADB/releases/tag/pca-transfer-20261205-v1
- Open PR: https://github.com/kamyarfaz/ESA-ADB/pull/1 (not merged).
- Workbook: `outputs/pca-transfer-20261212/ESA_thesis_results_full_and_historical_20261212.xlsx`;
  seven historical sheets preserved, three PCA sheets added, canonical root copy
  updated and prior copy retained.

Fresh downloads passed SHA-256 checks for all three essential archives and all
987 internal members; all seven direct publication files also matched. Evidence
is in `docs/research/tables/pca-transfer-2026-12-05/release-verification.json`,
`publication-assets-verification.json`, and the W&B/workbook/integrity receipts.
After delivery, `esa-pca-transfer.service` was disabled and verified inactive,
MainPID 0, exit status 0. Automation `mission-1-pca-transfer-study` was deleted
through the app tool; its local configuration is absent. The service unit, frozen
source, results, checkpoints and historical artifacts remain preserved. No new
training was started. Do not restart this completed study or schedule a new
experiment without a new user instruction. Earlier pending-publication and
ACTIVE entries below are historical and superseded by this completion record.

Migration destination verification remains unresolved. No destination integrity
claim is made. Regenerate the migration manifest before any future full-project
copy because documentation and publication evidence have changed.

**12 December 2026 — verified PCA results publication underway.**

All18 W&B evaluation runs are finished. Freshly downloaded tables match all864
metric rows and864 event-ID sets;1,872 pooled numeric summaries also match.
Group: https://wandb.ai/kamyarfaz-politecnico-di-torino/esa-thesis-finetuning/groups/source-only-pca-transfer-20261205-v1-evaluation.
Evidence: `docs/research/tables/pca-transfer-2026-12-05/wandb-cloud-verification.json`.

The approved workbook now preserves all seven historical sheets, including the
December1 adaptation sheets, and adds PCA Summary, PCA Detail and PCA Paired.
All864 detailed scope/metric rows and72 paired comparisons match saved metrics.
Historical values, formulas, types, styles and layouts match; formula propagation
and restoration passed in an in-memory copy. Visual previews and saved formula/
worksheet-order checks passed. Deliverable:
`outputs/pca-transfer-20261212/ESA_thesis_results_full_and_historical_20261212.xlsx`.
The root `ESA_thesis_results_full_and_historical.xlsx` is updated to this same
file; its prior version is preserved in the task output directory.

No new training or study parameter changes occurred. GitHub publication and
fresh-download Release verification are being completed before service/follow-up
cleanup. The report's release links designate this delivery's planned location;
do not treat them as verified until `release-verification.json` is present and
passing. Preserve all prior evidence and the unresolved migration disclosure.

**12 December 2026 — descriptive input-shift diagnostic added.**

In response to the user's question about failed Mission 2 transfer, a read-only
post-hoc diagnostic checked the target preparation hash and applied the saved
source scalers descriptively. Both panels clip every finite channel86/90 reading
to +10 in source positions47/49; channel73→source45 clips99.3268%, channel76→41
83.4545%, and channel81→42 75.3934%. These are all finite assessment readings,
not nominal-only statistics. Across18 models, minimum target score/source
threshold ranges6.002–57.635, explaining continuous alarms. This strongly
supports distribution/scaling mismatch but is not a causal isolation or proof
that normalization alone would fix transfer. No target fitting, tuning, new
mapping, model/service restart or frozen-file modification occurred.

New evidence: `docs/research/tables/pca-transfer-2026-12-05/input-shift-diagnostic-20261212.json`;
reproducer: `scripts/research/diagnose_pca_transfer_input_shift.py`. The local
academic report includes the diagnostic and limitations. Publication/Release
delivery remains pending as below; service/follow-up lifecycle is unchanged.
Migration destination verification remains unresolved; regenerate the transfer
manifest before a future copy because documentation has changed.

**12 December 2026, 00:08 CET — computation and independent assessment verification complete.**

All18 source fits and18 jointly frozen selections are complete. All18 models were
assessed on both missions (36 assessments). The service exited normally, status0,
on11December18:23:23 CET; it is inactive with MainPID0 and remains enabled pending
verified publication/delivery. Do not restart training or create another worker.
No additional interruption or training failure was observed after the documented
9December reboot. Preserve the underlying driver-change disclosure.

The remaining read-only audits passed on this user-requested status check:
- Every Mission2 assessment value/availability flag:1,837,440 timestamps ×13
  channels =23,886,720 cells, supplementing the95,734,080 Mission1 cells already
  verified. Both preparation audits enforce the complete joint-selection gate.
- All18 checkpoints on each assessment:522 deterministic Mission1 inference
  spots and324 Mission2 spots, unchanged rtol5e-5/atol1e-5. Together with198 prior
  calibration spots, this covers1,044 inference spots; it is not full-window
  neural replay.
- All36 full prediction arrays independently replayed; all864 corrected metric
  rows, detected/missed-ID sets, both scopes/definitions and coverage records
  matched. Final live source/runtime/service/raw/preparation check also passed.

New receipts under `docs/research/tables/pca-transfer-2026-12-05/` and the run's
`verification/` directory: `assessment-preparation-m2-20261212.json`,
`inference-assessment-m1-20261212.json`, `inference-assessment-m2-20261212.json`,
`assessment-results-20261212.json`, and `final-frozen-check-20261212.json`.
The runner's original `computation_complete.json` remains unchanged with its
initial `independently_verified:false`; the separate passing assessment audit is
the verification evidence. Do not rewrite the frozen computation receipt.

**Scientific result: PCA did not solve transfer under the frozen setup.** Every
Mission2 prediction array from all18 models (nine control/nine PCA, every technique
and seed) is positive at every timestamp. Corrected F0.5 is0 and nominal-time FPR
is100% in both scopes and both event definitions. All six whole-system anomalies
overlap an alarm, but this is continuous alarm saturation, not useful detection.
Fixed-eight anomaly scope has2 eligible IDs; anomaly-plus-rare counts are362
whole-system and28 fixed-eight. No target fitting, normalization, threshold tuning,
new mapping or assessment-based seed selection occurred.

Mission1 whole-system anomaly-only mean F0.5 (control→PCA): short-no-roll
0.752899→0.740486; masked0.745607→0.755989; expanded0.656480→0.651379.
Effects vary substantially by seed. These are source results, not successful
target transfer, and cannot be equated to older different-scope/definition scores.

Local academic report: `docs/research/pca-transfer-results-2026-12-12.md`.
Compact evidence in the table directory now includes `verified_results.csv`
(864 rows), `verified_event_ids.csv` (864 ID sets), `paired_changes.csv`
(432 PCA-minus-control rows), `seed_summary.csv` (288 groups, all3seeds) and
`compact-results-verification-20261212.json`. The latter links the verified
metric hash and preserves all18 target saturation diagnostics. Every seed and
both event definitions/scopes are retained. The report discloses benchmark reuse,
six target anomalies, unstable target-informed anonymized mapping, changed
preparation/calibration/representation/score mechanics, compute and reboot.

**Still required:** publish verified W&B evaluations; add approved workbook sheets
without changing historical content; publish compact report/results via the user's
preferred meaningful branch/PR workflow; back up essential artifacts to a GitHub
Release and verify fresh-download outer/internal checksums. Then deliver all links
and disable the completed service/delete its follow-up. No W&B/workbook/Release
publication has been performed for this PCA study yet. Twelve-hour automation
remains ACTIVE. Migration artifacts remain preserved; destination verification
is unresolved. Do not begin a follow-up experiment without new authorization.

**11 December 2026, 18:00 CET — all eighteen fits frozen; assessment started.**

Completed fits18/18 and source selections18/18. The final expanded-input seed44
PCA fit finished epoch40, and all18 selections were jointly frozen at17:57:15 CET
before assessment preparation. Joint selection SHA-256:
`415779801ac064ddcc68f0bc3238be931884233f7679465f920ce18e8d348871`.
Mission1 assessment is progressing; the17:59:56 snapshot had2/18 models assessed.
Mission2 assessment preparation/scoring follows automatically and had not started.
The same sole worker PID3607 is healthy. No new interruption, restart or training
exception was observed. Preserve the9December reboot/driver-change disclosure.
Available RAM21.8GiB, disk609.8GiB; RTX2080Ti/driver595.112.07 monitoring responds.
No frozen source/settings/service changes or duplicate worker were introduced.

Full source-calibration replay now passed all120 grids (11,880 candidate rows),
all18 checkpoint/rule selections, checkpoint/history/artifact consistency and
raw/prepared/live/archive/service hashes. Independent CPU inference passed198
deterministic calibration spots across all18 selected models, maximum absolute
score difference7.15255737e-06 under unchanged rtol5e-5/atol1e-5. Evidence:
`docs/research/tables/pca-transfer-2026-12-05/calibration-20261211T1659Z.json` and
`inference-calibration-20261211T1659Z.json` in the same directory. The earlier
17-fit checks from this heartbeat are retained as `*20261211T1647Z.json`.

Added separate read-only assessment auditors (not part of the frozen runner):
`scripts/research/verify_pca_assessment_preparation.py`,
`scripts/research/verify_pca_assessment_inference.py`, and
`scripts/research/verify_pca_assessment_results.py`.
Seven tests in `scripts/research/test_pca_assessment_verifiers.py` passed:
resampling/postprocessing/scope boundaries, pre-freeze read barriers, failed or
mismatched receipts, and mismatched preparation/calibration audit chains.
All138 frozen source hashes remain unchanged. The final test receipt is
`assessment-verifier-tests-20261211-r2.json`; the initial six-test receipt is
preserved. These tests are not a completed assessment verification.

The new independent pandas-forward-reindex preparation check verified every
Mission1 assessment value and availability flag:7,364,160 timestamps ×13 channels
=95,734,080 cells, exact float32 equality including missing values. It also checked
split-contained600s age limits, feature order, timestamps, annotation masks,
coverage counts and complete receipts after the joint-selection hash gate.
Evidence: `assessment-preparation-m1-20261211T1659Z.json` in the same table folder.

Next verification steps, using the research Python and OMP/MKL threads1:
1. When Mission2 preparation is complete, run the preparation auditor with
   `--split m2_assessment --output <new verification receipt>`.
2. Once all18 models for each split have `assessed.json`, run the inference auditor
   with `--split <m1_assessment or m2_assessment> --calibration-audit <full18 receipt>
   --preparation-audit <that split receipt> --output <new receipt>`. It independently
   checks deterministic year/boundary/missing-data spots with source scaling/PCA.
3. After `computation_complete.json`, run the results auditor with
   `--calibration-audit <full18 receipt> --preparation-audits <m1> <m2>
   --inference-audits <m1> <m2> --output <new receipt>`. It checks all36 assessment
   prediction arrays,864 metric rows, detected/missed IDs, coverage and hash chains.
   All three auditors require the complete joint freeze; none fits or selects.
4. Investigate any verification failure without modifying the frozen experiment.
   Preserve failed receipts/logs. Publish only after all checks pass.

Assessment inference/prediction/metric verification, paired result reporting,
W&B, academic report, additive approved workbook and fresh-download-verified
Release backup remain pending. No verified detection results are available yet.
Twelve-hour follow-up remains ACTIVE; do not disable the service or remove the
follow-up until verified delivery. Compact audit work stays on
`codex/pca-transfer-study`, with no GitHub publication this heartbeat. Monitoring
receipt: `monitoring-20261211T1701Z.json` (internal timestamp records actual check).
Migration artifacts remain preserved; destination verification is unresolved.

**11 December 2026, 05:44 CET — sixteen fits complete; final seed pair underway.**

Completed fits 16/18 and source selections 16/18. Expanded-input seed43 PCA
completed since the previous check. Run17, `expanded_short_no_roll_s44_control`,
is training epoch 27/40, batch 10100/10921; its matched PCA run is last.
Same sole worker PID3607 remains active with no new interruption or training
exception. Preserve the9December reboot/driver-change disclosure; there has
been no further resume. No frozen settings/source were changed.
Resources: 19.7 GiB available RAM and 612.2 GiB disk free; GPU monitoring
responds on RTX2080Ti/driver595.112.07. No duplicate or other ESA worker.

Read-only calibration verification passed all104 completed grids (10,296 candidate
rows), both selection levels, checkpoint/history and selected-artifact checks,
source/service/archive hashes and all raw/prepared fingerprints. Evidence:
`docs/research/tables/pca-transfer-2026-12-05/calibration-20261211T0442Z.json`.
Independent CPU inference verification passed176 deterministic calibration spots
across all16 selected models; maximum absolute score difference was 7.15255737e-06
under unchanged rtol5e-5/atol1e-5. Evidence:
`docs/research/tables/pca-transfer-2026-12-05/inference-calibration-20261211T0442Z.json`.
This covers selected-checkpoint calibration spots only. Full assessment preparation,
inference, prediction replay and all864 metric/ID checks remain pending.

Neither assessment split is prepared or scored; all18 selections must be jointly
frozen first. No assessment detection results yet. Twelve-hour follow-up remains
ACTIVE. Continue the same worker through the final control/PCA pair, then verify
the joint freeze and both assessments independently before W&B/report/additive
workbook publication and fresh-download-verified Release backup. Delivery,
service disable and follow-up removal remain pending. Compact evidence is on
`codex/pca-transfer-study`; no GitHub publication here. Migration artifacts remain
preserved; destination verification is unresolved.

**10 December 2026, 17:47 CET — fifteen fits complete; sixteenth progressing.**

Completed fits 15/18 and source selections 15/18. Expanded-input seed43 control
completed since the previous check; its matched PCA run is now training epoch
23/40, batch 8500/10921. The final seed44 expanded-input control/PCA pair
follows. Same sole worker PID3607 remains active with no new interruption or
training exception. The9December reboot/driver-change disclosure remains required;
there has been no further resume. No frozen settings/source were changed.
Resources: 20.0 GiB available RAM and 612.6 GiB disk free; GPU monitoring
responds on RTX2080Ti/driver595.112.07. No duplicate or other ESA worker.

Read-only calibration verification passed all96 completed grids (9,504 candidate
rows), both selection levels, checkpoint/history and selected-artifact checks,
source/service/archive hashes and all raw/prepared fingerprints. Evidence:
`docs/research/tables/pca-transfer-2026-12-05/calibration-20261210T1644Z.json`.
Independent CPU inference verification passed165 deterministic calibration spots
across all15 selected models; maximum absolute score difference was 7.15255737e-06
under unchanged rtol5e-5/atol1e-5. Evidence:
`docs/research/tables/pca-transfer-2026-12-05/inference-calibration-20261210T1644Z.json`.
This covers selected-checkpoint calibration spots only. Full assessment preparation,
inference, prediction replay and all864 metric/ID checks remain pending.

Neither assessment split is prepared or scored; all18 selections must be jointly
frozen first. No assessment detection results yet. Twelve-hour follow-up remains
ACTIVE. Continue the same worker through the remaining three fits, then independent
assessment verification, W&B/report/additive workbook publication and fresh-download-
verified Release backup before delivery, service disable or follow-up removal.
Compact evidence is on `codex/pca-transfer-study`; no GitHub publication here.
Migration artifacts remain preserved; destination verification is unresolved.

**10 December 2026, 05:44 CET — fourteen fits complete; inference spots passed.**

Completed fits 14/18 and source selections 14/18: both first technique families
and expanded-input seed42 control/PCA. The fifteenth run,
`expanded_short_no_roll_s43_control`, is training epoch 17/40,
batch 4700/10921. Continue this control, its matched PCA, then seed44
control/PCA. Same sole worker PID3607 is active, with no new interruption or
training exception since the previously documented9December reboot. Preserve
that reboot/driver-change disclosure. No frozen settings/source were changed.
Resources: 20.4 GiB available RAM and 613.4 GiB disk free; GPU monitoring
responds on RTX2080Ti/driver595.112.07. No duplicate or other ESA worker.

Read-only calibration verification passed all88 completed grids (8,712 candidate
rows), both selection levels, checkpoint/history and selected-artifact checks,
source/service/archive hashes and all raw/prepared fingerprints. Evidence:
`docs/research/tables/pca-transfer-2026-12-05/calibration-20261210T0440Z.json`.

Added the separate CPU-only `scripts/research/verify_pca_inference_spots.py`.
Five synthetic self-check groups passed for anchored windows, overlap averaging
before channel maximum, imputation/scaling/clipping, discarded-subspace residual,
and control coordinates. This audit then passed154 deterministic calibration
spots across all14 selected models, using independent scaling, projection/inverse
and window aggregation with the frozen model architecture. The fixed tolerance
was rtol5e-5/atol1e-5; maximum observed absolute difference was 7.15255737e-06.
No assessment values, labels, fitting, GPU work or parameter selection was used.
Evidence: `docs/research/tables/pca-transfer-2026-12-05/inference-calibration-20261210T0440Z.json`.
This verifies selected-checkpoint calibration spots only; it is not full-array
or assessment inference verification. Extend to remaining completed models;
assessment preparation/inference/prediction/864-metric/ID checks remain pending.

Neither assessment split is prepared or scored; jointly freeze all18 selections
first. There are no assessment detection results yet. Twelve-hour follow-up is
ACTIVE. Continue the same worker; retain every seed/failure. Complete independent
verification, W&B/report/additive workbook publication and fresh-download-verified
Release backup before delivery, service disable or follow-up removal. Compact
evidence is on `codex/pca-transfer-study`; no GitHub publication here. Migration
artifacts remain preserved; destination verification is unresolved.

**9 December 2026, 17:39 CET — thirteen fits complete; reboot recovery verified.**

Completed fits 13/18 and source selections 13/18: all six short-no-roll fits,
all six masked-pretraining fits and expanded-input seed42 control. The fourteenth
run, `expanded_short_no_roll_s42_pca`, is training epoch 7/40,
batch 1/10921. Expanded-input seeds43/44 control/PCA follow.
Neither assessment split is prepared or scored; the joint18-selection freeze
is still pending. No assessment detection results are available.

One host reboot interrupted training. The user journal shows the original
service stopping at15:27:14 CET, a new boot, and the same enabled service starting
at15:28:05. Its log records checkpoint resume at15:29:00 for expanded-input seed42
control, epoch37 batch9500 (last saved progress15:27:06). That fit subsequently
completed. Current sole worker is PID3607, replacing original PID857597. No
assistant restart or settings change was made; no training exception was found.
The reboot initiator/cause is not established by the available user journal.
Stopped time must not be reported as training time.

Fresh-process frozen source/runtime/service/input checks and all138 archived
source hashes passed after the reboot. GPU monitoring now responds and reports
RTX2080Ti, driver595.112.07, 9,908 MiB free at inspection. The earlier kernel was
595.99.02 with a driver/library mismatch; driver version is not a field in the
frozen runtime inventory. Thus captured runtime fields match, but do not claim
an identical underlying driver across the reboot. No driver/package changes
were performed by this assistant. Preserve this disclosure in final reporting.
Recovery evidence: `docs/research/tables/pca-transfer-2026-12-05/recovery-20261209T1636Z.json`.
Resources checked: 18.7 GiB available RAM and 613.5 GiB disk free;
no duplicate worker or other running ESA service.

Read-only calibration verification passed all80 completed grids (7,920 candidate
rows), both selection levels, checkpoint/history and selected-artifact checks,
source/service/archive hashes and all raw/prepared fingerprints. Evidence:
`docs/research/tables/pca-transfer-2026-12-05/calibration-20261209T1636Z.json`.
Checkpoint inference spots and assessment verification remain outstanding.

Twelve-hour follow-up remains ACTIVE. Continue the same worker and freeze all18
selections before assessment. Complete independent preparation/inference/prediction
and864-metric/ID checks, W&B/report/additive workbook publication and verified
Release backup before delivery, service disable or follow-up removal. Compact
evidence is preserved on `codex/pca-transfer-study`; no GitHub publication here.
Migration artifacts remain preserved; destination verification is unresolved.

**9 December 2026, 05:11 CET — eleven fits complete; twelfth in fine-tuning.**

Completed fits 11/18 and source selections 11/18. Since the previous update,
masked-pretraining seed44 control completed; its matched PCA run is now in
fine-tuning at epoch 39/40, batch 8500/10921.
All six short-no-roll fits and five masked-method fits are complete; the six
expanded-input fits follow. Original sole worker PID857597 remains active with
no recorded training failure/restart; no duplicate worker or other running ESA
service. Resources: 21.5 GiB available RAM and 614.9 GiB free disk.
No frozen source/settings files were changed; no restart was needed.

Read-only verification passed all 68 completed calibration grids (6,732 candidate
rows), both selection levels, checkpoint/history and selected-artifact checks,
source/service/archive hashes and all raw/prepared fingerprints. Evidence:
`docs/research/tables/pca-transfer-2026-12-05/calibration-20261209T0409Z.json`.
Checkpoint inference spots and assessment verification remain outstanding.
The joint 18-selection freeze is pending; neither assessment split is prepared
or scored, so there are no assessment detection results yet.

The twelve-hour follow-up remains ACTIVE. Compact evidence is recorded on
`codex/pca-transfer-study` for the eventual substantive pull request; no GitHub
publication occurred here. Continue the same worker, then jointly freeze all
selections before assessment. Independent preparation/inference/prediction and
all 864 metric/ID checks, W&B/report/additive workbook publication and verified
Release backup remain required before delivery, service disable or removal of
the follow-up. Migration artifacts remain preserved; destination verification
is still unresolved.

**8 December 2026, 17:09 CET — ten fits complete; calibration audit passed.**

Completed fits 10/18 and source selections 10/18: all six short-no-roll fits,
plus control/PCA masked-pretraining fits for seeds 42 and 43. The eleventh run,
`pretrain_finetune_s44_control`, is in masked pretraining at epoch
5/40, batch 8600/10921. Original sole worker PID 857597 remains
active with no recorded training failure/restart; no duplicate worker. Resources:
20.0 GiB available RAM and 614.7 GiB disk free. No frozen files or
settings changed; no restart was needed.

Read-only calibration verification passed all 64 completed grids (6,336 candidate
rows), both selection levels, checkpoint/history and selected-artifact checks,
source/service/archive hashes and all raw/prepared fingerprints. Evidence:
`docs/research/tables/pca-transfer-2026-12-05/calibration-20261208T1605Z.json`.
Checkpoint inference spots and assessment verification remain outstanding.
All 18 selections must be jointly frozen before either assessment is prepared or
scored; no assessment results are available yet.

Continue seed 44 masked control/PCA, then six expanded-input fits in the same
worker. The twelve-hour follow-up remains ACTIVE. Compact evidence and the user's
GitHub publishing preference are being recorded on `codex/pca-transfer-study`
for an eventual substantive pull request; no GitHub publication occurred here.
Full independent assessment preparation/inference/prediction/864-metric/ID checks,
W&B/report/additive workbook publication and fresh-download-verified Release
backup remain required before delivery, service disable or follow-up removal.
Migration artifacts remain preserved; destination verification is still unresolved.

**8 December 2026 — user preference for future GitHub publishing.**

The user asks that future GitHub updates use workflows that can earn GitHub
Achievements. For authorized publication, prefer substantive feature branches
and pull requests, with accurate attribution and genuine collaboration when
applicable. Preserve research quality, frozen artifacts and history; do not
manufacture activity or co-authorship for badges. Check the current achievement
guidance when publishing. GitHub awards achievements automatically and does not
publish exact eligibility criteria, so never promise a particular badge.
Reference: https://docs.github.com/en/account-and-profile/reference/profile-reference#earning-achievements
This is a future publishing preference; the ongoing PCA study and its twelve-hour
status schedule continue unchanged.

**8 December 2026, 05:10 CET — eight fits complete; masked family progressing.**

All six short-no-roll control/PCA fits (seeds42/43/44) and both masked-pretraining
seed42 fits completed40epochs. Completed fits8/18 and source selections8/18.
The ninth run, `pretrain_finetune_s43_control`, is in masked pretraining at
epoch3/40, batch6600/10921. Original sole service PID857597 remains active without
a recorded training failure/restart; no duplicate worker. Resources checked:
22 GiB available RAM and615 GiB free disk. No frozen settings/source changed.

Read-only verification passed all56 completed calibration grids (5,544 candidate
rows), both selection levels, candidate/terminal checkpoint and history checks,
selected artifact copies, source/service/archive hashes and all raw/prepared
fingerprints. Evidence:
`docs/research/tables/pca-transfer-2026-12-05/calibration-20261208T0408Z.json`.
This covers calibration; checkpoint inference spots and assessment verification
remain outstanding. Neither assessment split has been prepared/scored, and the
joint18-selection freeze is pending. No assessment detection results yet.

The12-hour status follow-up remains ACTIVE. Continue the same worker through
remaining masked and expanded-input runs, then joint freeze and assessment.
Complete independent preparation/inference/prediction/864-metric/ID checks,
W&B/report/additive workbook publication and fresh-download-verified Release
backup before delivery, service disable or removal of the follow-up.

**7 December 2026, 17:11 CET — five fits complete; sixth in final epoch.**

The original sole service remains active, PID857597, with no recorded training
failure/restart. Completed fits5/18 and final source selections5/18. The sixth
run, short-no-roll seed44 PCA, is training epoch40/40; its final calibration
and completion receipt are still pending. Masked pretraining/fine-tuning then
expanded-input runs follow in the unchanged sequence. No joint selection
freeze or assessment preparation/inference has occurred.

Read-only calibration verification passed all40 grids (3,960 candidate rows)
for the five completed fits, including both selection levels, checkpoint/history
and selected-artifact checks, source/service/archive hashes and all raw/prepared
fingerprints. Evidence:
`docs/research/tables/pca-transfer-2026-12-05/calibration-20261207T1610Z.json`.
Checkpoint inference spots and assessment verification remain outstanding.
Resources checked:22 GiB available RAM,617 GiB free disk; no duplicate worker.
Twelve-hour follow-up confirmed ACTIVE. The existing worker was left running;
no frozen source/settings files were changed. Frozen implementation and earlier
audit evidence are preserved in local Git commit `ae5dde1`.

Continue the same sequence and jointly freeze all18 selections before either
assessment. Final independent preparation/inference/prediction/864-metric/ID
verification, W&B/report/workbook publication and fresh-download-verified
Release backup remain required. Do not claim completion or remove the follow-up.

**7 December 2026, 05:10 CET — four PCA-study fits complete; fifth training.**

The original sole service remains active, PID857597, without a recorded training
failure/restart. Completed fits4/18 and source selections4/18: short-no-roll
control/PCA for seeds42 and43. Seed44 control is training epoch18/40.
The source-only joint freeze is still pending; neither assessment split has
been prepared or scored. No Mission2 detection result is available.
Resources:23 GiB available RAM,617 GiB free disk; no duplicate worker.

Incremental read-only verification passed all32 calibration grids (3,168
candidate rows), both selection levels, candidate/terminal weights and history,
selected artifact copies, source/service/archive hashes and all32 raw input
plus prepared fingerprints across the four completed fits. Evidence:
`docs/research/tables/pca-transfer-2026-12-05/calibration-20261207T0408Z.json`.
This receipt does not yet verify checkpoint inference spots or assessment.
Compact frozen/preparation/preflight receipts are now preserved in that same
table directory. No frozen scientific files were changed, and the training
worker was left running. Twelve-hour status automation remains ACTIVE.
Next: complete seed44 control/PCA, then masked and expanded-input runs in the
same worker; finish all18 source selections before any assessment. Final
independent inference, preparation,864-row/ID verification and publication
remain required before delivery or disabling the service/follow-up.

**6 December 2026, 05:06 CET — PCA study progressing; first fit independently audited.**

The same sole worker remains active (PID857597, started5December16:55:04 CET).
Short-no-roll seed42 control completed all40epochs; the matched PCA fit is
training epoch18/40. Completed fits1/18 and final source selections1/18.
No training interruption/traceback was found. No joint selection freeze or
assessment preparation/inference has occurred; there are no detection results.
Resources checked:21 GiB available RAM and655 GiB disk; no duplicate worker.

A separate read-only CPU audit checked the completed fit's eight calibration
grids (792 candidate rows), duration-cap and tie-breaking rules, earliest-best
checkpoint selection, selected artifact copies, terminal checkpoint/history,
finite candidate weights, source/archived-source/service hashes and all raw and
prepared fingerprints. All passed. It uses independent interval postprocessing
and ID enumeration with the corrected reference-parity-tested event evaluator.
This is incremental calibration verification, not full inference/assessment
verification. Script: `scripts/research/verify_pca_calibration.py`; evidence:
`docs/research/tables/pca-transfer-2026-12-05/calibration-20261206T0403Z.json`.
No frozen source/settings files were edited or new training worker launched.

The user changed the requested progress-message interval to **12 hours**.
Heartbeat `mission-1-pca-transfer-study` was updated in place and is ACTIVE at
that interval, confirmed from its saved schedule. Continue all18 frozen fits,
then jointly freeze source selections before either mission's assessment.
Finish independent inference, preparation, prediction/864-row/ID verification
and publication before claiming completion or removing the follow-up.

**5 December 2026, 16:55 CET — source-only PCA transfer frozen and running.**

The supervisor requested PCA fitted on Mission 1, a new instance of the existing
Transformer trained on those components, and unchanged PCA/model application
to Mission 2. The user explicitly approved **"Continue on the current machine
after input verification"**. This overrides the migration training restriction
for this study only. The destination copy remains unverified; preserve its
artifacts and regenerate the transfer manifest immediately before any copy.
Read `docs/research/pca-transfer-protocol-2026-12-05.md` and the literature/rationale
in `docs/research/mission1-mission2-pca-plan-2026-12-05.md`.

The implemented design has 18 fresh Mission 1 fits: three techniques, seeds
42/43/44, matched no-PCA/PCA arms. Preserve the historical ordered 10/13-input
map. Fit scaler/PCA/model and alarm rules only on Mission 1 (train2000–2005,
calibrate2006); jointly freeze all18 selections before assessment of Mission1
2007–2013 and Mission2 October2001–June2003. No target fitting, normalization,
threshold tuning or new map. Inverse PCA reconstruction is scored in original
scaled channels, preserving discarded-space residual. Full expected output is
864 metric rows across both definitions/scopes and annual/pooled periods.

All224 thesis tests passed (22.589 seconds). All32 selected raw fingerprints
match the original extraction receipt. Independent full preparation verified
6,312,960 training and1,051,200 calibration rows, exclusions, source medians/IQRs,
nominal windows and PCA covariance eigenspaces. Base10→4 components retains
96.2766% variance; expanded13→5 retains97.3733%. These are compression statistics,
not detection results. Six full-batch actual GPU configurations passed finite
forward/backward and bitwise resume tests; runtime inventory remained stable
after AdamW. Hardware is RTX2080Ti, PyTorch2.6.0+cu124. NVML reports a driver/library
mismatch but tested CUDA computation works; no driver/package changes were made.
A first independent-verifier attempt failed on its timezone comparison, fixed
before freeze; preserve `preparation-verification-attempt1.log` as provenance.

Study output: `results_longrun/pca_transfer_20261205_v1`; intended sole service:
`esa-pca-transfer.service`; log:
`/home/k_faz/project-backups/run-logs/pca-transfer-20261205.log`.
The source/settings/runtime/service/input freeze passed for all138 source files
and18 jobs. The sole service started at16:55:04 CET, PID857597, and logged
first-run `short_no_roll_s42_control` epoch1/40, batch100/10921 at16:55:19.
Completed fits0/18, selections0/18; no assessment or detection results yet.
Prelaunch resources:23 GiB available RAM,656 GiB free disk, no experiment worker;
actual CUDA checks passed. Historical services remain unchanged. Preserve all
frozen files; resume only this same service after cause/resource/fingerprint checks.
Heartbeat `mission-1-pca-transfer-study` was initially ACTIVE every3hours in this chat,
including healthy status. Initial automation call lacked the destination and
created nothing; the corrected thread-directed call succeeded.

Continue independent calibration, inference, prediction/864-metric/ID checks
before W&B, academic report, additive workbook, compact Git results and essential
GitHub Release backup with fresh-download checksums. Report all seeds/failures.
Disclose the unstable anonymized target-informed mapping, source-only learning
conditional on that map, benchmark reuse/six target anomalies, additional compute,
changed representation/preparation/calibration and score coverage. Do not claim
robust generalization. Dynamic PCA/CORAL/kernel PCA/TS2Vec were reviewed, not run.

**1 December 2026, 03:45 CET — Mission 1 to Mission 2 calibration-control/adaptation study verified and published.**
All nine existing Mission 1 context-arm sources completed the frozen-weight recalibration (B) and limited adaptation (C) comparison. The 18 B/C selections were jointly frozen before assessment. An independent replay confirmed all 18 prediction arrays, all 288 corrected metric rows, and detected/missed event-ID sets for both scopes, both event definitions and annual/pooled periods. The 18 W&B runs are finished and their 288 × 13 numeric metrics match the independent table. Results: `docs/research/transfer-adaptation-results-2026-11-29.md`; compact tables and receipts: `docs/research/tables/transfer-adaptation-2026-11-29/`. Additive workbook copy (historical sheets verified unchanged): `outputs/transfer-adaptation-20261201/ESA_thesis_results_full_and_historical_20261201.xlsx`. W&B group: https://wandb.ai/kamyarfaz-politecnico-di-torino/esa-thesis-finetuning/groups/mission1-mission2-limited-adaptation-20261129-v1. GitHub Release backup: https://github.com/kamyarfaz/ESA-ADB/releases/tag/transfer-adaptation-20261129-v1 (fresh-download outer and internal SHA-256 checks passed). Compact results committed as `52c73de` on `main`. The completed service is now inactive and disabled; its unit file and results remain preserved.

Key conclusion: limited target adaptation was mixed across source technique and seed; the masked-pretrained family did not improve on this small, reused benchmark. The result is exploratory, uses target labels and only three seeds/six assessment anomalies; it does not establish robust domain generalization. Ten recorded execution stops (one prelaunch loader failure corrected before freeze and nine post-AdamW package-inventory guard exits) and all same-service recoveries are preserved in run logs/results.

Migration remains unresolved: the old destination verification failed, no destination disk is currently mounted, and no new transfer verification has been performed. Do not claim destination-copy verification. The results/report/workbook changed after the old transfer manifest; regenerate it immediately before any migration copy. Preserve the external-drive full copy. The study service has completed; keep historical services unchanged.

**30 November 2026, 21:10 CET — second expanded-input adaptation complete; final run underway.**
Eight of nine adaptations and 17/18 B/C calibration rules are complete: all
short-no-roll and masked-pretrained models, plus expanded-input seeds42/43. The
worker stopped at 18:37:51 CET after expanded seed43 C calibration; its traceback
matches the known post-AdamW package-inventory guard. Fresh-process checks passed
for all 183 raw inputs, prepared/source artifacts, 133 frozen sources, archived
source, service, runtime and settings. All sixteen completed model/calibration
receipts, frozen tensors, scalers, eight terminal C checkpoints, 1,584 candidates,
selected rules and prediction arrays passed replay; C histories each show ten
epochs of 57,768 samples. The 65-to-81 metadata inventory change was reproduced
without fitting and all other runtime fields matched. Evidence:
docs/research/tables/transfer-adaptation-2026-11-29/recovery-verification-20261130T200947Z.json.
After confirming no worker, 21 GiB available RAM, 10,545 MiB free GPU memory and
657 GiB disk, the same service resumed at 21:10:05 CET, PID821344. See
recovery-restart-20261130T201005Z.json. The stopped interval 18:37:51–21:10:05
was not training time. It calibrated expanded seed44 B and started seed44 C
adaptation: epoch1/10, batch100/1806. Snapshot:
docs/research/tables/transfer-adaptation-2026-11-29/monitoring-20261130T201113Z.json.
The final rule is still pending, as are the joint freeze and assessment. Preserve
all failures and continue in the same worker after the remaining integrity checks.

**30 November 2026, 18:13 CET — first expanded-input adaptation complete; service resumed.**
All three short-no-roll sources, all three masked-pretrained sources and expanded
seed42 have completed ten-epoch adaptations: 7/9 fits and 14/18 B/C calibration
rules before recovery. The worker stopped at 15:39:42 CET after saving expanded
seed42 C calibration. Its traceback exactly matches the known AdamW package
inventory guard. Fresh-process verification passed for 183 raw files, prepared
inputs, 133 frozen sources, the source archive, service, settings and runtime.
All fourteen model/calibration receipts, frozen tensors, scalers, terminal C
checkpoints, 1,386 candidates, rules and prediction arrays passed replay; each
C history has ten epochs of 57,768 samples. The known 65-to-81 inventory change
was reproduced with all other runtime fields unchanged. Evidence:
docs/research/tables/transfer-adaptation-2026-11-29/recovery-verification-20261130T171254Z.json.
After checking no worker, 21 GiB available RAM, 10,545 MiB free GPU memory and
657 GiB disk, the same unchanged service resumed at 18:13:12 CET, PID622997.
See recovery-restart-20261130T171312Z.json. The stopped interval 15:39:42–18:13:12
was not training time. B calibration for expanded seed43 completed and its C
adaptation is running epoch1/10, batch100/1806 (15/18 rules). Snapshot:
docs/research/tables/transfer-adaptation-2026-11-29/monitoring-20261130T171422Z.json.
No joint freeze or assessment yet. Continue expanded seed43/44 and record each
recovery before resuming this service.

**30 November 2026, 15:15 CET — all masked-source adaptations complete; expanded-input runs underway.**
All three short-no-roll and all three masked-pretrained sources have completed
ten-epoch adaptations: 6/9 fits and 12/18 B/C calibration rules. The worker
stopped at 12:31:48 CET after masked seed44 C calibration; the traceback matches
the known AdamW package-inventory guard. Fresh-process checks passed for all 183
raw inputs, prepared/source artifacts, 133 frozen source files, archived source,
runtime, settings and service. All twelve completed model/calibration receipts,
frozen tensors, scalers, terminal adaptation checkpoints, 1,188 calibration
candidates, selected rules and prediction arrays passed replay. All C histories
show ten epochs of 57,768 samples. The known 65-to-81 package inventory change
was reproduced without fitting; other runtime fields match. Evidence:
docs/research/tables/transfer-adaptation-2026-11-29/recovery-verification-20261130T141449Z.json.
After checking 22 GiB available RAM, 10,385 MiB free GPU memory, 665 GiB disk
and no runner, the same unchanged service resumed at 15:15:08 CET, PID403545.
The stopped interval 12:31:48–15:15:08 was not training time. It completed B
calibration for expanded-input seed42 and is now adapting its C arm at epoch1/10,
batch100/1806 (13/18 rules). Snapshot:
docs/research/tables/transfer-adaptation-2026-11-29/monitoring-20261130T141607Z.json.
No joint selection freeze or assessment yet. Continue the remaining expanded
seeds in the same worker and preserve each guard stop/recovery.

**30 November 2026, 12:10 CET — second masked-source adaptation complete; service resumed.**
All three short-no-roll sources and masked-pretrained seeds42/43 have completed
ten-epoch adaptations: 5/9 fits and 10/18 B/C calibration rules before recovery.
The worker stopped at 09:34:57 CET after saving masked seed43 C calibration.
Its failure traceback exactly matches the known post-AdamW package inventory
guard exit. Fresh-process verification passed for all 183 raw files, prepared
inputs and source checkpoints, 133 frozen source files, source archive, settings,
runtime and installed service. All ten completed model/calibration receipts,
frozen tensors, scalers, 990 calibration candidates, selected rules and prediction
arrays passed replay. Each C history has ten epochs of 57,768 samples; all five
terminal resume checkpoints match their deployment models, histories and frozen
provenance exactly. The metadata-only 65-to-81 inventory change was reproduced
without fitting, with every other runtime field unchanged. Evidence:
docs/research/tables/transfer-adaptation-2026-11-29/recovery-verification-20261130T110959Z.json.
After confirming no worker, 22 GiB available RAM, 10,413 MiB free GPU memory and
663 GiB disk, the same unchanged service resumed at 12:10:26 CET, PID193435.
See recovery-restart-20261130T111026Z.json in the same directory. The stopped
interval 09:34:57–12:10:26 was not training time. Next is masked-pretrained seed44.
No frozen source, settings, packages, manifests or service changed. Historical
services remain disabled with PID0. No joint freeze or assessment yet. Retain
every failure and independently apply the documented checks before each recovery.
At 12:11 CET, masked-pretrained seed44 B calibration is complete (11/18 rules),
and its C adaptation is running in epoch1/10, batch100/1806, under PID193435.
All completed receipts and 133 frozen source hashes pass. Snapshot:
docs/research/tables/transfer-adaptation-2026-11-29/monitoring-20261130T111122Z.json.

**30 November 2026, 09:13 CET — first masked-source adaptation complete; service resumed.**
The three short-no-roll sources and masked-pretrained seed42 have completed
their ten-epoch adaptations: 4/9 fits and 8/18 B/C calibration rules before this
recovery. The worker stopped at 06:32:03 CET after saving masked seed42 C
calibration. Its failure traceback exactly matches the known post-AdamW package
inventory guard exit. Fresh-process verification passed for all 183 raw files,
prepared/source inputs, 133 frozen source files, settings, runtime and service.
All eight completed model/calibration receipts, source-frozen tensors and target
scalers passed. All 792 calibration candidates, selected rules and prediction
arrays replayed; each C history contains ten epochs of 57,768 samples. The
65-to-81 metadata inventory change was reproduced without fitting and with no
other runtime differences. Evidence:
docs/research/tables/transfer-adaptation-2026-11-29/recovery-verification-20261130T081321Z.json.
After confirming no worker, 22 GiB available RAM, 10,413 MiB free GPU memory and
663 GiB disk, the SAME unchanged service resumed at 09:13:48 CET, PID4191903.
See recovery-restart-20261130T081348Z.json in the same evidence directory.
The stopped interval 06:32:03–09:13:48 was not training time. The next source is
masked-pretrained seed43. No frozen source, settings, packages, manifests or
service changed. Historical services remain disabled with PID0. No joint freeze
or assessment yet; retain every failure and continue the documented checks on
each interruption before resuming this service.
At 09:14 CET, masked-pretrained seed43 B calibration is complete (9/18 rules),
and its C adaptation has started epoch1/10 under the same PID4191903. All
completed receipts and 133 frozen source hashes pass. Snapshot:
docs/research/tables/transfer-adaptation-2026-11-29/monitoring-20261130T081433Z.json.

**30 November 2026, 06:11 CET — all three short-no-roll adaptations complete; service resumed.**
Short-no-roll seeds 42/43/44 completed all ten epochs and both B/C calibrations:
3/9 adaptations and 6/18 calibration rules before this recovery. The prior worker
stopped at 03:30:10 CET after seed44 C calibration. Its recorded traceback exactly
matches the previously diagnosed post-AdamW package-inventory guard exit.
Fresh-process checks passed for all 183 raw fingerprints, prepared/source inputs,
133 frozen source files, runtime, settings and installed service. All six completed
model/calibration receipts, frozen tensors and target scalers passed; all 594
calibration candidates, selected rules and prediction arrays replayed successfully.
Each C history contains ten epochs of 57,768 samples. The metadata-only 65-to-81
package inventory change was reproduced again without fitting, with all other
runtime fields unchanged. Evidence:
docs/research/tables/transfer-adaptation-2026-11-29/recovery-verification-20261130T051047Z.json.
After checking 22 GiB available RAM, 10,415 MiB free GPU memory, 663 GiB disk and
no existing runner, the same unchanged esa-transfer-adaptation.service resumed at
06:11:09 CET, PID3989461. See recovery-restart-20261130T051109Z.json in the same
directory. The stopped interval 03:30:10–06:11:09 was not training time. Next is
the masked-pretrained source family, starting with seed42; no fresh masked
pretraining is performed. No frozen code, packages, service or settings changed.
Historical study services remain disabled with PID0. No joint selection freeze
or assessment yet. Continue the recorded recovery procedure independently for
each stop; retain all failures and all seeds.
At 06:12 CET, masked-pretrained seed42 B calibration is also complete (7/18
rules), and its C adaptation is running in epoch1/10, batch200/1806, under the
same PID3989461. Completed receipts and all 133 frozen source hashes pass.
Snapshot: docs/research/tables/transfer-adaptation-2026-11-29/monitoring-20261130T051207Z.json.

**30 November 2026, 03:09 CET — second adaptation complete; unchanged service resumed.**
Short-no-roll seeds42/43 completed all10 epochs and both B/C calibrations:
2/9 adaptations and4/18 calibration rules completed before this recovery.
The prior worker stopped at00:28:46 CET at the same post-AdamW package inventory
guard. Its new failure traceback exactly matches the diagnosed previous exit.
Fresh-process source/runtime/service/input verification passed, including183 raw
fingerprints and133 frozen source files. All four completed checkpoints/receipts,
source-vs-frozen tensors, scalers,396 calibration candidates, selected rules and
prediction arrays replayed successfully; both C histories contain10×57,768 samples.
The metadata-only65→81 distribution inventory change was reproduced again without
fitting, with no other runtime difference. Recovery evidence:
docs/research/tables/transfer-adaptation-2026-11-29/recovery-verification-20261130T0208Z.json.
After checking23GiB host RAM,10,574MiB free GPU memory,663GiB disk and no runner,
the SAME unchanged esa-transfer-adaptation.service resumed at03:09:21 CET,
PID3790004, skipping completed work and proceeding to seed44. See
recovery-restart-20261130T0209Z.json in the same evidence directory. The stopped
interval00:28:46–03:09:21 was not training time. No source/settings/service changes,
new experiments, joint selection freeze or assessment. Continue under the recorded
recovery procedure; preserve all failures and verify each later stop independently.
At03:10 CET, seed44 B calibration is also complete (5/18 rules), and seed44 C
is actively adapting in epoch1/10. The same PID3790004 is healthy. All completed
receipts and133 source hashes still pass. Monitoring snapshot:
docs/research/tables/transfer-adaptation-2026-11-29/monitoring-20261130T0210Z.json.

**30 November 2026, 00:10 CET — transfer adaptation resumed unchanged;1/9 fits,3/18 rules.**
The approved implementation is complete and frozen. All211 tests passed;
183 required raw fingerprints and historical source/prepared artifacts match.
Independent full pandas checks verified23,924,160 training/calibration cells,
ages, availability, full exclusion masks and scaler values;57,768 nominal windows,
1,806 batches per epoch. Synthetic GPU checks for10/13inputs passed, including
exact resumed next steps and unchanged frozen weights. Only3,344/3,728 parameters
adapt out of roughly1.33million. Evidence is in
docs/research/tables/transfer-adaptation-2026-11-29/.
The service first started29November18:31:30 CET, completed short-no-roll seed42
adaptation and both B/C calibrations, then exited18:52:14 CET at the next integrity
check. It was stopped, not continuously training, until this recovery.
Diagnosis: unchanged AdamW construction imports setuptools, adding its _vendor
directory to sys.path and exposing16 bundled distribution metadata entries.
The frozen runtime's fresh-process package inventory is65 entries; the post-import
inventory is81. A fresh process reproduces exactly this inventory-only difference
without fitting; other runtime fields and all133 frozen source hashes match.
See runtime-inventory-diagnosis.json. This is a reproducible inventory guard issue,
not evidence of changed model settings. Do not edit frozen code, metadata,
protocol or service to suppress it. No guard bypass has been installed.
Before recovery, all raw/input/source/runtime/service fingerprints passed again;
both completed checkpoints/receipts, frozen tensor equality, both99-row calibration
grids, selected rules and predictions replayed exactly. Available RAM23GiB,
GPU10,574MiB free, disk663GiB; no runner existed. The same unchanged service was
started30November00:07:52 CET, PID3591367, using preserved completed progress.
Expect this same guard issue after subsequent C fits; after confirming the exact
same cause, resources, fresh-process frozen fingerprints, completed artifacts and
absence of a runner, resume ONLY this same service/checkpoint. Preserve/report
every failure and restart. Never relax the integrity guard or alter settings.
At00:10 CET, short-no-roll seed43 B calibration is complete and its C adaptation
is running in epoch1/10, batch1500/1806, in the same PID3591367. All completed
receipts and133 frozen source hashes match. Snapshot:
docs/research/tables/transfer-adaptation-2026-11-29/monitoring-20261129T231015Z.json.
The sole prior prelaunch loader issue was corrected before the execution freeze;
its original failure log and regression test remain preserved. No assessment or
joint18-rule freeze yet. Continue all9 fits/18 rules, then independent verification
and publication of288 metric rows. Three-hour follow-up remains active. Old study
services remain disabled. Current execution supersedes proposal-only notes below.

**29 November 2026 — user authorized execution: “no do it”.**
This supersedes the proposal-only status immediately below. Implement and run
the approved B/C comparison across all three source techniques and seeds42/43/44:
nine frozen-weight target calibrations and nine limited adaptations from existing
Mission1 context-arm weights. Read docs/research/transfer-adaptation-protocol-2026-11-29.md.
Only channel_emb.weight and out_head weight/bias adapt; ten epochs, batch32.
No fresh random-weight Mission2, multi-domain or DG experiment. Preserve old
results/services. Implementation/preflight is in progress; no new worker has yet
started. New output transfer_adaptation_20261129_v1; planned service
esa-transfer-adaptation.service. Freeze all18 B/C decisions before assessment.
The existing transfer-learning-proposal-follow-up automation has been updated to
the authorized execution scope and retains explicit three-hour status messages.
Do not request this authorization again. See the execution protocol for testing,
fingerprints, verification,288 metric rows, publication and interpretation limits.

**29 November 2026 — transfer-learning proposal only; awaiting user review.**
The supervisor prefers transfer learning over another fresh Mission2 training
campaign. The user explicitly answered "Prepare a research proposal first".
The requested unchanged-weight Mission1-to-Mission2 test is already complete
for all nine context-arm source models and both scaling conditions; do not
repeat it or restart completed services. The new proposal is
docs/research/mission1-to-mission2-transfer-proposal-2026-11-29.md.
It recommends a frozen-weight target-calibration control followed, only if
approved, by adaptation of source channel embeddings/output layer across all
three techniques and seeds. Multi-domain learning and strict source-only domain
generalization are distinguished. No new training, inference campaign or
threshold fitting has started or been authorized. Read-only calibration-label
inventory found five Mission2 anomalies, all before July2001; the later block
has none. Any future benchmark reuse must remain explicitly exploratory.
Three-hour status messages are scheduled by the new automation
transfer-learning-proposal-follow-up. While awaiting review, say so plainly;
do not invent running progress, treat elapsed time as permission, or add new
experiments. The prior completed study remains preserved and closed below.

**25 November 2026 — cross-mission v2 verified, published and closed.**
All 18 fresh runs and 18 transfer conditions finished normally. Service exit:
25 November 16:30:09 CET, zero restarts. Joint selection freeze: 15:58:36 CET,
before assessment arrays. All 778 completion-file hashes, 183 raw fingerprints,
133 frozen sources/settings/runtime, all 120 calibration grids (11,880 candidates),
1,560 exact inference spots, 720 metric rows and 32,814 detected/missed ID records
passed. Independent pandas checks passed 1,361,191 source/age/mask samples across
all eight splits. All 203 tests passed. Approved workbook now has two additive
sheets, 360 rows containing both scopes, with all three historical sheets' cells,
formulas and styles verified unchanged.
Primary whole-system mean F0.5, short/masked/expanded: Mission1
0.526498/0.589682/0.690503; Mission2 0.719673/0.635863/0.789561.
Mission2 gains mainly concern rare events: eight of nine fresh models detect
zero of six anomalies; masked seed43 detects one. Frozen-source transfer alarms
continuously: F0.5=0 and nominal-time FPR=100% in all nine models. Target-training
normalization also leaves excessive false alarms. No robust-target or useful
transfer claim. All seeds/failures retained; v1 remains unchanged and disabled.
Report: docs/research/cross-mission-results-2026-11-25.md. Evidence under
 docs/research/tables/cross-mission-2026-11-20-v2/.
All 36 W&B evaluation runs were published and their 720 cloud metric rows
downloaded and verified. The results/report/workbook commit
021098a6894396fbda692909d9301b30c6295e1d was pushed and confirmed on origin/main.
The public [essential-artifact Release](https://github.com/kamyarfaz/ESA-ADB/releases/tag/cross-mission-whole-system-2026-11-25)
contains the verified backup.
Fresh downloads of all seven archives passed SHA256 verification, including all
1,089 member files, the manifest and checksum list. See release-verification.json
in the evidence directory. Raw channel archives are not duplicated; their
fingerprints and historical backups remain preserved. The existing external-drive
copy is untouched; this is not a new full-project migration verification.
Verified report and artifact links were delivered in this chat. The completed
v2 service is now disabled/inactive, PID0, Result=success; v1 stays disabled/failed
with PID0. The three-hour automation cross-mission-channel-and-transfer-study
was deleted after delivery. See completion-cleanup.json. Do not restart either
service or launch new experiments without a new user request.

**25 November 2026, 09:42 CET — two Mission1 expanded-input runs complete; 17/18.**
Completed: all nine Mission2 runs, all three Mission1 short-no-roll runs, all
three Mission1 masked-method runs, and Mission1 expanded-input seeds42/43.
All seventeen trained-artifact receipts pass SHA256 verification. The final
planned run, Mission1 expanded-input seed44, is at epoch25/40, batch7900/10919.
The same single GPU worker PID3387197 is active with zero restarts and no
observed v2 errors. All 133 frozen sources, settings/package versions, input
selection/preparation receipts and installed service definition match.
Host19GiB available, GPU8,057MiB free while the expanded-input model is training,
disk672GiB free. Failed v1 remains disabled with no runner. No joint selection
freeze or assessment arrays/results. Continue this final training run in the
same service, then the joint freeze, fresh assessment and predefined transfer
assessment. Independent calibration/inference/metric replay and final publication
remain pending; raw/prepared array hashes were not repeated in this routine
check. Snapshot:
docs/research/tables/cross-mission-2026-11-20-v2/monitoring-20261125T0841Z.json.
The prior 15/18 milestone commit was confirmed on origin/main. No service
intervention, protocol change or completion cleanup.

**23 November 2026, 15:28 CET — all Mission1 masked-method runs complete; 15/18.**
Completed: all nine Mission2 runs, all three Mission1 short-no-roll runs, and all
three Mission1 masked pretraining plus fine-tuning runs. All fifteen
trained-artifact receipts pass SHA256 verification. The first Mission1
expanded-input run, seed42, is at epoch2/40, batch4900/10919. The same single GPU
worker PID3387197 is active with zero restarts and no observed v2 errors.
All 133 frozen sources, settings/package versions, input selection/preparation
receipts and installed service definition match. Host18GiB available,
GPU8,182MiB free while the expanded-input model is training, disk682GiB free.
Failed v1 remains disabled with no runner. No joint selection freeze or
assessment arrays/results. Continue the three Mission1 expanded-input runs
(one active) in the same service, then the joint freeze and planned assessment.
Independent calibration/inference/metric replay remains pending; raw/prepared
array hashes were not repeated in this routine check. Snapshot:
docs/research/tables/cross-mission-2026-11-20-v2/monitoring-20261123T1427Z.json.
No service intervention, protocol change or completion cleanup.

**23 November 2026, 09:25 CET — second Mission1 masked-method run complete; 14/18.**
Completed: all nine Mission2 runs, all three Mission1 short-no-roll runs, and
Mission1 masked pretraining plus fine-tuning seeds42/43. All fourteen
trained-artifact receipts pass SHA256 verification. The final Mission1
masked-method run, seed44, is in pretraining at epoch19/40, batch800/10919.
The same single GPU worker PID3387197 is active with zero restarts and no
observed v2 errors. All 133 frozen sources, settings/package versions, input
selection/preparation receipts and installed service definition match.
Host12GiB available, GPU9,511MiB free while training, disk682GiB free.
Failed v1 remains disabled with no runner. No joint selection freeze or
assessment arrays/results. Continue this run, then the three Mission1
expanded-input runs in the same service. Independent calibration/inference/metric
replay remains pending; raw/prepared array hashes were not repeated in this
routine check. Snapshot:
docs/research/tables/cross-mission-2026-11-20-v2/monitoring-20261123T0824Z.json.
No service intervention, protocol change or completion cleanup.

**23 November 2026, 00:25 CET — first Mission1 masked-method run complete; 13/18.**
Completed: all nine Mission2 runs, all three Mission1 short-no-roll runs, and
Mission1 masked pretraining plus fine-tuning seed42. All thirteen trained-artifact
receipts pass SHA256 verification. The second Mission1 masked-method run, seed43,
is in pretraining at epoch7/40, batch4300/10919. The same single GPU worker
PID3387197 is active with zero restarts and no observed v2 errors. All 133 frozen
sources, settings/package versions, input selection/preparation receipts and the
installed service definition match. Host18GiB available, GPU9,819MiB free while
training, disk683GiB free. Failed v1 remains disabled with no runner. No joint
selection freeze or assessment arrays/results. Continue this run, masked-method
seed44, then three Mission1 expanded-input runs in the same service. Independent
calibration/inference/metric replay remains pending; raw/prepared array hashes
were not repeated in this routine check. Snapshot:
docs/research/tables/cross-mission-2026-11-20-v2/monitoring-20261122T2324Z.json.
No service intervention, protocol change or completion cleanup.

**22 November 2026, 18:26 CET — all Mission1 short-no-roll runs complete; 12/18.**
Completed: all nine Mission2 runs and all three Mission1 short-no-roll runs.
All twelve trained-artifact receipts pass SHA256 verification. Mission1 masked
pretraining plus fine-tuning seed42 has completed its 20 masked epochs and is
at epoch21/40, batch400/10919, in short-no-roll fine-tuning. The same single GPU
worker PID3387197 is active with zero restarts and no observed v2 errors.
All 133 frozen sources, settings/package versions, input selection/preparation
receipts and installed service definition match. Host18GiB available,
GPU9,333MiB free while training, disk683GiB free. Failed v1 remains disabled
with no runner. No joint selection freeze or assessment arrays/results.
Continue the three Mission1 masked-method runs (one active), then three expanded
input runs in the same service. Independent calibration/inference/metric replay
remains pending; raw/prepared array hashes were not repeated in this routine
check. Snapshot:
docs/research/tables/cross-mission-2026-11-20-v2/monitoring-20261122T1726Z.json.
No service intervention, protocol change or completion cleanup.

**22 November 2026,06:13 CET — second Mission1 run complete;11/18.**
Completed: all nine Mission2 runs and Mission1 short-no-roll seeds42/43.
All eleven trained-artifact receipts pass SHA256 verification. Mission1
short-no-roll seed44 is at epoch3/40 batch4500/10919. The same single GPU worker
PID3387197 is active with zero restarts and no observed v2 errors. All133 frozen
sources, settings/package versions, input selection/preparation receipts and
installed service definition match. Host18GiB available, GPU9,265MiB free while
training, disk683GiB free. Failed v1 remains disabled with no runner. No joint
selection freeze or assessment arrays/results. Continue this run, then three
Mission1 masked-method and three expanded-input runs in the same service.
Independent calibration/inference/metric replay remains pending; raw/prepared
array hashes were not repeated during this routine check. Snapshot:
docs/research/tables/cross-mission-2026-11-20-v2/monitoring-20261122T0513Z.json.
No intervention, protocol change or completion cleanup.

**21 November 2026,21:12 CET — first Mission1 run complete;10/18.**
All nine Mission2 runs and Mission1 short-no-roll seed42 completed training and
calibration. All ten trained-artifact receipts pass SHA256 verification.
Mission1 short-no-roll seed43 is at epoch8/40 batch10400/10919. The same single
GPU worker PID3387197 is active with zero restarts and no observed v2 errors.
All133 frozen sources, settings/package versions, input selection/preparation
receipts and installed service definition match. Host18GiB available, GPU9,265MiB
free while training, disk683GiB free. Failed v1 remains disabled with no runner.
No joint selection freeze or assessment arrays/results. Continue the current run
and remaining seven Mission1 runs, then the joint freeze and planned assessment.
Independent calibration/inference/metric replay remains pending; this routine
check did not repeat raw/prepared array hashes. Snapshot:
docs/research/tables/cross-mission-2026-11-20-v2/monitoring-20261121T2012Z.json.
No intervention, protocol change or completion cleanup.

**21 November 2026,08:59 CET — all Mission2 training complete;9/18.**
All nine Mission2 runs completed training/calibration across the three techniques
and seeds42/43/44. Every trained-artifact receipt passes SHA256 verification.
Mission1 training has started: m1_short_no_roll_s42 is at epoch2/40,
batch3300/10919. The same single GPU worker PID3387197 is active with zero
restarts and no observed v2 errors. All133 frozen sources, settings/package
versions, input selection/preparation receipts and installed service match.
Host18GiB available, GPU9,265MiB free while training, disk683GiB free. Failed v1
remains disabled with no runner. No joint selection freeze or assessment arrays
exist; Mission2 completion does not permit early assessment. Continue all nine
Mission1 runs in the same service, then the joint freeze and planned assessment.
Independent calibration/inference/metric replay remains pending. Raw/prepared
array hashes were not repeated during this healthy check. Snapshot:
docs/research/tables/cross-mission-2026-11-20-v2/monitoring-20261121T0758Z.json.
No intervention, protocol change or completion cleanup.

**21 November 2026,05:56 CET — second Mission2 expanded-input run complete;8/18.**
Completed: all three Mission2 short-no-roll runs, all three masked-method runs,
and expanded-input seeds42/43. All eight trained-artifact receipts pass SHA256
verification. Expanded-input seed44, the last Mission2 run, is at epoch18/40
batch1700/3070. The same single GPU worker PID3387197 is active with zero restarts
and no observed v2 errors. All133 frozen source hashes, settings/package versions,
selection/preparation receipts and installed service definition match. Host18GiB
available, GPU8,165MiB free while training, disk683GiB free. Failed v1 remains
disabled with no runner. No joint selection freeze or assessment arrays/results.
Continue this run, then nine Mission1 runs in the same service. Independent
calibration/inference/metric replay remains pending; raw/prepared array hashes
were not repeated in this routine check. Snapshot:
docs/research/tables/cross-mission-2026-11-20-v2/monitoring-20261121T0455Z.json.
No service intervention or completion cleanup.

**20 November 2026,23:50 CET — first Mission2 expanded-input run complete;7/18.**
Completed: all three Mission2 short-no-roll runs, all three masked-method runs,
and expanded-input seed42. All seven trained-artifact receipts pass SHA256 checks.
Expanded-input seed43 is at epoch8/40 batch400/3070. The same single GPU worker
PID3387197 is active, with zero restarts and no observed v2 errors. All133 frozen
source hashes, settings/package versions, selection/preparation receipts and the
installed service definition match. Host16GiB available, GPU8,165MiB free while
training, disk683GiB free. Failed v1 remains disabled with no runner. No joint
selection freeze or assessment arrays/results. Continue this run, expanded-input
seed44, then the nine Mission1 runs. Independent calibration/inference/metric
replay remains pending; raw/prepared array hashes were not repeated in this
routine check. Snapshot: docs/research/tables/cross-mission-2026-11-20-v2/
monitoring-20261120T2249Z.json. No service intervention or completion cleanup.

**20 November 2026,20:48 CET — Mission2 masked method complete;6/18.**
All three Mission2 short-no-roll and all three masked-pretraining-plus-fine-tuning
runs completed training/calibration. All six trained-artifact receipts pass SHA256
verification. The first expanded-input run, m2_expanded_short_no_roll_s42, is at
epoch23/40 batch400/3070. One active GPU worker PID3387197, zero restarts and no
observed v2 errors. All133 frozen sources, settings/package versions, input
selection and preparation receipt hashes match; installed service matches source.
Host18GiB available, GPU8,165MiB free while training, disk683GiB free. V1 remains
failed/disabled with no runner. No joint selection freeze or assessment arrays.
Continue the three Mission2 expanded-input runs, then nine Mission1 runs with
the same service/settings. Independent calibration/inference/metric replay is
still pending; this routine check did not repeat raw/prepared array hashes.
Snapshot: docs/research/tables/cross-mission-2026-11-20-v2/
monitoring-20261120T1947Z.json. No intervention or completion cleanup.

**20 November 2026,17:44 CET — second masked-method run complete;5/18.**
Completed: all three Mission2 short-no-roll repeats and masked-pretraining plus
fine-tuning seeds42/43. All five trained-artifact receipts pass SHA256 verification.
Masked-method seed44 is fine-tuning at epoch35/40 batch2600/3070, after20 masked
epochs. Same single GPU worker PID3387197, zero restarts and no observed v2 errors.
All133 frozen sources, settings/package versions, input selection and preparation
receipt hashes match. Host18GiB available, GPU9,339MiB free, disk684GiB free.
No joint selection freeze or assessment arrays/results. Next are the three
Mission2 expanded-input runs, then nine Mission1 runs. Continue the same service;
independent calibration/inference/metric replay remains pending. Routine check
did not repeat raw/prepared array hashes. Snapshot:
docs/research/tables/cross-mission-2026-11-20-v2/monitoring-20261120T1641Z.json.
No service intervention or completion cleanup.

**20 November 2026,14:44 CET — first masked-method run complete;4/18.**
Completed: all three Mission2 short-no-roll repeats and masked-pretraining plus
fine-tuning seed42. All four trained-artifact receipts pass SHA256 verification.
Seed43 of the masked method is now fine-tuning at epoch24/40 batch2100/3070,
having completed20 masked epochs. Same active GPU worker PID3387197, zero
restarts and no observed v2 errors. All133 frozen sources, settings/package
versions, selection and preparation receipt hashes match. Host21GiB available,
GPU9,339MiB free, disk684GiB free. No joint freeze or assessment arrays/results.
Continue unchanged; independent calibration/inference/metric replay remains
pending. Snapshot: docs/research/tables/cross-mission-2026-11-20-v2/
monitoring-20261120T1343Z.json. No service intervention or completion cleanup.

**20 November 2026,11:47 CET — Mission2 short-no-roll complete;3/18.**
All three Mission2 short-no-roll seeds42/43/44 completed training/calibration;
their complete trained-artifact receipts passed hash verification. The service
advanced to m2_pretrain_finetune_s42, observed epoch5/40 batch2400/3070, still in
the20-epoch masked-pretraining phase. Same single GPU worker PID3387197, zero
restarts and no observed v2 failures. All133 frozen sources, settings/package
versions, selection and preparation receipts remain unchanged. Host RAM21GiB,
GPU9,869MiB and disk684GiB available. No intervention or protocol changes.
Joint selection freeze and assessment remain pending; no detection scores are
ready to report. Independent calibration/inference/metric replay remains required
after computation. Snapshot: tables/cross-mission-2026-11-20-v2/
monitoring-20261120T1046Z.json under docs/research. Continue the same service.

**20 November 2026,10:52 CET —2/18 v2 runs complete.**
Mission2 short-no-roll seeds42 and43 completed training/calibration; all saved
completion artifact hashes pass. Seed44 is at epoch30/40 batch2900/3070. One
active GPU worker PID3387197, zero restarts and no observed training errors.
All133 frozen source hashes still match. No joint selection freeze or assessment
arrays/results yet. Next is the masked-pretraining technique after this third
short-no-roll run. Continue the same service and scheduled three-hour updates.

**20 November 2026,04:43 UTC — first v2 run complete;1/18.**
Mission2 short-no-roll seed42 completed40 epochs/calibration; every artifact in
its trained.json receipt passed SHA256 verification. Seed43 is now training,
observed epoch1/40 batch900/3070. The same service/GPU worker PID3387197 remains
active with zero restarts and no observed v2 failure. All133 frozen source hashes,
settings/package versions, input selection and preparation receipt hashes match.
This healthy check does not replace final independent calibration/inference replay.
No joint18-selection freeze or assessment arrays/results exist. Available host
RAM21GiB, GPU9,363MiB free, disk684GiB free; no intervention needed. Continue the
same service and three-hour updates. Snapshot receipt:
docs/research/tables/cross-mission-2026-11-20-v2/monitoring-20261120T0442Z.json.

**20 November 2026,01:44 UTC — approved v2 verified and training live.**
V2 independent preparation passed583,991 pandas raw value/age/availability/mask
checks plus all split hashes and nominal-window/scaler checks. Nominal windows:
M2=98,224, M1=349,383 (exact approved diagnostic count), transfer=57,768.
Existing tiny-IQR fallback1 applies toM2channels27/26 andM1channels64/65; no scaler
rule was changed. Full-array amendment audit passed: all M2/transfer arrays are
byte-identical to v1; M1 times/ages and every unamended value/availability are
unchanged. Only62/63 gained finite observations aged>600s and<=900s. Panels/map
and transfer normalization are unchanged. All183 raw and133 new source hashes
verified; v1 preservation receipt covers131 original sources/five old splits/log.
One GPU worker PID3387197 belongs to esa-cross-mission-study-v2.service, observed
active/enabled with zero restarts. First run m2_short_no_roll_s42 was at epoch1/40,
batch700/3070 at01:44 UTC;0/18 completed. Inspect live state rather than reusing
this snapshot. No v2 failure, selections or assessment outputs exist at this time.
Failed v1 remains intact and its service is now disabled; do not restart it.
New source/settings/runtime/preparation freeze is in v2 preparation_frozen and
frozen/protocol.json. Do not edit listed dependencies after launch. Frozen source
backup: /home/k_faz/project-backups/cross-mission-v2-source-20261120.
Compact verification: docs/research/tables/cross-mission-2026-11-20-v2/.
Continue the existing three-hour status automation, all18 sequential training
runs, joint selection freeze,720-row independent assessment audit, W&B/report/
additive workbook/GitHub Release publication and verified delivery. No completion
cleanup yet. Preserve all seeds and failures; no assessment-driven tuning.

**20 November 2026 — cadence amendment explicitly approved; v2 preflight.**
The user answered "Approve the 15-minute revision (Recommended)". This supersedes
the pending-decision notes below. Implemented the separate v2 protocol at
docs/research/cross-mission-whole-system-protocol-v2-2026-11-20.md and module
esa_thesis/cross_mission_study_v2.py. Only Mission1 channels62/63 now accept
observations up to900s old; every other input, including Mission2 transfer,
retains600s. All18 jobs, panels, map, splits, epochs, batch and selection gates
remain unchanged. No assessment data was used to choose this revision.
The full203-test suite passed17.000s, including6 new cadence/preparation tests;
synthetic GPU batch32 preflight passed. Original131 frozen source files and
protocols/logs were copied and hash-verified under
/home/k_faz/project-backups/cross-mission-v1-20261120. Original v1 stays intact.
New output: results_longrun/cross_mission_transfer_20261120_v2.
New service: esa-cross-mission-study-v2.service; log:
/home/k_faz/project-backups/run-logs/cross-mission-study-v2-20261120.log.
At this entry v2 has not launched: complete preservation/raw checks, install the
new service and disable old v1, then let the new pipeline rebuild all five
train/calibration splits and pass independent pandas preparation verification
before any neural training. Source/runtime/settings freeze at preparation start.
Keep one sequential worker, verify actual live state, and retain all failures.
The three-hour follow-up was updated through the app to reference approval/v2.
The original720-row verification/publication/delivery scope remains outstanding.

**18 November 2026, 13:30 UTC follow-up — preparation failed; 0/18 runs started.**
The new service is failed/inactive (MainPID0, exit1, zero restarts), having stopped
at07:55:43 UTC in independent Mission1 preparation verification with
`No nominal training windows`. Mission2 training and calibration source preflight
passed, but the all-mission gate prevented neural training. No new checkpoints,
calibration selections or assessment predictions exist. This supersedes the
launch snapshot below. The service has NOT been restarted or completed.

Cause confirmed from Mission1 training2000–2005: channels62/63 both update at a
median and99th-percentile interval900s. The frozen600s age limit leaves each with
zero complete256-row windows. There are3,743,123 complete nominal individual
rows, but no usable contiguous windows. This is a preparation-design failure,
not a failed neural seed or GPU/RAM exhaustion. Current resources were sufficient:
10GiB available RAM,698GiB disk free,10,127MiB GPU free, no GPU compute process.

Read docs/research/cross-mission-cadence-amendment-proposal-2026-11-18.md.
A full finite-value pandas training-only diagnostic confirms that900s hold for
these two inputs only would give349,383 nominal windows. This is an unlaunched
feasibility check, not detection performance. An earlier2700s age-only diagnostic
is preserved but is not the recommended rule. Existing v1 files remain frozen.

An explicit approval question is pending: allow a separately versioned protocol
with900s forM1channels62/63 and600s for every other input, preserving the18-run
design and transfer map, or keep the study stopped under the frozen rule. The
current heartbeat explicitly forbids changing frozen settings to bypass failure;
do not implement or launch a revised protocol without the user's answer. Elapsed
time is not approval. Do not rerun the unchanged v1, whose failure is deterministic.
Keep the three-hour status follow-up active and report the honest stopped state.
After approval, preserve v1, implement/test/refreeze the revision with one worker,
and complete the original verification/publication/delivery scope. No result or
completion cleanup has occurred. Compact diagnostic evidence is in the current
cross-mission table directory. The13:36 UTC integrity recheck passed131 frozen
source files, all183 raw files and all5 prepared split receipts/arrays, along
with settings/runtime/selection and installed service bytes. Receipt:
tables/cross-mission-2026-11-18/failure-integrity-verification.json under
docs/research. Automation was updated through the supported app tool to preserve
the pending-approval constraint and explicit3h status requirement.

**18 November 2026 — research verified; new sequential service preparing data.**
New report: docs/research/cross-mission-channel-research-2026-11-18.md.
Execution protocol: docs/research/cross-mission-whole-system-protocol-2026-11-18.md.
All183 raw fingerprints and saved training caches verified; independent replay
passed5,600 profile values, five mapping costs/constraints and24 coverage records.
The old Mission2 base8/expanded11 cover training annotations for14/198 events and
1/21 anomalies. Matching only Mission1 families covers19/198. A13-input behavioral
map was fixed for existing-weight transfer, but none of its associations survives
all4 leave-season-out checks; no physical sensor equivalence is established.
Fresh panels use nominal medoids from all13 target groups in each mission, and
one companion per nonsingleton group for expanded inputs (25M1/26M2). These cover
M2 training annotations192/198 and198/198 respectively; these are coverage, NOT
detection scores. M1 new coverage65/95 and73/95; retain all whole-system IDs.
Source module esa_thesis/cross_mission_study.py leaves old modules unchanged.
Plan:18 sequential40-epoch fresh runs, batch32, M2 first then M1, three methods
and seeds42–44, whole-system2006(M1)/Jan–Sep2001(M2) calibration. Same assessment
periods as prior mission studies. Jointly freeze all18 before any new assessment.
Then evaluate9 prior M1 context-arm models on M2 in2 predefined scaling conditions,
same source weights/rules, no target threshold tuning. Expected720 metric rows.
197 tests passed15.394s; synthetic batch32 GPU preflight passed (peak2.19GB).
Service esa-cross-mission-study.service installed/enabled and observed active,
one runner PID285163, zero restarts. This is a launch snapshot; inspect live state.
It is preparing raw causal data, then automatically runs an independent pandas
source/mask/scaler preflight before neural training. No new assessment scores yet.
Source/runtime/settings are frozen in preparation_frozen/protocol.json; do not
edit frozen modules, protocols, tests or listed scripts. New verification/report
scripts can be added outside that frozen dependency inventory. Output and log:
results_longrun/cross_mission_transfer_20261118_v1;
/home/k_faz/project-backups/run-logs/cross-mission-study-20261118.log.
Initial research coverage failed on UTC-naive comparison; repaired before service
freeze, with identical mapping outputs, preserving failed attempt/source. No
training failure. Automation cross-mission-channel-and-transfer-study updated
with concrete service/protocol and explicit3h healthy progress. Future work:
monitor through computation, independently audit all selections/inference/predictions/
metrics/IDs, publish W&B/report/additive workbook and verified Release backup,
deliver actual results, then disable service/delete follow-up. No best-seed or
assessment-driven tuning, new experiments, MOSAD or historical artifact changes.

**18 November 2026 — new cross-mission research/training authorized.**
The user is dissatisfied with the Mission2 outcome and explicitly requests deeper
research into channel semantics/behavior, fresh training and whole-system
assessment in both missions, and evaluation of the existing Mission1 40–47 plus
extra-input models on Mission2. They confirmed whole-system events with separate
training/calibration/assessment periods (not training on all years). This
supersedes the completed-study hold below. Preserve every historical artifact.
Research protocol: docs/research/cross-mission-transfer-protocol-2026-11-18.md.
New output: results_longrun/cross_mission_transfer_20261118_v1.
Research has begun; no new neural training or transfer inference launched yet.
First recheck official-v1 raw fingerprints and training-only caches, then quantify
metadata-compatible one-to-one behavior/relationship mapping and training event
coverage. Exact physical temperature/power identities are anonymized; do not
invent them. The public author paper confirms shared anonymous subsystem/unit
names, independently scaled mission clocks and group-normalized values.
The source transfer test must distinguish unchanged weights/scalers/rules from
target-training normalization; no assessment-based mapping or seed selection.
Concrete training settings/panels will be frozen after research and preflight.
Automation cross-mission-channel-and-transfer-study created ACTIVE via supported
app tool, every3hours. User explicitly requests healthy progress too. Do not
restart either completed service. Disable the new completed service/delete its
follow-up only after independently verified delivery. Current research log:
/home/k_faz/project-backups/run-logs/cross-mission-channel-audit-20261118.log.

**15 November 2026 — Mission 2 computation and independent verification complete.**
All9 runs completed40 epochs and assessment, zero service restarts or failed runs.
Joint selections froze2026-11-15T17:39:20.283971Z before assessment preparation.
Service is inactive/success and disabled after verified delivery. Do not train
again or alter selections. Independent audit passed322 completion hashes, raw/
source/runtime checks,60 grids/5,940 candidates,564 exact inference spots across
69 checkpoints/passes,144 metric rows and7,119 event-ID records. Independent raw
assessment lookup passed204,655 sampled value/availability/age checks. Full suite
189 tests passed. Verification remains sampled neural/source replay, not full
second inference. Audit files: docs/research/tables/mission2-three-technique-2026-11-14/.
Primary pooled mean F0.5 (selected eight / whole system): short-no-roll
0.413341/0.137489; masked0.367278/0.218775; expanded0.481984/0.189472.
Recall is low; expanded inputs improve selected F0.5 seeds42/43 but worsen44.
No robust target achievement or consistent cross-seed improvement. Assess period
2001-10-01 through2003-06-30, not Mission1's2007–2013; all outcomes retained.
Report: docs/research/mission2-three-technique-results-2026-11-15.md.
All9 separate W&B evaluations published and144 downloaded metric rows verified.
Workbook adds72 rows with separate scope columns/both definitions; both historical
sheets' cell values/formulas/styles unchanged. Root approved workbook updated.
Essential artifacts published to GitHub Release mission2-three-technique-2026-11-15.
Fresh downloads passed SHA256 and every member check:444 campaign/provenance files
plus55 raw-metadata/test/log support files, five archives total. Compact results,
report and workbook pushed in commit2c85590. Release verification receipts saved
in the table directory. Existing full external-drive copy remains preserved;
this essential-artifact backup does not certify unrelated migration exceptions.
Verified report/results/workbook/backup delivered in the chat. Service confirmed
inactive/disabled; automation mission-2-three-technique-study deletion confirmed
by the supported app tool (deleteStatus: deleted). Completion cleanup finished.
No further experiments are authorized here.

**15 November 2026 — Mission 2 all-three-technique study launched; preflight passed.**
The user now explicitly authorizes all three techniques and status messages every
three hours. This supersedes the earlier hold below. Nine fresh sequential runs:
short-no-roll, masked pretraining+short-no-roll, expanded-input short-no-roll,
each seeds42/43/44. Base inputs58,59,75,76,77,83,84,85; the frozen training-only
ranking selected extra inputs90,86,89 for the third method. No Mission1 channel-ID
or weight transfer. No new Mission1 ablation or MOSAD is launched by this task.
Execution protocol: `docs/research/mission2-three-technique-protocol-2026-11-14.md`.
Runner: `esa_thesis/mission2_study.py`, a process-local adapter to the unchanged
context-expansion training/checkpoint engine. All old artifacts remain preserved.
Output: `results_longrun/mission2_three_technique_20261114_v1`.
Prepared train2000 and calibration2001Jan–Sep at18seconds, label-independent
causal values and training-median imputation. All methods share98,228 eligible
nominal windows (1,535 batches/epoch). Every extracted M2 raw input matches the
prior official-archive-verified receipt. Independent preflight passed152,515
source-value/availability/age checks and sampled exclusion-mask checks; all
prepared file hashes match. Complete suite186 tests passed; five new boundary/
scope/tail tests included. Assessment starts2001-10-01 and ends at common base
record end2003-06-30; its values are not prepared until all nine selections freeze.
Report selected-eight and system scopes, Anomaly+Rare Event primary and anomaly-only
secondary (rare intervals neutral), annual and pooled, all seeds and failures.
Service definition: `scripts/research/esa-mission2-study.service`. Live launch
verified: active/enabled, one runner PID4143424, no restarts, first run
`short_no_roll_s42` epoch1/40 with checkpoint saved and W&B online:
https://wandb.ai/kamyarfaz-politecnico-di-torino/esa-thesis-finetuning/runs/m2-1114-01-s42 .
All frozen source hashes and installed service bytes match; implementation/protocol
commit6ba75e7 pushed. Evidence: tables/mission2-three-technique-2026-11-14/
launch-verification.json under docs/research. Check live status on every follow-up;
this PID/epoch is only a launch snapshot. Log:
`/home/k_faz/project-backups/run-logs/mission2-study-20261114.log`.
Automation `mission-2-three-technique-study` created ACTIVE every3hours; user
explicitly requests periodic status even if healthy. No duplicate runner; preserve
frozen source/settings/data/runtime, inspect resources/cause before same-checkpoint
recovery. Independently verify calibration/inference/predictions/metrics/IDs before
publishing results, update report/workbook/W&B, commit compact evidence and verify
fresh-download Release artifacts. Disable service/delete follow-up after delivery.

**14 November 2026, 22:01 UTC — completed-study follow-up deleted.**
The supported `automation_update` delete call succeeded for
`complete-three-technique-input-expansion`, returning `deleteStatus: deleted`.
This resolves the administrative cleanup failure recorded below. Research results
were already verified and delivered; the completed service remains disabled.
No new training or assessment was started. The Mission 2/targeted-ablation work
still awaits the user's follow-up confirmation, as stated in the next entry.

**14 November 2026 — supervisor's Mission 1/Mission 2 comparison takes priority; outcome only.**
The user supports a targeted 33-only/49-only/both and target-only scoring study,
but explicitly prioritizes the quicker mission-channel investigation and wants
its outcome before confirming further engagement. Do not launch either training
campaign until that follow-up confirmation. The requested descriptive research
already exists in the two 2 November reports below; reviewed it rather than
duplicating analysis. Rechecked all 20 correspondence-study and 19 all-channel
study output hashes against their completion manifests: no mismatches. Read the
independent replay receipts and confirmed anonymization details against the ESA
author paper, Supplementary 2.3. This is an evidence review and integrity recheck,
not a new correlation computation or Mission 2 assessment.
Findings: channel IDs do not transfer; M2 40–47 are not M1's target measurements.
Shared anonymized subsystem/unit metadata supports analogous families, not known
physical sensor identities or an eight-to-eight map. M2 75/76/77/83/84/85 and
70/71/72/78/79/80 have strongly correlated levels and changes; 58/59 share levels
but weak changes. Candidate M2 inputs remain 58/59/75/76/77/83/84/85, pending an
approved protocol. Separately trained M2 models could be evaluated against M2
system events, but detection performance and direct weight transfer are untested.
Reports: `docs/research/mission-cross-channel-results-2026-11-02.md` and
`docs/research/all-channel-correlation-results-2026-11-02.md`. Training-only
diagnostic periods remain M1 2000–2005 and M2 2000; no later data used anew.
The completed context-expansion service must remain disabled. Its obsolete
follow-up has now been deleted, as recorded above.

**13 November 2026 — verified results delivered; only follow-up deletion remains blocked.**
All 18 runs completed 40 epochs. The joint freeze was written at 11:43:46 UTC,
before assessment; all 18 assessments completed at 12:19:39 UTC. The user service
exited successfully and is now inactive and disabled after verified delivery.
Do not restart training or change the frozen package, settings or data.
Independent audit passed all 599 completion-file hashes, four prepared data hashes,
frozen source/runtime/plan, 18 training and assessment receipts, 120 calibration
grids (11,880 candidates), refitted training scalers, 1,416 exact inference spots
across 138 checkpoint/split checks, continuous predictions, all 288 metric rows
and 5,724 detected/missed ID records. The original 178-test suite and three new
verifier boundary tests passed. All 18 training W&B runs are finished; 18 separate
evaluation runs were published and all 288 cloud table rows downloaded and checked.

Pooled target 40–47 F0.5 means, fresh control → added33/49 (seeds42/43/44):
- Short-no-roll: 0.848385 → 0.910879; paired deltas +0.014611/+0.043140/+0.129730.
- Masked pretraining + short-no-roll: 0.827188 → 0.909984; deltas −0.020527/+0.165002/+0.103913.
- Retaining14/21/29: 0.244716 → 0.819257; deltas +0.452198/+0.739203/+0.532222.
The third family's fresh controls perform poorly, and added-input seeds43/44 have
nominal-time FPR 5.9101%/5.8776%; F0.5 alone must not hide this failure.
All seeds and both scopes are retained. Historical system-selected references
are descriptive comparisons, not matched controls. No robust target or independent
generalization claim: three seeds, reused benchmark, additional compute and
input-and-score expansion remain material limitations.

Academic report: `docs/research/context-expansion-results-2026-11-13.md`.
Evidence: `docs/research/tables/context-expansion-2026-11-04/verification.json`,
`verified_results.csv`, `paired_changes.csv`, `verified_event_ids.csv`,
`wandb-evaluation.json`, `wandb-cloud-verification.json`.
Canonical workbook updated with a separate Input expansion sheet: 144 model/period
rows containing both scopes (288 metric rows), pooled results first. All 39 prior
rows and original values/styles/views/tables/dimensions remain unchanged, checked
against `outputs/context-expansion-20261113/workbook-before.xlsx`.
Results/report/workbook/code pushed at `0c31a8e655be269f7d7f903640d4950c547cd72b`.
Remote report and workbook blobs match local Git objects. Essential artifacts:
https://github.com/kamyarfaz/ESA-ADB/releases/tag/context-expansion-2026-11-13 .
All six Release assets were freshly downloaded; all four archives and every one
of their 732 members passed SHA256 checks. Evidence: `release-verification.json`
and `delivery.json` in the table directory. The full external-drive copy remains
preserved; this scoped backup does not close historical migration exceptions.

Only administrative cleanup remains. `automation_update` view/delete calls fail
with `MCP -32000: Codex app tool request failed`. The follow-up file still says
ACTIVE; deletion has NOT been verified. No raw scheduler/database changes were
made. On the next heartbeat, retry deletion of
`complete-three-technique-input-expansion` through the supported tool only.
Do not restart the disabled service, rerun the completed audit, retrain, or republish
unchanged results. If the same app-tool error persists, remain quiet unless user
action becomes necessary. Scientific verification and delivery are complete.

**13 November 2026, 03:51 UTC — 17 of 18 training runs complete.**
The third technique's seed44 control completed all 40 epochs at 01:34 UTC.
It selected epoch5 using 2006 calibration only; this is not an assessment result.
Rechecked all 438 artifact hashes across seventeen completed runs, their 40-epoch
histories, 112 retained calibration grids, terminal checkpoints and selected-copy
consistency. W&B runs01–17 are finished with matching configs.
The final run18/18, `expanded_short_no_roll_s44_context`, is at epoch9 with W&B running:
https://wandb.ai/kamyarfaz-politecnico-di-torino/esa-thesis-finetuning/runs/ctx1104-18-s44 .
Exactly one unchanged runner (PID4636) is active. Frozen source/dependency/
annotation fingerprints match, with no OOM events or further restart since
9 November. Available host RAM is 25 GiB and free disk is 707 GiB.
Evidence: `docs/research/tables/context-expansion-2026-11-04/seventeenth-run-complete-2026-11-13.json`.
These are integrity/history/cloud checks. Joint freeze, assessment, independent
numerical calibration/inference/metric replay and final delivery remain pending.
Keep the same service and follow-up active; preserve all frozen settings.

**12 November 2026, 18:48 UTC — 16 of 18 training runs complete.**
The third technique's seed43 matched pair is complete. Its expanded-input arm
finished all 40 epochs at 16:22 UTC. Both seed43 arms selected epoch5 using
2006 calibration only; these are not assessment results.
Rechecked all 408 artifact hashes across sixteen completed runs, their 40-epoch
histories, 104 retained calibration grids, terminal checkpoints and selected-copy
consistency. W&B runs01–16 are finished with matching configs.
Only the third technique's seed44 matched pair remains. Run17/18,
`expanded_short_no_roll_s44_control`, is at epoch11 with W&B running:
https://wandb.ai/kamyarfaz-politecnico-di-torino/esa-thesis-finetuning/runs/ctx1104-17-s44 .
Exactly one unchanged runner (PID4636) is active. Frozen source/dependency/
annotation fingerprints match, with no OOM events or further restart since
9 November. Available host RAM is 25 GiB and free disk is 707 GiB.
Evidence: `docs/research/tables/context-expansion-2026-11-04/sixteenth-run-complete-2026-11-12.json`.
These are integrity/history/cloud checks. Joint freeze, assessment, independent
numerical calibration/inference/metric replay and final delivery remain pending.
Keep the same service and follow-up active; preserve all frozen settings.

**12 November 2026, 06:40 UTC — 15 of 18 training runs complete.**
The third technique's seed43 control, retaining inputs14/21/29 alongside40–47,
completed all 40 epochs at 05:58 UTC. It selected epoch5 using 2006 calibration
only; this is not an assessment result.
Rechecked all 378 artifact hashes across fifteen completed runs, their 40-epoch
histories, 96 retained calibration grids, terminal checkpoints and selected-copy
consistency. W&B runs01–15 are finished with matching configs.
Run16/18, `expanded_short_no_roll_s43_context`, is at epoch3 with W&B running:
https://wandb.ai/kamyarfaz-politecnico-di-torino/esa-thesis-finetuning/runs/ctx1104-16-s43 .
Exactly one unchanged runner (PID4636) is active. Frozen source/dependency/
annotation fingerprints match, with no OOM events or further restart since
9 November. Available host RAM is 10 GiB and free disk is 709 GiB.
Evidence: `docs/research/tables/context-expansion-2026-11-04/fifteenth-run-complete-2026-11-12.json`.
These are integrity/history/cloud checks. Joint freeze, assessment, independent
numerical calibration/inference/metric replay and final delivery remain pending.
Keep the same service and follow-up active; preserve all frozen settings.

**11 November 2026, 21:36 UTC — 14 of 18 training runs complete.**
The third technique's seed42 matched pair is complete. Its expanded-input arm,
retaining14/21/29 and adding33/49 alongside40–47, finished all 40 epochs at
20:47 UTC. Both seed42 arms selected epoch15 using 2006 calibration only.
Rechecked all 348 artifact hashes across fourteen completed runs, their 40-epoch
histories, 88 retained calibration grids, terminal checkpoints and selected-copy
consistency. W&B runs01–14 are finished with matching configs.
Run15/18, `expanded_short_no_roll_s43_control`, is at epoch4 with W&B running:
https://wandb.ai/kamyarfaz-politecnico-di-torino/esa-thesis-finetuning/runs/ctx1104-15-s43 .
Exactly one unchanged runner (PID4636) is active. Frozen source/dependency/
annotation fingerprints match, with no OOM events or further restart since
9 November. Available host RAM is 10 GiB and free disk is 709 GiB.
Evidence: `docs/research/tables/context-expansion-2026-11-04/fourteenth-run-complete-2026-11-11.json`.
These are integrity/history/cloud checks. Joint freeze, assessment, independent
numerical calibration/inference/metric replay and final delivery remain pending.
Keep the same service and follow-up active; preserve all frozen settings.

**11 November 2026, 12:37 UTC — 13 of 18 training runs complete.**
The third technique's seed42 control, retaining inputs14/21/29 alongside40–47,
completed all 40 epochs at 10:35 UTC. Its selected epoch is15, using 2006
calibration only; no assessment result is available yet.
Rechecked all 318 artifact hashes across thirteen completed runs, their 40-epoch
histories, 80 retained calibration grids, terminal checkpoints and selected-copy
consistency. W&B runs01–13 are finished with matching configs.
Run14/18, `expanded_short_no_roll_s42_context`, is at epoch8 with W&B running:
https://wandb.ai/kamyarfaz-politecnico-di-torino/esa-thesis-finetuning/runs/ctx1104-14-s42 .
This matched arm adds33/49 to the same retained inputs.
Exactly one unchanged runner (PID4636) is active. Frozen source/dependency/
annotation fingerprints match, with no OOM events or further restart since
9 November. Available host RAM is 14 GiB and free disk is 709 GiB.
Evidence: `docs/research/tables/context-expansion-2026-11-04/thirteenth-run-complete-2026-11-11.json`.
These are integrity/history/cloud checks. Joint freeze, assessment, independent
numerical calibration/inference/metric replay and final delivery remain pending.
Keep the same service and follow-up active; preserve all frozen settings.

**11 November 2026, 03:46 UTC — first two techniques trained; 12 of 18 runs complete.**
All six short-no-roll runs and all six masked-pretraining plus short-no-roll runs
have finished their 40 epochs. The final masked run, seed44 expanded inputs,
completed at 01:16 UTC and selected epoch30 using 2006 calibration only.
Rechecked all 288 artifact hashes across twelve completed runs, their 40-epoch
histories, 72 retained calibration grids, terminal checkpoints and selected-copy
consistency. W&B runs01–12 are finished with matching configs.
Run13/18, `expanded_short_no_roll_s42_control`, is at epoch11 with W&B running:
https://wandb.ai/kamyarfaz-politecnico-di-torino/esa-thesis-finetuning/runs/ctx1104-13-s42 .
This starts the third technique, retaining inputs14/21/29 alongside40–47.
Exactly one unchanged runner (PID4636) is active. Frozen source/dependency/
annotation fingerprints match, with no OOM events or further restart since
9 November. Available host RAM is 14 GiB and free disk is 709 GiB.
Evidence: `docs/research/tables/context-expansion-2026-11-04/masked-pretraining-complete-2026-11-11.json`.
These are integrity/history/cloud checks, not numerical calibration or assessment
verification. Joint freeze, assessment, independent calibration/inference/metric
replay and final delivery remain pending. Keep the same service and follow-up
active; preserve all frozen settings.

**10 November 2026, 21:43 UTC — 11 of 18 training runs complete.**
Masked-pretraining plus short-no-roll seed44 control completed40 epochs at18:54UTC.
Rechecked all270 artifact hashes across eleven completed runs, their40-epoch
histories,68 retained calibration grids, terminal checkpoints and selected-copy
consistency. W&B runs01–11 are finished with matching configs. The latest control
selected epoch25 on2006 calibration; this is not an assessment result.
Run12/18, `pretrain_finetune_s44_context`, is at epoch24 with W&B running:
https://wandb.ai/kamyarfaz-politecnico-di-torino/esa-thesis-finetuning/runs/ctx1104-12-s44 .
Exactly one unchanged runner (PID4636) is active. Frozen source/dependency/
annotation fingerprints match, with no OOM or further restart since9November.
Evidence: `docs/research/tables/context-expansion-2026-11-04/eleventh-run-complete-2026-11-10.json`.
Assessment and joint freeze have not started; independent numerical calibration/
inference/metric replay and final delivery remain pending. The user confirmed
on10November that waiting for the joint freeze before assessment is acceptable;
the earlier request for first-technique results did not authorize early assessment.
Keep the same service and follow-up active; preserve all frozen settings.

**10 November 2026, 15:07 UTC — 10 of 18 training runs complete.**
All six short-no-roll runs and both masked-pretraining arms for seeds42 and43
have finished. Since the previous milestone, seed42 expanded inputs completed
at01:38UTC, seed43 control at07:05UTC and seed43 expanded inputs at13:25UTC.
Rechecked all252 artifact hashes, ten40-epoch histories,64 retained calibration
grids, terminal checkpoints and selected-copy consistency. W&B runs01–10 are
finished with matching configs. Their newly selected epochs are30,25 and35,
respectively, using2006 calibration only; these are not assessment results.
Run11/18, `pretrain_finetune_s44_control`, is now at epoch21 after masked
pretraining, with W&B running:
https://wandb.ai/kamyarfaz-politecnico-di-torino/esa-thesis-finetuning/runs/ctx1104-11-s44 .
The unchanged service is active with exactly one runner (PID4636), matching frozen
source/dependency/annotation fingerprints and no OOM events or further restart
since the9November reboot. Available host RAM is10GiB and free disk709GiB.
Evidence: `docs/research/tables/context-expansion-2026-11-04/tenth-run-complete-2026-11-10.json`.
These are integrity/history/cloud checks. Joint freeze, assessment, independent
calibration/inference/metric replay and final delivery remain pending.
Keep the same service and follow-up active; preserve all frozen settings.

**9 November 2026, 19:38 UTC —7 of18 training runs complete.**
The first masked-pretraining plus short-no-roll run, seed42 control, completed
all40 epochs at19:18UTC. Rechecked all198 artifact hashes across seven completed
runs, their40-epoch histories,52 retained calibration grids, terminal checkpoints
and selected-copy consistency. The masked run retains only epochs25/30/35/40
as calibration candidates, as specified, and selected epoch25 on2006 calibration.
W&B runs01–07 are finished with matching configs. Run8/18,
`pretrain_finetune_s42_context`, is training at epoch4 with W&B running:
https://wandb.ai/kamyarfaz-politecnico-di-torino/esa-thesis-finetuning/runs/ctx1104-08-s42 .
The unchanged service remains healthy with exactly one runner (PID4636), matching
frozen fingerprints and no OOM events or further restarts since this morning's reboot.
Evidence: `docs/research/tables/context-expansion-2026-11-04/seventh-run-complete-2026-11-09.json`.
These are integrity/history/cloud checks. Joint freeze, assessment, full independent
calibration/inference/metric replay and final delivery remain pending.
Keep the same service and follow-up active; preserve all frozen settings.

**9 November 2026, 19:09 UTC — all six short-no-roll runs complete.**
All three matched seed pairs finished; seed44 expanded inputs completed at13:49UTC.
Rechecked all180 artifact hashes, six40-epoch histories,48 calibration grids,
terminal checkpoints and selected-copy consistency. W&B runs01–06 are finished
with matching configs; seed44 expanded inputs selected epoch10 on2006 calibration.
Run7/18 `pretrain_finetune_s42_control` is now at epoch40 with W&B running:
https://wandb.ai/kamyarfaz-politecnico-di-torino/esa-thesis-finetuning/runs/ctx1104-07-s42 .
The host rebooted at08:31:55UTC after a journaled service stop at08:30:11UTC.
The enabled, unchanged service started at08:32:03UTC and resumed seed44 expanded
inputs from epoch17 batch1000, retaining W&B run06. The reboot reason is unknown.
Exactly one runner is now present (PID4636); no OOM events in its current cgroup.
Independently rechecked the full frozen plan/settings/runtime, installed unit,
all source/dependency/annotation hashes and all four prepared data hashes: match.
No agent restart or experimental setting change was needed. This scoped check
does not certify unrelated historical migration exceptions.
Evidence: `docs/research/tables/context-expansion-2026-11-04/short-no-roll-complete-2026-11-09.json`.
Assessment and joint freeze have not started. Full independent numerical
calibration/inference/metric replay and final delivery remain pending.
Keep the same service and follow-up active; preserve all frozen settings.

**9 November 2026,05:01UTC —5 of18 training runs complete.**
Seed44 short-no-roll control completed40 epochs at04:58UTC. Rechecked all150
artifact hashes across the five completed runs, their40-epoch histories,
40 retained calibration grids, terminal checkpoints and selected-copy consistency.
W&B runs01–05 are finished with matching configs. Seed44 control selected epoch10
on2006 calibration; assessment has not started. The same unchanged service now
trains `short_no_roll_s44_context`, epoch1, W&B `ctx1104-06-s44` running:
https://wandb.ai/kamyarfaz-politecnico-di-torino/esa-thesis-finetuning/runs/ctx1104-06-s44 .
Exactly one runner (PID2983980), no restart/OOM, frozen fingerprints match.
Evidence: `docs/research/tables/context-expansion-2026-11-04/fifth-run-complete-2026-11-09.json`.
This verifies integrity/history/cloud status only. Joint freeze, assessment,
independent calibration/inference/metric replay and final delivery remain pending.
Keep the same service and follow-up active; preserve all frozen settings.

**8 November 2026,21:30UTC — second matched pair complete;4 of18 runs finished.**
Both seed43 short-no-roll arms completed40 epochs; expanded inputs finished at
21:27UTC. Rechecked all120 artifact hashes across the four completed runs,
their40-epoch histories,32 retained calibration grids, terminal checkpoints and
selected-copy consistency. W&B runs01–04 are finished with matching configs.
Seed43 selected epochs20 (control) and10 (expanded) on2006 calibration; assessment
has not started. The unchanged service continues with `short_no_roll_s44_control`,
epoch1, W&B `ctx1104-05-s44` running:
https://wandb.ai/kamyarfaz-politecnico-di-torino/esa-thesis-finetuning/runs/ctx1104-05-s44 .
Exactly one runner (PID2983980), no restart/OOM, frozen fingerprints match.
Evidence: `docs/research/tables/context-expansion-2026-11-04/second-pair-complete-2026-11-08.json`.
This verifies integrity/history/cloud status only. Joint freeze, assessment,
independent calibration/inference/metric replay and final delivery remain pending.
Keep the same service and follow-up active; preserve all frozen settings.

**8 November 2026,13:01UTC —3 of18 training runs complete.**
Seed43 short-no-roll control completed40 epochs at12:48UTC. Rechecked all90
artifact hashes across the three completed runs, their40-epoch histories,
24 retained calibration grids, terminal checkpoints and selected-copy consistency.
W&B runs01–03 are finished with matching configs; seed43 control selected epoch20
on2006 calibration. This is not an assessment result. The same unchanged service
continues with `short_no_roll_s43_context`, epoch1, W&B `ctx1104-04-s43` running:
https://wandb.ai/kamyarfaz-politecnico-di-torino/esa-thesis-finetuning/runs/ctx1104-04-s43 .
Exactly one runner (PID2983980), no restart/OOM, frozen fingerprints match.
Evidence: `docs/research/tables/context-expansion-2026-11-04/third-run-complete-2026-11-08.json`.
Joint freeze, assessment, independent calibration/inference/metric replay and final
delivery remain pending. Keep the same service and follow-up active.

**8 November 2026,05:30UTC — first matched pair complete;2 of18 runs finished.**
Both seed42 short-no-roll arms completed40 epochs. Rechecked all60 artifact hashes,
both40-epoch histories, all16 retained calibration grids and terminal checkpoints;
W&B runs `ctx1104-01-s42` and `ctx1104-02-s42` are finished with matching configs.
Both selected epoch5 on2006 calibration; assessment has not started and these are
not generalization results. The unchanged service continues with seed43 control,
`short_no_roll_s43_control`, epoch2, W&B `ctx1104-03-s43` running:
https://wandb.ai/kamyarfaz-politecnico-di-torino/esa-thesis-finetuning/runs/ctx1104-03-s43 .
Exactly one runner (PID2983980), no restart/OOM, frozen fingerprints match.
Evidence: `docs/research/tables/context-expansion-2026-11-04/first-pair-complete-2026-11-08.json`.
This milestone verifies artifact integrity/history/cloud status only; joint freeze,
independent calibration/inference/metric replay and final delivery remain pending.
Keep the same service and follow-up active; preserve all frozen settings.

**7 November 2026,21:01UTC — first of18 training runs completed.**
`short_no_roll_s42_control` completed all40 epochs; all30 files in its trained
receipt match their hashes, all8 calibration checkpoint/grid sets are retained,
and W&B run `ctx1104-01-s42` is finished. Its calibration-selected epoch is5;
this is a2006 selection, not an assessment result or a generalization claim.
The same service/runner proceeded to `short_no_roll_s42_context` (inputs40–47
plus33/49), now epoch2 with saved checkpoints and W&B `ctx1104-02-s42` running.
https://wandb.ai/kamyarfaz-politecnico-di-torino/esa-thesis-finetuning/runs/ctx1104-02-s42 .
No restart/OOM, frozen source/dependency/annotation hashes match, and no assessment
has started. Joint freeze and full independent calibration/inference/metric replay
remain pending. Integrity/cloud-status evidence:
`docs/research/tables/context-expansion-2026-11-04/first-run-complete-2026-11-07.json`.
Continue the unchanged single service and active follow-up; do not alter settings.

**7 November 2026 — campaign launched after preflight recovery.**
The repeated heartbeats did not represent computation: at13:02UTC there was no
campaign output, checkpoint, log or W&B run, and the service was inactive/disabled.
Prelaunch blockers are now resolved. Scoring batches use the original DataLoader's
contiguous layout (previous maximum float32 mismatch2.98e-8); exact parity passes
on CPU and actual GPU Transformer inference with8/10/11/13 inputs. The resource
guard reads Linux MemAvailable because psutil is absent; the2.5GiB gate and all
experimental settings are unchanged, and no environment package was installed.
All178 thesis tests pass (14.316s). All4 frozen prepared files and original
annotation hashes passed again; this is not full historical migration verification.
Receipt: `docs/research/tables/context-expansion-2026-11-04/preflight-2026-11-07.json`.
The shell's D-Bus address points at a separate desktop session. For service work
use `env DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1015/bus systemctl --user ...`.
The installed service matches the repository unit and validates. It started at
13:06:31UTC and is active/enabled with exactly one runner (PID2983980 at launch).
At13:09:45UTC run1/18 `short_no_roll_s42_control` had a valid, finite epoch1
batch400/5461 checkpoint with optimizer/scheduler/RNG recovery state. W&B cloud
history was independently fetched through batch300 and its state is running:
https://wandb.ai/kamyarfaz-politecnico-di-torino/esa-thesis-finetuning/runs/ctx1104-01-s42 .
At launch no training run had completed and no assessment had started. All78 source,
3 selection-dependency and2 annotation hashes match the new frozen protocol.
Source/protocol/preflight commit `d6cc451985c4695ce77224a14816feec2a414571` is
verified on origin/main. The saved runtime/source are now frozen: do not modify
the package, protocol, selection, launcher or unit while this campaign executes.
Launch receipt: `docs/research/tables/context-expansion-2026-11-04/launch-2026-11-07.json`.
The existing30-minute follow-up is still ACTIVE. Do not infer progress from
scheduled heartbeat timestamps; verify live artifacts. Checkpoints advance, so
the launch receipt's checkpoint hash identifies its observed snapshot only.

**4 November 2026 — authorized matched input expansion across all three techniques.**
The user accepted a controlled supporting-channel comparison and explicitly asked
to apply it to all three techniques with a scheduled progress/recovery follow-up.
This supersedes older no-training/proposal-only notes for this new study; it does
not authorize Mission2 training or MOSAD. Preserve all previous results.

Protocol: `docs/research/context-expansion-protocol-2026-11-04.md`.
Runner: `esa_thesis/context_expansion.py`; launcher/unit in `scripts/research/`.
Output: `results_longrun/context_expansion_20261104_v1`.
User service (use **systemctl --user**): `esa-context-expansion.service`.
Log: `/home/k_faz/project-backups/run-logs/context-expansion-20261104.log`.
Follow-up `complete-three-technique-input-expansion` is ACTIVE every30 minutes;
quiet when healthy/unchanged, meaningful milestones/failures/completion only.

Eighteen fresh, sequential training runs: three families × control/expanded inputs
× seeds42,43,44. Families: original short-no-roll; masked pretraining20 epochs
plus short-no-roll20; and short-no-roll retaining14,21,29. Other families train40
epochs. Base inputs40–47 for first two;40–47+14/21/29 for third. Every expanded arm
adds **33 and49**, selected before training by maximum worst-quarter absolute
Spearman from the declared training-only pools. All225 selection coefficients
independently replayed (max absolute discrepancy9.97e-12). Evidence:
`docs/research/tables/context-expansion-2026-11-04/input-selection.json`.
Selected33↔40 worst-quarter Spearman.667324;49↔47 .551485. Their first-difference
correlations are weak, so this is a hypothesis test, not proof of useful context.

Train2000–2005; calibrate2006 with **40–47 corrected event F0.5** as primary;
all18 models/rules must jointly freeze before assessment2007–2013. Fresh controls
are essential: old historical training selected by system scope. Keep the
historical all-input reconstruction score and existing alarm-rule grid; added
channels also contribute to alarm scores. Do not call this context-only scoring.
Report all288 annual/pooled metric rows, both scopes, per-seed paired changes,
detected/missed IDs and all negative outcomes. Do not select the best test seed.
W&B project `kamyarfaz-politecnico-di-torino/esa-thesis-finetuning`, group
`context-expansion-20261104-v1`, stable IDs `ctx1104-01-s42` through the18 jobs.

Preflight: destination prepared manifest/all4 data hashes and original annotation
hashes passed; this does not certify unrelated historical migration exceptions.
Python3.9.23/PyTorch2.6.0+cu124, RTX2080Ti11GiB. GPU smoke passed for the largest
13-input model. Memory-bounded scaling/overlap scoring preserves original values.
The service caps RAM at4GiB (MemoryHigh3GiB, no swap), one worker, no automatic
restart loop. The initial177-test pass preceded a failing additional inference
parity check; the7November entry above records its resolution and all178 passing.
Check the live user-service/log before acting. No old worker was present.

On interruption inspect cause/resources, confirm no runner, verify frozen source,
data/runtime and resume this same user service. Never change settings or duplicate
jobs. Recover every100 batches and at epoch transitions; tests cover exact resume
and the masked-to-unmasked optimizer transition. Full campaign may take many days.
After computation, independently verify calibration selection/replay, inference
spots, predictions/all metrics/IDs; publish separate verified W&B evaluation runs;
update academic report and approved workbook preserving historical rows; commit
compact results and fresh-download/checksum-verify a GitHub Release of essential
artifacts. Then deliver actual scores/links, disable service and delete follow-up.
Three seeds and the reused benchmark do not establish independent generalization.

**2 November 2026 all-channel matrices completed and independently verified.**
All 76 Mission 1 and 100 Mission 2 channels are included, using training-only raw
five-minute sampling (M1 2000–2005; M2 2000). Six full matrices, all 7,800 unique
pairs, 578 pooled-high pairs, channel roles and stable groups are saved. M1 has
440 pooled-high pairs but only 62/63 meets the strict every-quarter |r|>=0.90 rule
(24 quarters); M2 has 138 pooled-high and 84 stable-high pairs (4 quarters),
including 82 target–target pairs and 16 inverse relationships. Unequal durations
prevent treating these counts as a matched mission comparison. M1 16/24/32/33/40
has pooled r>=0.998259 but weak changes and quarter dependence. M2 75/76/77/83/84/85
and 70/71/72/78/79/80 have both level and change r>0.99. Categorical/constant or
insufficient pairs are N/A, not zero. These are within-mission correlations.
Protocol: docs/research/all-channel-correlation-protocol-2026-11-02.md.
Report: docs/research/all-channel-correlation-results-2026-11-02.md.
Run: results_longrun/all_channel_correlations_20261102_v1; log:
/home/k_faz/project-backups/run-logs/all-channel-correlations-20261102.log.
All 169 thesis tests passed. Independent replay verified 19 file hashes, all 7,800
pooled level/change pairs, 360 stable-pair quarterly replays, 40 sampled Spearman
pairs and exact prior raw subset parity (1,644 matrix cells). New workbook:
outputs/all-channel-correlations-20261102/ESA_Mission1_Mission2_correlation_matrices.xlsx.
All 47,328 matrix cells and 578 pair rows verified; nine sheets visually inspected.
PDF/PNG matrices and CSV collection are in the same folder. The original thesis
workbook is unchanged. Compact evidence is under
docs/research/tables/all-channel-correlations-2026-11-02/.
Source/results were pushed at 729bc11. All six Release assets were freshly downloaded;
SHA256/size and server digests match, and all 84 archive members match the manifest:
https://github.com/kamyarfaz/ESA-ADB/releases/tag/all-channel-correlations-2026-11-02 .
Receipt: docs/research/tables/all-channel-correlations-2026-11-02/github-backup.json.
Backup: /home/k_faz/project-backups/all-channel-correlations-20261102.
No training, assessment, MOSAD, new service or recurring monitor was started.
The separate-Mission2-training versus weight-transfer choice remains unanswered
and was not needed for this descriptive request. Preserve all prior work.

Updated **2 November 2026**. New user direction: investigate Mission1/Mission2
channel correspondence and behaviour related to Mission1 channels40–47, after
GitHub preservation. This supersedes older completion notes saying no further
research is authorized. The training-only descriptive investigation is now
complete and independently verified; it performed no neural training or new
assessment. Report: docs/research/mission-cross-channel-results-2026-11-02.md.
Protocol:
docs/research/mission-cross-channel-protocol-2026-11-02.md.
Evidence: docs/research/tables/mission-cross-channel-2026-11-02/.
Both complete raw v1 archives match official MD5s; all183 extracted telemetry
and available metadata files match their archive members. This scoped destination
verification does not certify unrelated historical migration files.
Source was pushed at4d7069a; the latest study's five Release digests reverified.
An additive Release preserves48 remaining supporting outputs, verified by fresh
download: https://github.com/kamyarfaz/ESA-ADB/releases/tag/research-preservation-2026-11-02 .
Channel numbers are mission-specific; subsystem/unit identifiers are consistent.
Independent unknown time scaling forbids treating matching date labels as aligned
measurements. Profiled metadata-selected22 Mission2 targets using2000 only and
Mission1's eight anchors using2000–2005;2001Jan–Sep remains reserved for possible
Mission2 calibration and2001Oct onward for later assessment.
Results: M2 group31 (75,76,77,83,84,85) pooled level r0.997573–0.998379 and
change r0.996292–0.997564; group14 (70,71,72,78,79,80) level r0.992293–0.995892
and change r0.992396–0.993721. M2 pair73/81 has level r0.946012, change0.991840.
M2 pair58/59 has level r0.997282 but change r0.060571. Do not describe these as
cross-mission correlation coefficients or proof of identical dynamics.
Exploratory cross-mission summaries rank58/59 for40/47 and73/81 for41–46, but
component rankings disagree and the correspondence is many-to-one. No validated
eight-to-eight physical mapping or direct weight transfer has been established.
Strong M1 context candidates16/24/32/33 correlate with40 in old training evidence;
their short-term change correlation is weak. Preserve the prepared/raw distinction.
Recommended first eight-target M2 candidate:58,59,75,76,77,83,84,85, preserving
the two-plus-six subsystem/unit composition. This is a proposed analogous task.
The user was asked whether the next experiment should prioritize separate M2
training (recommended), direct M1 weight transfer, or both. That choice is still
unanswered at this record. Do not start a large campaign merely from this proposal;
first define its execution protocol, budget, channel roles and fresh preprocessing.
No new training, MOSAD, postprocessing job or recurring monitor is running.
Run: results_longrun/mission_cross_channel_20261102_v1. Protocol/code freeze d66ad58.
All166 tests passed. Independent checks verified20 saved files,5969 raw-source
sample spots,1855 correlation rows and100 similarity distances/ranks. All candidates
and poor matches are retained. Existing model results and workbook are unchanged.
Report/compact evidence pushed atc11390f. All three new Release assets were freshly
downloaded and SHA256/size verified; all55 archive members match the manifest:
https://github.com/kamyarfaz/ESA-ADB/releases/tag/mission-cross-channel-2026-11-02 .
Receipt: docs/research/tables/mission-cross-channel-2026-11-02/github-backup.json.
Backup: /home/k_faz/project-backups/mission-cross-channel-20261102.

The authorized target-output scoring, boundary
refinement and post-processing comparison completed successfully. No training or
MOSAD was started. No experiment worker is running; do not restart the completed job.

**1 November study — completed, independently verified and published.**
Report: docs/research/target-boundary-results-2026-11-01.md. Protocol:
docs/research/target-boundary-protocol-2026-11-01.md. Evidence:
docs/research/tables/target-boundary-2026-11-01/. Frozen code/protocol commit b067e9a.
Train2000–2005/cal2006/assessment2007–2013, seed42, existing checkpoints only.
Original short-no-roll remained an unchanged reference. Expanded inputs still include
14/21/29; target-only scoring changes outputs contributing to alarms, not inputs.
All choices jointly froze on2006 before new assessment inference.

Pooled corrected system / target40–47 F0.5 and event detections:
- Original short-no-roll:0.836070197 /0.907139530;48/91 and47/67, unchanged.
- Masked original:0.795675499 /0.844314859;61/91 and60/67.
- Masked boundary refinement:0.774619394 /0.821079545;60/91 and59/67;
  lost id_40 in both scopes. This is an unsuccessful outcome.
- Expanded original:0.844573267 /0.830899674;80/91 and62/67.
- Expanded all-output boundaries:0.844609096 /0.830935471;80/91 and62/67.
  Tiny gain (+0.0000358),9704.730 fewer nominal alarm seconds across seven years;
  no gained/lost IDs. Do not describe this as substantial or robust improvement.
- Expanded target-only base:0.281940949 /0.239483505;78/91 and62/67.
- Expanded target-only boundaries:0.282011250 /0.239544116;78/91 and62/67.
  Target IDs retained but system id_188,id_189 lost. Components95→407; one
  original component split into313; false events10→241. Lower timeFPR did not
  yield better event precision. This retrospective explanation changed no rules.
All four post-processing families retained each arm's boundary fallback. Identical
family predictions are reported as such; no added gain or independent replication.

Verification passed398 calibration entries, all336 annual/pooled metric rows,
predictions and IDs, unchanged controls, exact original-threshold prediction parity,
frozen data/source/checkpoints/runtime and sampled CPU neural replay. All161 thesis
preflight tests passed (14.885s). Three finished W&B evaluation runs and all336
cloud table rows verified. All252 descriptive calibration stability rows/IDs also
independently replayed. Canonical project-root workbook now has39 technique/
scoring-pipeline rows; all35 old rows including24 historical rows preserved,
2007–2013 entries first, separate scope F0.5 and FPR/TPR. Saved XLSX re-opened and
visually checked. Original workbook preserved in outputs/target-boundary-20261101/.

Service esa-target-boundary.service exited successfully and is now inactive/disabled
(MainPID0). The monitoring follow-up
complete-target-output-scoring-and-alarm-boundary-comparison was deleted after
verified publication. MOSAD remains inactive/disabled. No worker or follow-up is
scheduled for this completed study; do not restart it.
Output: results_longrun/target_boundary_20261101_seed42_v1. Log:
/home/k_faz/project-backups/run-logs/target-boundary-20261101.log.
Compact results/report/workbook/code committed and pushed (results f0877c2).
Release: https://github.com/kamyarfaz/ESA-ADB/releases/tag/target-boundary-2026-11-01 .
All five assets freshly downloaded and SHA256/size verified; all204 downloaded
reporting files match the manifest. All324 run archive members were checked against
the frozen completion receipt before upload, and the downloaded archive matches.
Receipt: docs/research/tables/target-boundary-2026-11-01/github-backup.json.
Backup directory: /home/k_faz/project-backups/target-boundary-20261101.
The Release preserves all new artifacts and original/new workbook copies; existing
weights/datasets are not duplicated. This is not a full historical migration copy.

Descriptive calibration halves/quarters are not independent validation; checkpoints
and rules already used2006. Stronger validation is documented in
 docs/research/chronological-validation-design-2026-11-01.md. No new training campaign
was launched or scheduled. Keep all failures and disclose single seed, reused
benchmark, offline context and inherited label-informed benchmark preparation.
Do not claim robust thesis-target achievement. Frozen destination dataset checks
passed (manifest a49a8c42...); this does not certify the full old migration copy.
Regenerate transfer manifests before a future full-project transfer.

**Prior audit complete; it started no experiments.** Fresh 153 tests passed; W&B
18 calibration grids/96 metric rows, temporal144/96 and alarm-evidence222/192
replayed successfully into separate audit outputs. Frozen dataset/source/artifact
checks passed. Existing scores unchanged. Report:
[research-audit-2026-11-01.md](docs/research/research-audit-2026-11-01.md).
Evidence: docs/research/tables/research-audit-2026-11-01/.
Audit code/report/evidence pushed to Git. Three Release assets freshly downloaded
and SHA256/size verified: https://github.com/kamyarfaz/ESA-ADB/releases/tag/research-audit-2026-11-01 .

Main findings: scoring averages128-minute windows, yielding exact16-minute
plateaus; the original <=16-minute removal grid was structurally inert. The222
later nominal candidates yielded39 distinct masks across the three models. Most
calibration nominal alarm time is inside components also touching annotations.
Masked unconstrained calibration F0.5 can rise .882106→.908915 only by dropping
6→4 detected IDs; this is not a detection-preserving improvement. Expanded model
has98.89% of annual false-positive seconds in2013 (retrospective diagnosis only).
Auxiliary14/21/29 channels are both inputs and alarm sources. Benchmark preparation
restores annotated values, per official convention; no label-independent operational
claim is justified. Full test-cell restoration impact is not quantified.

At fixed48/91 system detections, short-no-roll has perfect-precision F0.5 upper
bound0.848056537: >0.85 needs more detected IDs, not only fewer false alarms.

Proposals only: target-output pooling while retaining auxiliary context; finer
boundary localization around existing detections; stronger chronological validation.
Do not repeat wholesale per-timestep scoring/normalization/adaptation as novel:
prior negative evidence exists. Do not tune to2013 or launch training from this audit.
Historical ACTIVE notes below are superseded by completion records. No service
or recurring monitor was restarted for the audit. Preserve all frozen artifacts.

**28 October 2026 — nine score-evidence comparisons completed and verified.**
Strength-duration, hysteresis and longer duration filters were tested on all
three fixed models. All nine calibration selections retained unchanged controls.
222 candidate replays, 192 annual/pooled metrics, predictions and event IDs verified
with a separately implemented transform; all 153 thesis tests passed. Longer
cutoffs did remove segments, but no feasible candidate improved the objective.
The masked-model 16-minute false segment and genuine id_107 segment had nearly
identical peaks (1.051630 vs 1.051257 threshold ratios). Conservative retention
and limited calibration examples constrain conclusions; no universal failure claim.
Report: docs/research/alarm-evidence-results-2026-10-28.md. Evidence:
docs/research/tables/alarm-evidence-2026-10-28/. Service esa-alarm-evidence.service
inactive and disabled. Three W&B evaluation runs and all192 cloud rows verified.
Release https://github.com/kamyarfaz/ESA-ADB/releases/tag/alarm-evidence-2026-10-28
has three assets verified by fresh-download SHA256 and size checks. Monitoring
follow-up complete-nine-alarm-post-processing-comparisons deleted after verification.
No further experiments authorized; no training or MOSAD. Scores/history unchanged.

This is the current entry point for a new assistant.
Read this before proposing work. The chat is not required to continue the project.

## 1. Current task and decision

**28 October 2026 — temporal post-processing completed and independently verified.**
All three latest W&B models retained unchanged processing (gap 0, minimum 1 sample).
The 144 calibration candidates produced no selected improvement; all 96 annual/pooled
assessment rows and prediction replays match unchanged controls. Calibration segments
were at least 16 minutes: the tested duration cutoffs (up to 16 minutes) removed none.
The first two methods had no gaps within the tested 32-minute merging range; expanded
inputs had some merges but no objective gain. Larger cutoffs remain untested.
All 147 thesis tests passed. W&B cloud verification downloaded three finished evaluation
runs and all 96 metric rows. Workbook numeric/history cells preserved; only A48 note updated.
Report: docs/research/temporal-postprocessing-results-2026-10-28.md.
Evidence: docs/research/tables/temporal-postprocessing-2026-10-28/.
Service esa-temporal-postprocessing.service is inactive and disabled. Monitoring follow-up
complete-three-method-temporal-post-processing was deleted after verified completion.
Release https://github.com/kamyarfaz/ESA-ADB/releases/tag/temporal-postprocessing-2026-10-28
has four assets verified by fresh-download SHA256 and size checks; see github-backup.json.
No further experiment authorized. Single seed, reused benchmark, offline lookahead,
small calibration event set and extra inputs limit conclusions. No robust target claim.


**25 October GitHub preservation check:** completed study and workbook are on
origin/main; Release asset sizes and server SHA256 digests match the verified
backup receipt. Added the W&B analysis guide from the conversation and preserved
the historical MOSAD recovery note with an explicit stopped/superseded notice.
New investigation ideas are proposals only; no new training is running.

**25 October 2026 — W&B nine-run study completed and independently verified.**
All nine ten-epoch runs finished. Calibration kept original short-no-roll and
masked-pretraining models; expanded-input short-no-roll selects LR3e-5 epoch10.
Assessment 2007–2013: local40–47 F0.5 0.8173525522 -> 0.8308996735,
detections61/67 -> 62/67; system F0.5 0.8244050148 -> 0.8445732669,
detections76/91 -> 80/91. No lost IDs. Local gained id_49; system additionally
id_152,id_162,id_171. Original short-no-roll still has best local F0.5
0.9071395304 (47/67). No new experiments authorized by this completion.
Independent audit passed frozen data/source/runtime/settings/reference hashes,
18 full calibration grid replays, selected weights/scalers, exact prediction
replay, all96 annual/pooled metric rows and event IDs. All144 tests passed.
All nine W&B training runs finished; three separate evaluation runs published,
cloud summary files and all96 table rows downloaded and verified. Service is
inactive and disabled. Canonical workbook updated with35 technique rows and all
24 historical rows preserved; prior workbook retained in outputs backup.
Report: docs/research/wandb-finetuning-results-2026-10-25.md; evidence under
 docs/research/tables/wandb-finetuning-2026-10-25/.
Single seed, reused benchmark, extra inputs, unequal prior compute and repeated
short-no-roll LR1e-5 setting are disclosed. No robust target claim.
Release https://github.com/kamyarfaz/ESA-ADB/releases/tag/wandb-finetuning-2026-10-25
contains all run artifacts and reporting assets; all four assets downloaded and
SHA256/size verified (github-backup.json). Completion delivered in this chat;
monitoring follow-up removed. No further training scheduled.

**25 October09:46 CET milestone:** run8/9 (expanded_short_no_roll_lr2, LR1e-5)
finished; trained receipt hashes and ten history epochs verified. Unlike prior
runs, calibration selected continuation epoch10: system F0.5 0.97798520773566
versus original0.9778648035582577 (small calibration-only increase, not evidence
of assessment improvement). Same PID706712 started final run9/9
(expanded_short_no_roll_lr3, LR3e-5), epoch1 batch700/5461. W&B confirms run8
finished and run9 recording. Final cross-rate selection and assessment pending.

**25 October07:16 CET milestone:** run7/9 (expanded_short_no_roll_lr1, LR3e-6)
finished; trained receipt hashes and ten history epochs verified. Calibration
retained original epoch0 (system F0.5 0.9778648035582577). Same worker PID706712
started run8/9 (expanded_short_no_roll_lr2, LR1e-5), epoch1 batch4500/5461.
W&B confirms run7 finished and run8 recording. No assessment yet or settings changes.

**25 October04:46 CET milestone:** all three masked-pretraining/fine-tuning
runs finished (6/9 total). Run6 trained receipt hashes and ten history epochs
verified; all three method2 rates retain original epoch0 (system calibration
F0.5 0.7892758701516437). Same worker PID706712 started method3, run7/9
(expanded_short_no_roll_lr1, LR3e-6), epoch2 batch3000/5461. W&B confirms
run6 finished and run7 recording. No assessment yet; frozen protocol unchanged.

**25 October02:16 CET milestone:** run5/9 (pretrain_finetune_lr2, LR1e-5)
finished; trained receipt hashes and all ten history epochs verified. Calibration
retained original epoch0 (system F0.5 0.7892758701516437). Same worker PID706712
started run6/9 (pretrain_finetune_lr3, LR3e-5), epoch1 batch4300/5461. W&B
confirms run5 finished and run6 recording. No assessment yet or settings changes.

**25 October01:16 CEST milestone:** run4/9 (pretrain_finetune_lr1, LR3e-6)
finished; trained receipt hashes and all ten history epochs verified. Calibration
retained original epoch0 (system F0.5 0.7892758701516437). Same worker PID706712
started run5/9 (pretrain_finetune_lr2, LR1e-5), epoch2 batch5300/5461. W&B
confirms run4 finished and run5 recording. No assessment yet or settings changes.

**24 October22:46 CEST milestone:** all three original short-no-roll learning
rate runs finished. Run3 trained receipt hashes and ten history epochs verified;
all three retain original epoch0 (system calibration F0.5 0.8821382469600005).
Same worker PID706712 automatically started method2, run4/9
(pretrain_finetune_lr1, LR3e-6), epoch1 batch4700/5461. W&B confirms run3
finished and run4 recording. No assessment yet; frozen protocol unchanged.

**24 October20:46 CEST milestone:** run2/9 (short_no_roll_lr2, LR1e-5)
finished; all trained receipt hashes and ten history epochs verified. Calibration
again retained original epoch0 (system F0.5 0.8821382469600005). This setting
repeats the prior continuation; no independent confirmation claimed. Same worker
PID706712 advanced automatically to run3/9 (LR3e-5), epoch3 batch300/5461.
W&B API confirms run2 finished and run3 recording. Assessment remains unopened;
frozen settings unchanged.

**24 October18:16 CEST milestone:** W&B run1/9 (short_no_roll_lr1,
LR3e-6) completed all10epochs; trained receipt hashes and complete epoch history
verified. Calibration retained original epoch0 (system F0.5 0.8821382469600005).
No assessment performed yet. Same worker PID706712 automatically started run2/9
(short_no_roll_lr2, LR1e-5), epoch1 batch5200/5461. W&B API confirms first run
finished and second running with current metrics. Frozen protocol unchanged.

**24 October ACTIVE — authorized W&B nine-run fine-tuning:** user approved three
learning rates (3e-6,1e-5,3e-5), ten additional epochs each, sequentially for
original short-no-roll, masked pretraining plus fine-tuning, then expanded-input
short-no-roll. This authorization supersedes prior completed-run stop notes only
for this study. See docs/research/wandb-finetuning-protocol-2026-10-24.md.
All144 thesis tests passed. Service esa-wandb-finetuning.service is enabled and
started (initial PID706712); checks frozen destination data before training.
Output results_longrun/wandb_finetuning_20261024_seed42_v1; log
/home/k_faz/project-backups/run-logs/wandb-finetuning-20261024.log.
Heartbeat complete-w-b-nine-run-fine-tuning checks every30minutes, quiet unless
material progress/failure/completion. Never duplicate workers or change frozen
package source/data/protocol during the run. MOSAD remains stopped.
W&B project https://wandb.ai/kamyarfaz-politecnico-di-torino/esa-thesis-finetuning
already contains three historical-baselines; receipt outputs/wandb-20261024/baseline-import.json.
New runs group learning-rate-comparison-20261024-seed42-v1, stable IDs and online
logging. No raw telemetry or weights uploaded to W&B. Training2000–2005,
calibration2006, assessment2007–2013. Inputs40–47; extra14,21,29 only expanded.
Original fallback eligible; select by system calibration F0.5, freeze all three
selections after nine runs before assessment. Preserve all attempts. Original
short-no-roll1e-5 repeats prior setting; disclose this and single-seed/reused
benchmark limitations. On completion independently verify all96 metric rows,
calibration selection/replay and assessment replay, publish separate W&B evaluation
runs, update report/workbook, Git and checksum-verified Release, then disable
service and delete follow-up. No improvement claimed before verified results.


**23 October COMPLETED — original short-no-roll fine-tuning:** ten additional
epochs at LR1e-5 completed successfully. Neither epoch5 (calibration F0.5
0.882118655982629) nor epoch10 (0.882099064642808) beat the original epoch10
checkpoint (0.8821382469600005), which remains selected as continuation epoch0.
Original weights, scaler, rule and assessment predictions match exactly.
No improvement: system F0.5 0.836070,48/91 events; local40–47 F0.5 0.907140,
47/67 events. All32 annual/pooled metric rows independently verified, frozen
hashes and receipts checked, no gained/lost event IDs.141 tests passed.
No further experiments or test-based tuning are authorized by this completed run.
Report docs/research/short-no-roll-finetune-results-2026-10-23.md; verified tables
docs/research/tables/short-no-roll-finetune-2026-10-23/.
Workbook outputs/short-no-roll-finetune-20261023/deliverables/ESA_thesis_results_short_no_roll_finetuning.xlsx
preserves all35 technique rows and original scores; status notes original retained.
Source/run artifacts: results_longrun/short_no_roll_finetune_20261023_seed42_v1.
Service esa-short-no-roll-finetune.service is inactive/successful and disabled.
Follow-up complete-short-no-roll-fine-tuning is removed after delivery.
Release https://github.com/kamyarfaz/ESA-ADB/releases/tag/short-no-roll-finetune-2026-10-23
with downloaded checksum evidence in tables/github-backup.json.
Single seed, reused benchmark and extra training compute are disclosed.
MOSAD remains stopped. Frozen destination dataset verification passed, not a
whole-project migration certification or replacement for external-drive backup.

**23 October COMPLETED — false-alarm reduction for both models:** calibration-only
research and frozen reassessment finished, with no neural retraining. All 64 annual
and pooled rows independently verified, including frozen fingerprints, original
score parity, prediction replay and event IDs. All 140 thesis tests passed.
Pretrain/fine-tune retained its original rule: system/local F0.5 0.795675/0.844315,
61/91 and 60/67 events. Expanded-input threshold +10% retained calibration IDs
and reduced calibration nominal alarm duration 18.24%, but failed on assessment:
system F0.5 0.824405 → 0.522741; local 0.817353 → 0.484623;
events 76→73 system and 61→60 local. False alarm events rose 11→70 because
22 original intervals fragmented. Time FPR only fell 5.930307%→5.8036%.
Neither refinement improved results. Do not tune further using these outcomes.
One seed and reused benchmark; no robust target or independent-validation claim.
Report: docs/research/false-alarm-reduction-results-2026-10-23.md.
Verified tables: docs/research/tables/false-alarm-reduction-2026-10-23/.
Workbook preserves all 35 technique rows and better original scores; failed
refinement remains fully reported. Output workbook:
outputs/false-alarm-reduction-20261023/deliverables/ESA_thesis_results_alarm_refinement.xlsx.
Service esa-false-alarm-reduction.service completed successfully and is disabled.
Run artifacts remain results_longrun/false_alarm_reduction_20261023_seed42_v1.
Release: https://github.com/kamyarfaz/ESA-ADB/releases/tag/false-alarm-reduction-2026-10-23
Release checksum evidence is in the verified tables github-backup.json.
The monitoring follow-up is removed on completion. MOSAD remains stopped.
Dataset destination verification passed; this does not certify unrelated historical
migration contents or replace the external-drive copy.

**22 October COMPLETED — all three combinations:** all training and continuous
2007–2013 assessment finished successfully. Independent verification passed all
frozen data/source/reference/artifact hashes, complete 40-epoch histories,
calibration checkpoint/rule/fusion selection, exact prediction replay from saved
scores, and all 80 corrected annual/pooled metric rows from raw annotations.
Runtime fingerprint matched; 136 thesis tests passed. No second neural inference
run was performed. No test-based tuning or additional experiments were run.
Pooled system / channels40–47 F0.5: short-no-roll reference 0.836070 / 0.907140;
masked control 0.806278 / 0.882146; fusion 0.811670 / 0.884610;
pretrain/fine-tune 0.795675 / 0.844315; expanded-input short-no-roll
0.824405 / 0.817353. None improves pooled system F0.5. Extra inputs detect76/91
events but time FPR is5.930307%, compared with48/91 and0.029194% for reference.
Single seed, reused benchmark, extra inputs and ensemble compute are disclosed.
Do not claim independent validation or robust target achievement. MOSAD stays stopped.
Full academic report: `docs/research/combinations-full-results-2026-10-22.md`;
all annual/pooled metrics and verification in `docs/research/tables/combinations-2026-10-22/`.
Updated workbook: `outputs/combinations-20261022/deliverables/ESA_thesis_results_combinations.xlsx`.
All32 original technique rows retained (MOSAD status corrected to stopped), three
combination rows added, all2007–2013 labels first. Original historical masked rows
are preserved; full-period masked control is in the report/CSV. Original workbook
backed up under `/home/k_faz/project-backups/combinations-20261022/`.
Release `combinations-full-2026-10-22` preserves176 artifacts. All three uploaded
assets were downloaded and matched local SHA256/size; evidence is in
`docs/research/tables/combinations-2026-10-22/github-backup.json`.
The completed combinations service is inactive and disabled (MainPID0), as is
MOSAD. The completed `complete-three-esa-combination-comparisons` follow-up was
deleted. No active run or scheduled research remains for this comparison.
The updated workbook also replaces the project-root working copy, with its
original preserved in the Release and `outputs/combinations-20261022/build/template.xlsx`.
Older active milestones below are historical and must not trigger a restart.

**22 October06:24 CEST milestone:** pretrain_finetune completed all40epochs
(20 masked pretraining plus20 short-no-roll fine-tuning); all four trained-receipt
artifact hashes and history epochs1–40 verified. Same service/PID1466507 has
automatically started expanded_short_no_roll, now epoch2/40 batch700/5461,
finite losses and current checkpoint. Masked standalone also complete. Fusion
calibration and all assessment remain pending until training finishes; no test
scores or protocol changes. MOSAD remains stopped.

**21 October23:54 CEST milestone:** masked standalone completed all40epochs;
its trained receipt and all four artifact hashes verified, history epochs1–40
complete. The same service/PID1466507 automatically advanced to
pretrain_finetune, now epoch3/40 batch4100/5461 with finite loss and current
checkpoint. Expanded inputs remain queued. No assessment scores yet; fusion
and assessment follow all training under the unchanged frozen protocol.

**21 October NEW USER AUTHORIZATION — three combination runs:**
The user authorized testing all three proposed combinations and scheduled
monitoring. This supersedes the earlier stop for these combinations only;
MOSAD remains stopped and disabled. After explicit clarification, approach3 may
add channels14,21,29; approaches1/2 retain40–47. Every arm uses frozen train
2000–2005, calibration2006, continuous assessment2007–2013. Read
`docs/research/combinations-full-protocol-2026-10-21.md` for the exact protocol.
New runner `esa_thesis/full_combinations.py`: masked40-epoch standalone feeding
score fusion with the verified existing short-no-roll reference; masked nominal
pretraining20 then unmasked short-no-roll fine-tuning20; expanded short-no-roll40.
Single seed42, batch64, all nominal windows. Ensemble compute and extra inputs
must be disclosed; no test tuning and no independent-validation claim.
Service `esa-combinations.service` enabled and started, startupPID1466507.
Output `results_longrun/combinations_full_20261021_seed42_v1`;
log `/home/k_faz/project-backups/run-logs/combinations-full-20261021.log`.
MemoryHigh6GiB/Max7GiB/swap512MiB; limits do not reserve shared-server RAM.
Atomic checkpoints every100batches and epoch boundaries; strict frozen protocol
and process lock. Resume same service after inspecting interruption, resources
and duplicate processes. Do not edit source/data/settings while running.
Tests:136 passed; exact CPU mid-epoch restart parity and CUDA masked/backward,
parameter transfer and short-no-roll/backward checks passed. Frozen file/reference checks passed and training launch confirmed: masked
epoch1/40 batch1/5461, finite loss9.49148, PID1466507 using1716MiB GPU.
The initial resumable checkpoint was saved; the other arms follow sequentially.
Active30-minute thread monitor `complete-three-esa-combination-comparisons`.
On completion independently verify results, preserve workbook historical rows,
report all annual/pooled metrics for both scopes, back up essential artifacts,
disable service and delete monitor. Earlier MOSAD follow-up stays deleted.

**21 October USER STOP instruction supersedes all prior run authorizations:**
Stop exploring new techniques and stop MOSAD now. Stopped and disabled
esa-similarity-mosad.service; verified inactive, MainPID0 and no runner.
Deleted complete-similarity-and-mosad-comparison automation. Preserve checkpoints
and artifacts; do not restart training or launch new experiments without new
user authorization. Current task is descriptive ranking of existing workbook
rows, irrespective of assessment period, using project-root
`ESA_thesis_results_full_and_historical.xlsx`. No workbook edits requested.

**21 October user status check and recovery:** Journal shows a server reboot
between09:49 and09:59 CEST, automatic service startup09:59, then explicit
OOM kill11:25:25 CEST. Saved checkpoint11:19:47, epoch5 batch3500/5461.
No runner remained; available RAM7.0GiB and swap9.3GiB. Restarted the same
service, unchanged source/protocol/memory limits, PID1237721 active.
Startup verification and new batch progress still need confirmation.
Preserved checkpoint at
`/home/k_faz/project-backups/run-logs/mosad-before-recovery-20261021.pt`.
No final MOSAD scores yet; first calibration remains due after epoch5.

**21 October03:30 CEST milestone:** MOSAD completed epoch4 and started
epoch5/40 under the unchanged frozen protocol. PID1296344 remains active,
RAM3.57GiB, swap0. Epoch-boundary checkpoint saved03:23:04 CEST.
First calibration evaluation is due after epoch5; no MOSAD assessment scores yet.

**20 October evening recovery:** systemd reports an explicit OOM kill at
21:00:28 CEST for PID3880307. Latest saved progress is epoch4 batch2700,
checkpoint timestamp18:25:36 CEST. At recovery inspection about20GiB RAM was
available (swap nearly full), no comparison worker remained. Started the same
service with unchanged limits, source and protocol; new PID1296344 is active,
Recovery confirmed at22:00 CEST: frozen input checks and loading passed,
training advanced through epoch4 batch2900/5461 with finite loss. A new
checkpoint was saved21:51:10 CEST. Service active, RAM3.56GiB, swap0.
Preserved checkpoint before restart:
`/home/k_faz/project-backups/run-logs/mosad-before-recovery-20261020-evening.pt`,
SHA256 `fc54978b01e04189121de494bc67db6e8cd9f0d6969baf8584720fde1ad840e4`,
verified equal to the live checkpoint before resume. Service peak on failed run
was4.0GiB and swap256MiB. OOM is confirmed; host versus cgroup cause is not.

**Latest workbook corrections:** all eight assessment labels containing
2007–2013 (including boundary-sample and planned MOSAD) are now sorted first.
Added a separate channels40–47 event F0.5 column with18 matching saved scores;
13 unavailable and MOSAD pending. Original system metrics/order otherwise kept.
Short-roll pooled local score0.9071395303690583. The Downloads workbook named
below is the latest user-facing version.

**20 October latest workbook instruction:** User supplied
`/home/k_faz/Downloads/ESA_thesis_results.xlsx` and requested a NEW workbook,
one row per technique, no false-event column, with FPR and event TPR.
Follow-up explicitly requests completed 2007–2013 rows first, then historical
assessments using their actual periods and filled metrics. Delivered
`/home/k_faz/Downloads/ESA_thesis_results_full_and_historical.xlsx`: 32 unique
techniques, five complete exact-full-period results first, historical results
next, MOSAD pending last. Historical representative rows use highest reported
period F0.5 (means across seeds), explicitly labelled descriptive historical
bests, not independent validation or new model selection. FPR recovered by
matching underlying grouped records in the 13 October all-methods workbook.
Unrecorded metadata and pending results are explicit text, never invented zeros.
All 32 exported rows checked against source-derived values; original files kept.
This supersedes the earlier missing-history and one-period-only presentation.

**20 October workbook simplification rejected and rolled back.** The user
rejected the simplified workbook and asked for the previous Excel results.
Restored the canonical workbook byte-for-byte from the pre-edit backup; matching
SHA256 is `79e6d115bfc0e713a37befb64de157c6abff0f1dfa082716710f2dc811f0ea64`.
The previous pooled and annual tables are restored. Do not repeat the
one-pooled-row-only interpretation without clarifying the intended workbook
and how to retain its results. All older workbooks remain intact.

**Superseded edit (rolled back):** The canonical
`outputs/thesis-system-20261016/deliverables/ESA_thesis_results.xlsx` now has one
pooled 2007–2013 system-evaluation row per technique: historical Transformer AE,
short-roll removal, verified normal-reference similarity, and MOSAD (pending,
blank metrics). Removed repeated annual rows from the presentation workbook;
underlying annual result files are preserved. Retain one calibration-selected
configuration per technique, never select variants using test scores. Training
2000–2005, calibration 2006, inputs 40–47 and all-channel event scope are explicit.
Prior workbook preserved outside the repository at
`/home/k_faz/project-backups/workbooks/ESA_thesis_results_before_dedup_20261020.xlsx`.
The one-row-per-technique redesign below was rejected; it is not the current format.
No training source, data, settings or service changes were made for this edit.

**20 October03:14 CEST recovery restarted.** Available RAM5.3GiB,
swap4.7GiB; no comparison worker remained. Same bounded service restarted as
PID3880307 with original --resume and unchanged source/data/settings. Frozen
checks and full training input loading passed; GPU activity confirmed for this
PID (2062MiB VRAM). Initial memory3.57GiB, swap0, peak4.00GiB during
startup. At20October03:44 CEST, progress confirmed through epoch3 batch1300,
checkpoint saved03:41:43; service active, memory3.57GiB, swap0. Original unexplained SIGKILL
cause remains unresolved. Keep existing4.5GiB cap and no blind restart policy.

**20 October00:00 CEST check: bounded recovery interrupted again.**
At19October22:52:45 CEST PID3497287 exited by SIGKILL, Result=signal,
not the earlier explicit oom-kill result. Cause is unconfirmed: this account
cannot read system/kernel/other-user journals. Service peak3.58GiB and swap8MiB
were below configured caps; no Python error appears. No runner or CUDA compute
process remained. Latest checkpoint saved19October22:37:16 at epoch3 batch1100.
At inspection only3.8GiB RAM was available (swap2.6GiB free), leaving almost no
startup headroom above the measured peak. Restart deferred; next heartbeat
reassess headroom (prefer at least5GiB available for the4.5GiB-capped service),
check no worker, and resume the same bounded service if safe. Do not assume the
SIGKILL was caused by the cap; do not raise limits or change frozen source.
If it recurs despite sufficient memory, administrator logs are needed to identify
the killer. Existing checkpoints and pre-recovery backup remain preserved.

**19 October memory-bounded recovery active (supersedes waiting note below).**
User explicitly requested resuming with less RAM and safeguards. Same service
restarted as PID3497287 with unchanged Python source, data, scientific settings,
and original --resume validation. Operational drop-in:
`~/.config/systemd/user/esa-similarity-mosad.service.d/memory.conf` sets
MALLOC_ARENA_MAX=2, MALLOC_TRIM_THRESHOLD_=0, MemoryHigh=4G,
MemoryMax=4608M, MemorySwapMax=256M; Restart=no remains in force.
Frozen checks and full training-data loading passed. GPU activity confirmed for
this PID (2070MiB VRAM); service memory current3.15GiB, peak3.58GiB, swap0
at the initial check. Recovery progress confirmed19October20:34 CEST: epoch3
batch200/5461, new checkpoint saved20:28:31 CEST; memory2.46GiB,
peak3.58GiB, negligible swap. Resume from epoch3 batch1 succeeded. These limits
reduce shared-server pressure but cannot guarantee survival under host OOM or
later calibration peaks. On failure inspect cause; do not blindly restart or
raise the cap. Monitor this bounded recovery instead of waiting for8GiB free.
A separate preserved checkpoint copy is in
`/home/k_faz/project-backups/run-logs/mosad-before-memory-recovery-20261019.pt`,
SHA256 e61952b0e728ac601bcfed61764643d6a42f21bc7ca465a175e2e6e64eb26192
(equal to the original before recovery). No unrelated processes were stopped.

**19 October interruption — awaiting memory headroom.** At15:40 CEST the
service was killed by the host OOM killer (systemd Result=oom-kill), shortly after
starting epoch3. At16:12 CEST no comparison runner remained; only2.1GiB RAM was
available and15GiB swap was almost full. Multiple Vivado workloads occupy most
RAM; do not terminate unrelated work. Do not blindly restart under this pressure.
checkpoint_last.pt saved15:26:36 CEST remains present (2,262,062 bytes); epochs1–2
completed. Next heartbeat reassess memory headroom (prior service peak5.5GiB plus
1.4GiB swap), then resume the same service only with sufficient headroom and no
runner. Wrapper uses --resume and strict source/data/runtime checks. No protocol,
source, data or settings changed. Final assessment remains pending.


**18 October similarity complete; MOSAD actively training.** Independent saved
prediction replay passed for all7,364,160 samples and both scopes, including all
annual/pooled metrics. System similarity F0.5=0.710676 versus baseline0.836070;
TPR30/91 versus48/91. Precision improves but nominal time FPR worsens
(0.000556 versus0.000292). Do not describe this as fewer total false alarms.
See `docs/research/similarity-mosad-full-interim-2026-10-18.md` and verified CSVs.
MOSAD first real-data batch completed; checkpoint_last.pt exists. Do not modify
its precommitted protocol in response to similarity's assessment result. Final
comparison/workbook and artifact Release backup remain pending.

**18 October similarity → MOSAD full-period run launched.** User explicitly
requested both methods and authorized training with all inputs40–47, training
2000–2005, calibration2006 and assessment2007–2013. This supersedes prior
no-training/pilot-only instructions for this specific frozen comparison.
Read `docs/research/similarity-mosad-full-protocol-2026-10-18.md` before touching it.
132 thesis tests and real-config deterministic CUDA smoke passed; frozen train,
calibration, testing, binary labels and annotation hashes verified on this host.
46 training-only input-annotated event shots validated. Historical damaged MLP
array is not a dependency; entire old migration is not claimed verified.

Service `esa-similarity-mosad.service` is enabled, with user lingering enabled.
It runs sequentially, uses an advisory lock, and checkpoints MOSAD every100 batches.
No blind restart: inspect any failure and process list before restarting the same
service. The wrapper adds --resume only when the protocol exists. Strict source,
data and runtime checks apply; do not edit Python source/settings while running.
Output: `results_longrun/similarity_mosad_full_20261018_seed42_v1`.
Log: `/home/k_faz/project-backups/run-logs/similarity-mosad-full-20261018.log`.
Heartbeat: `complete-similarity-and-mosad-comparison`,30min, quiet on unchanged
status. Similarity has a fixed normal reference; MOSAD uses real training positives
plus synthetic augmentation. Disclose this supervision difference. One seed42;
no test tuning, no claim of independent confirmation on this reused benchmark.
MOSAD smoke was about8s/batch; full training may take many days. No time-saving
change to the frozen training budget is authorized by mere elapsed time.

On completion independently verify saved predictions/rules and all corrected
annual/pooled metrics, publish seven years plus pooled system comparison with the
short-no-roll baseline, update system-only thesis workbook and concise report,
commit compact results and back up essential arrays/weights to a checksum-verified
GitHub Release. Then disable the service and pause the heartbeat. Existing
complete.json files are stage receipts, not independent result verification.

**17 October numerical audit completed; historical gate still failed.**
See `docs/research/calibration-numerics-2026-10-17.md`. Two fresh CUDA calls to the
original scoring function are bitwise identical to each other and prior CUDA
replay.128 tolerance failures have scores0.913–0.926, far below threshold72.1623;
CUDA mask exact. CPU32 mask changes are one-ULP threshold ties. All three original/
CUDA/CPU corrected calibration metric dictionaries match. Seven evaluator tests
passed. Inference dependencies and run artifacts/raw data hashes verified;
development.py differs but load_period AST matches checksum-verified historical
source exactly. No tolerances/thresholds changed, no training. Stop blind numerical
setting searches. Continue protocol design using documented stable local execution;
retain cross-platform reproduction limitation and original historical arrays.
Audit code/results pushed; release `calibration-numerics-2026-10-17` contains9
verified archived files. Both GitHub asset SHA256 digests and sizes verified.

**17 October supplementary validation diagnostic completed.**
See `docs/research/channel-error-validation-results-2026-10-17.md`.
All six internal models reproduce validation scores within the unchanged tolerance
and saved masks exactly. All17 completed stage file hashes passed;124 thesis tests passed. Full original
calibration gate remains failed:2002/seed44 calibration cannot meet both score and
mask checks on tested CUDA/CPU paths, including original two-thread setting.
V3 retains stopped.json and has supplementary_status.json, NOT complete.json.
No replay is running. No training, thresholds or historical predictions changed.
Compact results pushed; release `channel-validation-2026-10-17` preserves85
verified files. Both uploaded asset sizes/SHA256 digests match local files; see
the validation tables directory github-backup.json.
All five input-annotated validation IDs and three seeds are included: id86 shows
channel-specific upper-error evidence obscured by channel47 maximum; id25 has
ordinary/lower errors on both annotated inputs across all seeds. Aggregation alone
is not an established solution.2001 peaks can rank highly but frozen rules miss.
Retrospective tail ranks are not detection metrics. Do not repeat normalization
or launch a training sweep. Next design must address both channel comparability
and calibration transfer, distinguishing prior failed approaches. Numerical
calibration reproduction remains unresolved; do not relabel original gate passed.

**16 October development consolidation completed.** User approved investigating
training/development evidence. See `docs/research/development-evidence-review-2026-10-16.md`.
Recomputed 2000–2005 coverage: 95 unique IDs,46 input-annotated,49 outside inputs.
Verified prior joint internal score audit: 2002 nominal scores exceed event peaks
for49.07–67.50% of nominal timestamps across event/seed pairs. Reviewed failed
expansion, masking, residual normalization/forecasting, isolation and adaptive
scoring; checked primary literature with explicit metric/forecasting limitations.
No new model is justified yet. One next diagnostic is predeclared: replay six
frozen internal joint models with per-channel errors, first reproduce scalar
scores/masks, then assess per-channel error separation and max-score attribution.
It is **not executed yet** and changes no predictions or thresholds. No new
training, benchmark scoring, input choice or claims of independent validation.

**16 October missed-event audit completed after user approval.** See
`docs/research/full-period-missed-events-2026-10-16.md` and associated tables.
Pooled outcomes: both detect46, baseline-only8, candidate-only2, both miss35.
Candidate misses43: 20 input-annotated, 23 outside-input-only. All eight lost
detections have input annotations; the loss of recall cannot be explained solely
by restricted channel coverage. 2010 misses split5inside/4outside; 2012 split5/1.
20 of23 outside-input misses involve14/21/29, but prior expansion already increased
false alarms: this test-derived description must not select new inputs. Dependency
hashes and all annual/pooled event-count/metric reconciliations passed; seven
evaluator tests passed. No training/tuning occurred. Next is consolidation of
training/development coverage and score evidence with prior failed experiments,
then a literature-supported single controlled hypothesis, not another blind run.

**16 October completion:** full-period short-no-roll training and assessment are
finished. Independent artifact/source/frozen-data hash checks, prediction replay
and all 16 annual/pooled corrected metric rows passed. System pooled F0.5 is
**0.8360701968**, input-scope **0.9071395304**. System baseline was 0.8057217337;
precision improved but event recall fell (54/91 to 48/91). This is below the
system target and is a single-seed reused-benchmark comparison, not a pure roll-only
ablation or independent validation. No new experiment is authorized by completion.
See `docs/research/full-short-no-roll-results-2026-10-16.md` and its verified tables.
The latest system-only workbook includes all completed candidate annual and
pooled results with event TPR and duration-based FPR. All 16 workbook formulas
match replay; formula-error scan and visual checks passed. Seven evaluator tests
passed. Service completed successfully without restarts and has been disabled.
Older active/pending paragraphs below are historical. Compact results/workbook
were pushed in commit 0825e90. Release `short-no-roll-full-2026-10-16` backs up
22 verified files including predictions, scores and both checkpoints; both GitHub
asset sizes/SHA256 digests match local files. Evidence is in the report's tables
directory (`github-backup.json`). The completed heartbeat was deleted to stop
further checks. No training job or follow-up remains active for this run.

16 October workbook update: the user requires identical train/calibration/test
periods and run counts, system-only evaluation, and FPR/TPR instead of false-event
count. Revised compact workbook:
`outputs/thesis-system-20261016/deliverables/ESA_thesis_results.xlsx`.
See `docs/research/thesis-workbook-policy-2026-10-16.md`. Baseline full-period
metrics were replayed and verified; short-no-roll cells remain pending. When the
active run finishes, update this workbook with verified system-only annual and
pooled results. TPR is event recall; FPR is explicitly nominal false-alarm time
fraction. Do not mix old development protocols or select one favorable seed.

16 October recovery: the original process was absent; its log ended in epoch3,
batch3300 on14October15:31 Europe/Rome. Host boot time was14October15:55;
no traceback identifies the original stop cause. Epoch2 checkpoint is readable
and finite; every protocol-recorded source hash matches. No final scores exist.
Resuming under persistent user service `esa-short-no-roll.service`, enabled with
linger already active. Use `systemctl --user status esa-short-no-roll.service`.
Current log: `/home/k_faz/project-backups/run-logs/full-short-no-roll-resume-20261016.log`.
The service retries failures up to three starts/hour and resumes saved epochs;
do not start a second runner. Source/settings/data are unchanged. After verified
completion disable the service and pause the existing heartbeat. The original
PID/session notes below are historical and must not be treated as live state.

**Latest request: run short-no-roll on the full 2007–2013 period and report every
year plus pooled F0.5.** This explicit request supersedes the earlier no-extension
stopping decision for this candidate. Plan: `docs/research/full-short-no-roll-plan-2026-10-14.md`.
Use frozen training2000–2005/calibration2006/testing2007–2013; channels40–47,
40 epochs, all nominal windows, seed42. Runner `esa_thesis.full_short_no_roll`.
Output `results_longrun/short_no_roll_full_20261014_seed42_v1/`. The run is active in tool session8451 (initial Python PID1529365); log:
`/home/k_faz/project-backups/run-logs/full-short-no-roll-20261014.log`.
Heartbeat `complete-full-period-short-roll-assessment` checks every30minutes and
must deliver verified results then pause itself. Verify live process state rather
than trusting this PID. Do not claim results until complete.json and replay checks pass.
122 tests passed in12.840s before launch. Source/data/settings must stay unchanged
for strict resume; documentation updates are safe.
No yearly tuning or independent-test claim. The original baseline is unchanged.

**Current instruction, 14 October: autonomous research is authorized again,
including justified training and commands. This supersedes the older stop below.**
Follow `docs/research/research-resumption-2026-10-14.md`. The first authorized
comparison executes the predeclared nominal-quantile diagnostic using verified
saved scores only. The damaged historical MLP array is excluded. No final-test
selection or indiscriminate training sweep is authorized by the research protocol.
The dated stopped-state paragraphs below record history, not current instructions.

Completed the fixed q=0.999, epoch-five threshold comparison on all six original
joint runs. All original dependencies matched migration hashes; control masks and
metrics reproduced. All candidate rules were sealed before validation arrays were
loaded. Mean system F0.5: 2001 control 0 → candidate 0.384075; 2002 control 0 →
candidate 0.006370. Candidate 2002 occupancy is 87.20%; false-alarm duration rises.
**Advancement failed in both folds.** Do not tune neighboring quantiles or promote
this candidate. See `docs/research/nominal-quantile-results-2026-10-14.md` and
`docs/research/representation-decision-2026-10-14.md`. Frozen reference reverified;
120 tests passed in 11.846s. No new neural training or 2007–2013 scoring occurred.


GitHub synchronization completed **14 October 2026**. Source update `751fc1a`
is pushed; the full current project-file snapshot is published at
`project-snapshot-2026-10-13` (50 Release assets, 174.06 GiB before compression).
All 10,526 archived entries passed verification and all uploaded asset SHA256
digests matched local files. See `docs/research/github-sync-2026-10-13.md` and
`docs/research/github-snapshot-verification-2026-10-14.json` for evidence and
exclusions. The full thesis suite passed 117 tests before publication.
The original historical array mismatch remains unresolved. Research stays stopped.

**Current instruction: research is stopped at the user's explicit request on
13 October. Do not execute the nominal-quantile plan or launch training.**
The subsequent authorized task is repository synchronization and comprehensive
GitHub backup only. GitHub is authenticated as `kamyarfaz`; credentials are outside
this project. Before publication, local/remote main both pointed to `0fd67c8`.

Completed before the stop: calibration diversity and label-influence diagnostics,
a targeted literature review, and a training-only reconstruction of preprocessing
on channels 40–47. The influence audit reproduced 2,898 candidate rows and six
original decisions. Use `calibration-influence-2026-10-13-v2` (it adds the eligible
candidate flag); v1 remains preserved. Removing the detected 2001 temporal
component leaves all eligible candidates at zero; withholding id_84 in 2002
raises the selected threshold 2.60–3.04 times. These are diagnostics, not new
validation results or adopted rules. The preprocessing reconstruction matches
3,156,480 timestamps per input; annotation restoration changes five channel-values
at two timestamps. Neither analysis trains a model. The nominal-quantile plan is
**written but unexecuted**. The repository check passed **114 tests** in 11.525s.

The historical MLP checksum failure is still unresolved. A search of all 59
same-size local files found no matching original. See
`docs/research/migration-exception-2026-10-13.md` for the bounded diagnostic
continuation used before the stop. It never certified a lossless transfer.

GitHub synchronization records and restore instructions are in
`docs/research/github-sync-2026-10-13.md`. Keep raw datasets/weights out of source
Git; the full project-file snapshot belongs in split Release assets. Backing up
the current mismatching array preserves evidence, not a verified original.

The dated paragraphs below preserve earlier setup history; the latest resumption
instruction and protocol take precedence over earlier stop/continuation notes.

13 October continued setup: packaged and verified the existing reference as
`data/frozen/mission1-reference-v1/{train.csv,calibration.csv,testing.csv}` plus
`labels.csv.gz` and `manifest.json`. Files are read-only, source row bytes are
preserved, and disjoint 30-second coverage and checksums passed. Manifest SHA256:
`a49a8c42c23a5d72d91a48596f485d762a805cc6101ad037c01a36c8037bf099`.
Use `python scripts/research/freeze_reference_data.py verify` before consuming.
The historical runners still use the original sources; no silent redirect or new
experiment occurred. See `docs/research/frozen-reference-2026-10-13.md`.
Five new integrity tests and the existing suite pass: **103 tests**, 13.330 seconds.

Transfer recovery: restored `.gitattributes` and the October 12 backup report from
HEAD; restored eight missing symlinks and preserved external W&B log targets;
recovered the damaged archived `fine_ch08_35_42/test_score_per_channel.npy` from an
exact-hash local duplicate, retaining its damaged original. Corrected executable
bits on 2,216 tracked files only where contents exactly match the Git index; left
content-modified files untouched. Recovery evidence is under
`migration/recovery-20261013/`. The historical
`pa_center_ch08_40_47/mlp_test_score_per_channel.npy` still mismatches the transfer
hash. The September 17 release archive was downloaded, checksum-verified and
inspected; this array is listed under EXCLUDED files, not included. Preserve the
current array; do not regenerate it and claim exact recovery. The user supplied
the current checkout path and GitHub URL, not an independent original copy.
No research training may start while transfer recovery remains unresolved.
The post-recovery full destination scan completed: **12,517 entries; 16 failures**.
Only one failure is a research array; fifteen are newer documentation/Git state
and snapshot differences relative to the old manifest. All other recorded artifacts
match. See `docs/research/transfer-recovery-2026-10-13.md`; do not describe the full
transfer as zero-failure or erase the original manifest. The original Git-status
snapshot also cannot be reconstructed exactly from the available copy.

13 October destination environment verified after user installation:
`/home/k_faz/miniforge3/envs/esa-thesis` has Python 3.9.23 and
PyTorch 2.6.0+cu124. `pip check` and `python -m esa_thesis doctor` pass.
CUDA detects NVIDIA GeForce RTX 2080 Ti; a finite 256x256 matrix multiplication
and CUDA synchronization passed. All 98 thesis tests passed in 12.106 seconds
on this destination. These are environment/regression checks, not a research
training run. The subsequent recovery and updated test count are recorded above.
The full transfer remains unresolved; do not launch experiments yet.

13 October research brief: the user requires all-channel anomaly/event evaluation,
three permanently fixed train/calibration/testing files for final comparisons,
a separate binary ground-truth label file, and a concise thesis results workbook.
They clarified: evaluate all-channel events; decide model inputs after research.
Do not equate this with authorization to train a 76-channel model. Before proposing
another experiment, review existing diagnostics and primary literature, explain
the mechanism and hypothesis, and define one controlled comparison and stopping
criteria. Avoid speculative model sweeps. The user wants concise explanations.

Audit and deliverables: `outputs/thesis-summary-20261013/deliverables/` contains
`ESA_thesis_results.xlsx` (one sheet, 65 method-period rows),
`ESA_Mission1_binary_labels.csv.gz` (14,728,320 timestamps across the existing
reference splits, all 76 channel labels, plus a communication-gap ignore flag),
and `research_protocol_review.md`. Both original prepared CSV SHA256 checks pass.
The reference dates are train 2000–2005, calibration 2006, testing 2007–2013;
these originally came from two source files and are now packaged separately as
recorded above. No new date split or pipeline replacement was implemented. The
independent-test status remains to be settled; inspected
test periods cannot become unseen by freezing files. Raw event IDs/intervals remain
authoritative for corrected event scoring; do not substitute pointwise F0.5.

13 October destination update: the user confirmed this is a fresh server and
prioritized preparing research reporting before environment setup.
Created `outputs/research-update-20261013/deliverables/ESA_research_update_2026-10-13.pptx`:
12 slides in the September 30 deck's layout, covering completed work since that
meeting, with source references and speaking notes. No research decisions changed.
Also updated the comprehensive workbook as a new copy in the same deliverables
folder: `ESA_all_methods_results_2026-10-13.xlsx` (25 sheets, 14 charts, 256
assessment records, including 112 added October records). It preserves the
September workbook, adds all three no-roll seeds and internal primary/secondary
policies, and includes calibration/event/channel-intervention diagnostics.
Formula checks, source metric arithmetic, original-cell preservation and rendered
updated ranges were checked. No model inference or training was performed.
The neutral `research-update-20261013` deliverables supersede the earlier October
reporting copies, which remain preserved. User preference: use academic language
and omit supervisor names and personal meeting references from Excel and reports.
Both revised packages were checked for the prohibited name, including notes and
metadata; workbook numeric values and formulas are unchanged.

Destination transfer verification completed: **12,517 entries checked, 25 failures**.
The log is `migration/destination-verification-2026-10-13.log`. Failures include
Git metadata, handoff/readme files, links, and two older score arrays. Causes have
not been resolved; do not describe the destination as verified or delete source
copies. Tracked `.gitattributes` and the October 12 backup report are also missing
relative to HEAD, and many executable bits differ. System Python remains
3.12.3; the separate Python 3.9 research environment and destination thesis tests
now pass as recorded above. Presentation tooling used the bundled artifact runtime.
Retain the original transfer manifest as evidence; reconcile failures before
creating a new manifest for any subsequent transfer, including today's new files.

The user is moving the **whole project directory to another PC**. Migration is
active again. Complete destination verification and environment checks before
research. Do not launch training during transfer. No research jobs were found
running at the source check on 12 October. Old PIDs, pending runs and commands in
historical notes are obsolete unless independently verified.

All experiments through 8 October below are finished; none of the new internal
candidates passed its advancement rule. Keep the established full-period baseline.
Next research work is **consolidating findings and defining a more representative
calibration/generalization protocol**, not another blind model/threshold sweep.
No replacement protocol has yet been implemented or approved as a specific run.
The user prefers autonomous execution within the agreed task, without repeated
permission questions. Preserve results and disclose experimental limitations.

Start on the new PC:

1. Read [MIGRATION.md](MIGRATION.md); verify the copied manifest **before imports,
   tests or Git commands that could modify the transferred tree**.
2. Recreate the Python environment; run doctor and the thesis tests.
3. Read the linked reports for the next task. Do not rerun completed experiments
   merely because an old history entry says “next” or “active”.

## 2. Thesis and scope

Kamyar Faz's thesis is satellite anomaly detection using ESA Mission 1 telemetry.
Supervisor Federico Butchellato supplied initial main/models/utils Python files
and requested a Transformer approach aiming for F0.5 >=0.85. Tentative title:
“Artificial Intelligence for Anomaly Detection in Satellite Telemetry under Space
Operational Constraints”. No final title/deadline; a complete thesis manuscript
has not been written. Do not claim the target is robustly achieved.

Current inputs are **eight channels 40–47**, not all 76 telemetry channels.
“System scope” means evaluating those predictions against all-system event IDs;
it does not mean the model consumed all 76 channels. Local scope uses events
annotated on the eight inputs. Use identical frozen predictions for both scopes.

Supervisor requirements: investigate informative channels, correlations and
preprocessing; compare methods on the **same real assessment data**, never
synthetic test data; present organized results by period/channel set and plots.
Artificial anomalies are training augmentation only. The current research focus
remains 40–47; do not silently switch channel sets or remove channel47.

## 3. Established full-period reference

- Train nominal windows from **2000–2005**; calibrate on **2006**.
- One frozen model/rule evaluated continuously over **all months 2007–2013**.
- Local: **F0.5 0.862907**, TP53/FP7/FN14, 67 annotated event IDs.
- System: **F0.5 0.805722**, TP54/FP7/FN37, 91 annotated event IDs.
- Main run: `results_longrun/long_baseline/ch40_47_train2000_2005_seed42`.
- See [dual-scope evaluation](docs/research/dual-scope-evaluation.md) and the
  baseline/reproduction reports indexed in [docs/README.md](docs/README.md).

This is a retrospective Transformer autoencoder, not a causal forecaster.
Later-period covariates and test results have been inspected: not untouched data.
Local >0.85 is neither a system score >0.85 nor evidence of robust generalization.
Do not directly compare full-period scores with small internal-pilot scores.

## 4. Model, metric and split rules

`esa_thesis/models.py:MultivariateAE` already uses temporal AND channel Transformer
encoders/decoders (1,333,392 parameters for eight inputs). Do not suggest “adding
Transformers” as though the baseline were a dense AE. The residual forecaster is
a different model; its earlier negative result is documented separately.

Correct evaluator: `esa_thesis/evaluation/esa.py`, version `esa-ew-id-duration-v1`.
It scores Anomaly + Rare Event annotation IDs and penalizes nominal alarm duration:

P = TP/(TP+FP) * (1 - nominal_false_alarm_seconds/nominal_seconds)
R = TP/(TP+FN)
F0.5 = 1.25*P*R/(0.25*P+R)

Use evaluator zero-denominator/neutral-annotation conventions and parity tests;
do not substitute pointwise F0.5 or the legacy evaluator. The selection cap is
**1% of all alarm samples**, not 1% of nominal false-alarm time.

Historical development folds2003/04/05: expanding training before each year,
Jan–Mar calibration, Apr–Dec assessment. Later internal pilots use:

| Fold | Training | Calibration | Real validation |
|---|---|---|---|
| 2001 | 2000 | Jan–Jun2001 | Jul–Dec2001 |
| 2002 | 2000–2001 | Jan–Jun2002 | Jul–Dec2002 |

Internal neural runs: five epochs, 25k nominal windows, seeds42/43/44, batch64,
short_no_roll augmentation, training-only median/IQR scaler, clipping ±10,
window256/stride16, score stride32, window-mean overlap aggregation then channel
maximum. Calibrate checkpoints/thresholds only on calibration, then freeze.
The primary policy is calibration_selected; fixed_epoch5 is secondary and cannot
be substituted after seeing its validation results. These periods have repeatedly
informed development and must not be presented as independent confirmation.

## 5. Recent completed experiments (do not restart)

Paths below are under `results_longrun/development/`. Scores are mean system F0.5
across seeds unless deterministic; all use the internal periods above.

| Experiment / folder | 2001 | 2002 | Decision |
|---|---:|---:|---|
| Joint control `inner_selection_cuda_v2` | 0 | 0 | Retain as matched internal control |
| Loss weight0.1 `inner_lambda01_cuda_v1` | 0 | 0.002600 | Failed; 2002 meanFP53→159 |
| Isolated channels `inner_isolation_cuda_v1` | 0 | 0 | Failed; 2002 meanFP53→128.67 |
| Score-change filter `score_change_v1` | 0 | 0.238095 | Failed; only seed44 detects id25 |
| Direct telemetry `telemetry_reference_v1` | 0 | 0 | Deterministic; silent both years |

Score-change mean hides seeds42/43=0 and seed44=0.714286 system/0.833333 local.
False alarms disappeared but recall was not reliable. No promotion/outer run.
The direct reference is one run per year, not three artificial replicates.

Reports, full CSVs and plots:
- [Internal selection](docs/research/inner-selection-results-2026-10-02.md).
- [Loss weight](docs/research/loss-weight-results-2026-10-03.md).
- [Channel isolation](docs/research/channel-isolation-results-2026-10-08.md).
- [Score change](docs/research/score-change-results-2026-10-08.md).
- [Direct telemetry](docs/research/telemetry-reference-results-2026-10-08.md).

**Checkpoint warning:** isolated-model tensors have the same keys as the joint AE,
but replay requires `ChannelIsolatedAE` from `esa_thesis/channel_isolation.py`.
Loading into MultivariateAE silently changes attention semantics. Isolation keeps
nominal parameter count but changes effective capacity; shared training losses
still couple updates. Do not describe it as eight separately fitted models.

## 6. What the diagnostics established

- Channel47's normal level changes and reconstruction errors rise in2002.
  Frozen-model interventions show its input level can affect other outputs.
  Correcting it reduces other-channel errors in most, not all, models. This is
  model sensitivity, not spacecraft causality; centering may hide real anomalies.
- Calibration detects a narrow subset of events. Later event scores can be much
  smaller; in2002 many nominal scores exceed missed-event peaks.
- Missed local validation events are not clipped on their annotated channels.
  Use **v2** event-input statistics; v1 used ID-union intervals and is historical.
- Removing the alarm cap improves6/10 calibration cases in2001 and0/10 in2002.
  19/20 grids offer no higher-recall row under the cap. No universal cap fix.
- No evidence supports another full-period training run for these candidates.

Read [channel intervention](docs/research/channel-level-coupling-2026-10-03.md),
[missed-event audit](docs/research/inner-event-audit-2026-10-08.md), and
[calibration audit](docs/research/calibration-selection-audit-2026-10-08.md).
Earlier broader inputs, reconstruction-only, specialist/OR alarms, masking,
observation-age and augmentation experiments are documented in the docs index.
Their results remain preserved; do not repeat them without reviewing those reports.

## 7. Code and artifact map

- `esa_thesis/`: active research; root `setup.py` is legacy TimeEval, not this package.
- `esa_thesis/inner_validation.py`: source-hashed shared pilot runner.
- `isolation_comparison.py`, `loss_weight_comparison.py`: wrappers using that runner.
- `score_change.py`, `telemetry_reference.py`: fixed statistical transforms.
- `scripts/research/`: diagnostics, report verification and transfer tool.
- `tests/thesis/`: regression/evaluator tests; 98 tests passed again on12 October2026.
- `docs/research/`: protocols/results; `tables/`: compact CSVs/plots/provenance.
- `results_longrun/`: checkpoints, optimizer states, arrays, full run manifests.
- `data/`: raw/prepared datasets and annotations; copy it, do not regenerate casually.
- `outputs/`, `output/`: presentations/workbooks and other artifacts; preserve both.
- `migration/`: local transfer manifest and prior environment snapshots; copy it.

Older protocols contain absolute source paths and immutable source hashes. Some
scripts have hard-coded output names and deliberately refuse existing directories.
Read code/CLI before executing. Relocation can break strict resume/hash checks;
never rewrite original provenance to force a resume. Create a new run or explicit
relocation adapter only when needed and document it. Replaying saved results does
not require resuming training. Historical finish scripts/PIDs are not migration jobs.

## 8. Transfer and reproducibility cautions

See [MIGRATION.md](MIGRATION.md). Copy **everything**, including `.git`, untracked
files and ignored datasets/results. This checkout has substantial local work;
GitHub-only restore is not guaranteed to contain it. Release backups are partial snapshots; the12October additive archive covers
the recent campaigns explicitly listed in its manifest. The12October source and additive artifact backup are documented in
[GitHub backup](docs/research/github-backup-2026-10-12.md); datasets and older
artifacts outside the archive still require the full folder/earlier releases. Keep the original until destination verification succeeds.

The source is Linux/Python3.9, PyTorch2.6.0+cu124, environment named timeeval.
Create a fresh destination environment (e.g. esa-thesis); names need not match.
Follow README/requirements-test.txt; don't copy Conda or run `pip install -e .`.
Source doctor on12October passed and detected CUDA/RTX3060, with an NVML warning;
this was not a GPU training test. Logs are under migration/.
Two artifact-build node_modules links point to the old Codex runtime; reinstall
artifact dependencies for rebuilding (finished artifacts remain portable).
See MIGRATION.md for all five external symlinks.
CPU tests are supported; check CUDA on the new PC before GPU work. macOS/native
Windows setup has not been validated here; Linux/WSL is the documented route.

Prior CSV decoding/label failures led to strict integrity checks. The prepared
training golden SHA256 is
`fe6812dd5d324fe2eb347a703894551f0a03f40253742a3cd35f42d02fdb80ad`.
Do not bypass corruption with permissive decoding or silently coerce invalid labels.

## 9. Full history and new-chat prompt

The previous1200-line handoff is preserved verbatim in
[historical handoff](docs/history/AI_HANDOFF-through-2026-10-08.md), including
supervisor references, early experiment results, restore order and detailed
chronology. It contains superseded plans/statuses. This document and the latest
verified result reports take precedence; history is evidence, not pending work.

Paste into the new chat:

> This is my ESA satellite anomaly-detection thesis project. Read AGENTS.md,
> AI_HANDOFF.md and MIGRATION.md first. We have moved computers: verify the copied
> manifest before changing files, then check the environment. Preserve all results.
> Read the latest linked reports and continue from the current research decision,
> not an old unfinished plan. Explain findings simply; do not ask me to repeat
> project history or automatically start another training sweep.
