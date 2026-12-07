# Source-only PCA transfer: matched three-technique protocol

## Authorization and lifecycle

On 5 December 2026 the supervisor requested PCA fitted on Mission 1, the existing
Transformer trained on those components, and unchanged PCA/model application to
Mission 2. The user explicitly answered **"Continue on the current machine after
input verification"** when asked about the repository's migration restriction.
This authorizes this experiment on the current machine, while preserving the
unresolved migration artifacts. It does not certify the old destination copy or
authorize deleting it. Regenerate the migration manifest before any later copy.

Study directory: `results_longrun/pca_transfer_20261205_v1`.
Single sequential service: `esa-pca-transfer.service`.
Log: `/home/k_faz/project-backups/run-logs/pca-transfer-20261205.log`.
Historical services, checkpoints, prepared arrays and reports are read-only.
The protocol becomes frozen only when the reviewed source, inputs, runtime,
service and successful independent checks are recorded in `frozen/protocol.json`.
No assessment preparation or inference may precede the joint source selection.

The literature review and rationale are in
[the PCA plan](mission1-mission2-pca-plan-2026-12-05.md).
Dynamic PCA, kernel PCA, CORAL and TS2Vec are not arms of this experiment.

## Fixed design

There are 18 fresh **Mission 1** fits: three techniques × seeds 42/43/44 × two
matched representation arms. Methods, in sequential order, are short-no-roll,
masked pretraining followed by short-no-roll, and expanded-input short-no-roll.
Within each method, run seed 42 control/PCA, then 43 control/PCA, then 44
control/PCA. "Control" uses the original scaled channel coordinates. "PCA"
uses the source-fitted components. Both arms use identical physical input
panels, scaler, nominal windows, training budgets and source selection rule.
Matched seed numbers identify replicates; architectures with different channel
counts do not have bit-identical parameter initialization.

The existing historical correspondence is frozen by
`docs/research/tables/transfer-adaptation-2026-11-29/inputs.json`:

| Mission 1 position | Mission 2 input |
|---:|---:|
|40|59|
|41|76|
|42|81|
|43|77|
|44|85|
|45|73|
|46|84|
|47|86|
|33|87|
|49|90|
|14|58|
|21|89|
|29|91|

The first two techniques use the first ten rows. Expanded-input short-no-roll
uses all thirteen. Preserve this order. These are not the earlier whole-system
medoid panels. Do not select or permute a new mapping using assessment results.

## Preparation and projection

Verify all selected source/target raw channel files and the missions' labels,
anomaly types and channel metadata against the original archive extraction
receipt. Save their SHA-256 inventory and the mapping receipt. This is scoped
input verification, not full-project migration verification.

Prepare Mission 1 training `[2000-01-01,2006-01-01)` and calibration
`[2006-01-01,2007-01-01)` before model training. Use 30-second causal grids;
only the last observation inside the same split at or before each grid time
may be used. Maximum age is 600 seconds for every input in this experiment.
Missing/nonfinite/stale observations remain unavailable. Do not backfill.

Training excludes every annotation category anywhere in Mission 1, all
unavailable required inputs, and any held observation whose original timestamp
is annotated for its channel. Keep per-channel exclusions so the ten-input
panel is not excluded merely because an additional thirteenth-panel input is
unavailable. The matched no-PCA/PCA arms share the same mask for their panel.
Use every complete nominal 256-sample window, stride 16, without subsampling
or fallback to annotated/unavailable windows.

For each panel fit source median/IQR scaling on complete nominal training rows.
IQR <1e-8 uses scale 1; retain the channel and disclose the fallback if present.
Clip scaled observed values at ±10. Center these source training rows and fit
exact float64 SVD. Retain the smallest k with cumulative variance ≥95%, without
whitening. Fix each component sign by making its largest absolute loading
positive. Save the actual basis, full variance spectrum, median, IQR, mean,
ordered source/target schema and fit count in a new pickle-free artifact. The
same two artifacts are reused for every seed; no target or calibration fitting.

Initial training-only preparation yielded ten→four components (96.2766%
retained variance) and thirteen→five (97.3733%). These are compression statistics,
not anomaly-detection results. Independent covariance-eigen verification must
confirm the saved subspaces and scaler before freezing.

At inference use saved source medians for unavailable values, then the same
scaling/clipping/projection. No target normalization, refitting, distribution
alignment or threshold recalibration. Retain all assessment timestamps and
report unavailable coverage; do not remove events because their channels are
unobserved. Raw target files may be hashed during verification, but assessment
values are not prepared or scored before the joint selection freeze.

## Transformer fitting and recovery

Use `MultivariateAE`, the existing temporal/channel Transformer autoencoder.
PCA components act as model input channels. Train new weights on Mission 1;
historical raw-channel weights are not silently reinterpreted as component
weights. Temporal windows remain 256 samples with 16-sample patches; embedding
size 128, eight heads, and the architecture in the frozen `models.py`.

Each fit has 40 total epochs, batch 32, no AMP or early stopping, AdamW learning
rate 1e-4 and weight decay 1e-4, gradient clipping at norm 1.0, and a cosine
learning-rate schedule ending at 1e-6. Short-no-roll uses all 40 epochs. The
masked method uses 20 masked-pretraining epochs and 20 short-no-roll epochs,
removing the mask token and resetting the optimizer/scheduler at the transition.
Four complementary masking phases hide temporal patch contents from encoder
and decoder as in `MaskedAE`.

Normal and pseudo-anomaly reconstruction losses are in each arm's model-input
coordinates. The short-no-roll augmentation is applied to the **physical scaled
channels before PCA**. The model reconstructs corrupted inputs against
themselves in the separation term; this is not clean-target denoising. Preserve
the existing augmentation's mixture/distribution and separation lambda 1,
margin 10. PCA changes the representation, learning loss geometry and number
of channel embeddings; it is not merely an inference-time compression switch.

Shuffle starts deterministically from seed+epoch. Save an atomic checkpoint at
the first batch, every 100 batches and the last batch, plus every epoch boundary.
Include model, optimizer, scheduler, RNG states, epoch/batch cursor, loss totals,
completed calibration candidates and hashes, projection hash and protocol hash.
Preserve every completed candidate and every failure. Resume only this same
service after inspecting cause/resources, confirming no duplicate worker, and
checking frozen input/source/runtime/service fingerprints. Never alter frozen
scientific settings to bypass a failure.

## Score and source-only calibration

At unmasked inference, inverse-project the reconstructed components into scaled
original-channel coordinates. Compare these with the scaled original inputs.
This retains reconstruction residual in discarded PCA directions. Compute mean
squared error over each window separately for each physical channel, average
over all windows covering each timestamp, then take the channel maximum. Use
stride 32 plus a final anchored window for complete scoring coverage. The
no-PCA control uses the identical physical-coordinate error aggregation.
This is offline window reconstruction, not a claim of strictly online latency.
No latent-error/residual blend is selected using assessment.

Calibrate every five epochs after any masked-pretraining phase. Thus short and
expanded methods have eight candidates; the masked method has four. Within each
method the matched arms use the same candidate schedule. Fit alarm rules only
on Mission 1 2006 using the corrected `esa-ew-id-duration-v1` evaluator,
whole-system **anomaly-only** event F0.5. Other annotation categories are neutral
for nominal-time FPR, consistent with the corrected evaluator.

Threshold percentiles: 90, 95, 97.5, 98, 99, 99.5, 99.75, 99.9, 99.95, 99.99,
100, with duplicate thresholds removed. Use strict score > threshold; the
maximum is a no-alarm candidate. Merge-gap options 0/16/64 samples and minimum
duration options 1/8/32. Reject candidates with nominal-time calibration FPR
above 1%. Select highest corrected F0.5, then least nominal false-alarm duration,
then largest threshold, smallest merge gap and smallest minimum duration.
Across checkpoints, retain the first epoch attaining the best eligible F0.5.
Save all candidate scores, grids and checkpoint hashes, not just the winner.

Jointly freeze all 18 selected models/rules before preparing either assessment
split. There is no Mission 2 calibration selection in this study.

## Assessment and delivery

Assess Mission 1 `[2007-01-01,2014-01-01)` and Mission 2
`[2001-10-01,2003-07-01)`. These preserve prior held-out reporting ranges;
"whole-system" means every annotation ID in that period, not every recorded
year. Mission 2 training/calibration values do not fit any new parameter here.

Report annual and continuously pooled results under both anomaly-only and
anomaly-plus-rare-event definitions, for all-system and fixed-original-eight
input scopes. The fixed scope is Mission 1 channels 40–47 and their first eight
mapped Mission 2 channels; PCA components never define event eligibility.
Expected rows: 18 × (8 source periods + 4 target periods) × 2 definitions × 2
scopes = 864. Preserve every seed, failure and detected/missed event-ID set.
Report corrected F0.5, event precision/recall, event false positives and
nominal-time FPR separately, with paired PCA-minus-control changes and three-seed
summaries. The calibration FPR cap does not guarantee assessment FPR.

Before publishing: independently verify every preparation value/mask and PCA
subspace, all source calibration grids/selections, model inference spots,
prediction replay, all 864 metrics and detected/missed IDs. Publish verified
W&B evaluation runs, an academic report, additive approved workbook sheets and
compact Git results. Preserve essential artifacts in a GitHub Release and
verify checksums from fresh downloads. No raw datasets/large arrays/weights in
source Git. Disable the completed service and remove its follow-up only after
verified delivery.

Disclose prior benchmark reuse, only three seeds, only six target assessment
anomalies, added source compute, changed causal preparation/batch/source
calibration compared with older studies, and changed representation/loss/score
mechanics. The historical channel map was training-derived using both missions,
is seasonally unstable and does not establish physical identities. Thus this
is source-only model/projection learning conditional on a target-informed map,
not a wholly target-unseen domain-generalization claim. PCA preserves variance,
not necessarily anomaly signals. Distinguish input coverage from detections and
do not claim a robust thesis F0.5 target or operational success from one seed.
