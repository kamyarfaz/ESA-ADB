# Mission 1 PCA representation transferred unchanged to Mission 2

## Status and user intent

On 5 December 2026 the user relayed the supervisor's next experiment: fit PCA
on Mission 1, train the existing Transformer on those components, apply the
same PCA to Mission 2, and test the Mission 1 model there. The user also asked
for online research into other time-series dimensionality reduction methods.

This document records the literature review and implementation rationale. The
execution design is in [the final protocol](pca-transfer-protocol-2026-12-05.md).
The user explicitly authorized continuing on this machine after input
verification. The old migration destination remains unverified; its artifacts
are preserved and a new transfer manifest is required before a future copy.

Implementation, all 224 thesis tests, selected raw-file checksums, full
independent preparation/scaler/PCA checks, and actual GPU forward/backward and
bitwise checkpoint-resume checks have passed. The source-training PCA retains
4 of 10 dimensions (96.2766% variance) and 5 of 13 (97.3733%). These are
compression statistics, not detection results. Source/runtime freezing and
service launch follow these checks; see AI_HANDOFF.md for the live status.
Historical studies and their disabled services are intact.

## What this experiment can establish

The test asks whether source-fitted compression improves a fixed mapped-input
Mission 1-to-Mission 2 detector. PCA may remove redundant variation, but it does
not guarantee domain invariance, establish physical channel equivalence, or
add observations from target channels outside the selected panel.

Ordinary PCA works across samples with a fixed feature schema. Applying the
Mission 1 PCA matrix to all Mission 2 channels is not defined if channel counts
or meanings differ. Fitting a second PCA on Mission 2 and taking its first k
components is not the supervisor's test: those components have a different
basis, ordering/sign ambiguity, and potentially different meanings.

The baseline `MultivariateAE` already has temporal and channel Transformer
encoders/decoders. For PCA, component sequences become its input channels. A
new model must be trained on Mission 1 components; simply sending components
to the historical raw-channel checkpoint is not a valid unchanged-input test.

## Shared input schema

Use the existing training-derived correspondence, fixed before this proposal,
without choosing new pairs using either mission's assessment results:

| Source input in Mission 1 | Target input in Mission 2 |
|---:|---:|
| 40 | 59 |
| 41 | 76 |
| 42 | 81 |
| 43 | 77 |
| 44 | 85 |
| 45 | 73 |
| 46 | 84 |
| 47 | 86 |
| 33 | 87 |
| 49 | 90 |
| 14 | 58 |
| 21 | 89 |
| 29 | 91 |

The first ten pairs serve short-no-roll and masked-pretraining plus short-no-roll;
expanded-input short-no-roll includes all thirteen. The exact ordered names are
saved in `docs/research/tables/transfer-adaptation-2026-11-29/inputs.json`.
These are the context-arm panels, not the unrelated per-mission 13-medoid
panels in the earlier whole-system training study.

The [channel investigation](cross-mission-channel-research-2026-11-18.md) found
that none of the thirteen pairs was stable in all four leave-season-out checks.
The benchmark anonymizes physical identities; correlations cannot establish
that a pair measures the same temperature, voltage or other quantity. This
mapping used training data from **both** missions. Therefore the proposed
scaler/PCA/model/threshold learning is source-only conditional on a previously
target-informed feature correspondence; it is not completely target-unseen
domain generalization.

## Main comparison to implement

Retain the three established techniques and seeds 42, 43 and 44. Compare two
fresh, matched Mission 1 arms: unchanged input coordinates and source PCA.
This is 18 source model fits, with no neural fit on Mission 2. Match training
windows, source preprocessing, epochs, batch size, seed and calibration rules
within each pair. The historical checkpoints/results remain context, not a
matched control for changed preparation or selection. The two input panels
need two PCA artifacts, each reused across seeds; there is no per-seed PCA
search.

1. Prepare causal 30-second source/target grids with the same explicit ordered
   schema, no future fill, no cross-split observations, and a 600-second maximum
   observation age. None of these panels contains Mission 1 channels 62/63.
   Exclude all source annotation categories and unavailable observations from
   training; do not silently fall back to annotated windows if none remain.
2. Fit per-channel median/IQR scaling on complete nominal Mission 1 training
   rows from 2000–2005. Use the same scaler and clipping limit (10 standardized
   units) in both matched arms and both missions. The target receives no fitted
   scaler, normalization, PCA rotation or threshold. Record missingness and
   clipping before imputation; applying a frozen scaler is not evidence that
   the domains have become similar.
3. Center the scaled source training rows and fit exact, unwhitened PCA. Retain
   the smallest number of components explaining at least 95% of source
   training variance. This is a declared starting rule, not a guarantee of
   retaining anomaly information. Save the complete spectrum and actual basis.
   If it retains every channel, report that it achieved no dimensionality
   reduction; do not lower the fraction after inspecting target results.
4. Preserve time order and feed windows of 256 component samples to the existing
   Transformer. Proposed training budget: 40 total epochs, batch 32, the existing
   optimizer/scheduler settings; for the masked method, 20 masked-pretraining
   epochs followed by 20 short-no-roll epochs. Verify and freeze the exact
   settings before execution. Historical physical-channel augmentations should
   be applied in original scaled coordinates before PCA, so a "channel"
   corruption still means a telemetry input. Masked pretraining acts on the
   resulting tokens; component tokens are not physical sensor identities.
5. Select model checkpoints and alarm rules using Mission 1 calibration in
   2006 only. Use corrected anomaly-only whole-system event F0.5 under the
   predeclared 1% nominal-time calibration FPR cap, with explicit no-alarm
   candidate and deterministic tie handling. Jointly freeze all 18 selections
   before any new assessment. A calibration cap is not an assessment guarantee.
6. Assess on Mission 1 2007–2013 and Mission 2 October 2001–June 2003. Mission 2
   2000 and January–September 2001 do not fit or select any new transformation,
   model or alarm rule in this comparison. Keep these assessment boundaries for
   continuity with the existing study. They are not predictions over every
   recorded Mission 2 year. Earlier target data contributed to the historical
   mapping and the target benchmark has already been examined.

For rows with missing values at inference, use only the saved source median,
retain every timestamp and report the missing-data coverage. The prototype
requires the caller to opt into this policy explicitly. The study wrapper must
also report unavailable intervals and preserve full event denominators.

## Anomaly scoring and evaluation

PCA maximizes retained variance, not anomaly detectability. A deviation entirely
outside the retained subspace can have zero latent reconstruction error. The
prototype has a synthetic test demonstrating this failure mode.

The planned primary score therefore reconstructs the Transformer's component
output back into **scaled original-channel coordinates** and compares it with
the observed scaled inputs. This retains error in discarded PCA directions.
Use the same original-channel reconstruction-error aggregation for the no-PCA
control: window mean squared error per physical channel, overlapping-window
averaging, then maximum across those channels. Record latent error and the
PCA projection residual separately as diagnostics; do not choose a score or
blend using Mission 2 assessment. This changes neither the physical input
panel nor the event denominator. The neural loss remains in the model's input
coordinates, so compression also changes the learning problem; disclose that.

Primary reporting is **all-system anomaly IDs within the assessment period**,
including IDs assigned to channels the model does not directly observe. Also
report anomaly-plus-rare-event results and the fixed original-eight-channel
scope separately. PCA components are not annotation channels and must never
define which events count. Report corrected event F0.5, event recall, event
false positives, nominal-time FPR, and actual detected/missed IDs for every seed.

For the main 18 fits, the intended inventory is 864 metric rows:
18 models × (8 Mission 1 annual/pooled periods + 4 Mission 2 annual/pooled periods)
× 2 event definitions × 2 scopes. Recount against actual period boundaries in
the implementation. Show paired PCA-minus-control changes, all seeds and all
failures, not just the highest score. Only six anomaly IDs occur in the previous
Mission 2 assessment period; this and benchmark reuse limit any generalization
claim. Input annotation coverage must remain distinct from actual detections.

## Online methods review and recommendation

| Method | Relevance to this task | Recommendation |
|---|---|---|
| Ordinary PCA | A fixed linear source projection; simple to audit and matches the supervisor's question. It centers data but does not scale features automatically. | Main first comparison; use saved source scaling and PCA. [Official PCA documentation](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html) |
| Dynamic/time-lagged PCA | Includes current and lagged channel values before projection, allowing the covariance representation to include temporal relationships. | Best next time-series comparator. Use past-only lags, source-only fitting, explicit warm-up/split handling and fixed output time alignment. The Transformer already models time, so added benefit is a hypothesis. [Alshammri and Pan, 2021, methodology](https://link.springer.com/article/10.1007/s00180-021-01081-8) |
| Kernel PCA | A nonlinear projection with an out-of-sample transform; adds kernel choice and computational cost. | Lower priority until the linear test is established; it still needs compatible inputs. [Official KernelPCA documentation](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.KernelPCA.html) |
| CORAL | Aligns source/target covariance using unlabeled target data. It addresses distribution shift rather than merely reducing dimension. | A separately declared adaptation experiment if needed; not the unchanged-source-PCA test. Never estimate alignment on assessment. [Sun, Feng and Saenko, AAAI 2016](https://arxiv.org/abs/1511.05547) |
| TS2Vec | Learns contextual time-series representations using hierarchical contrastive learning. | A more substantial representation-learning alternative with additional training and validation; no demonstrated ESA cross-mission guarantee from the paper. [Yue et al., AAAI 2022](https://arxiv.org/abs/2106.10466) |

The dynamic-PCA source above proposes moving dynamic PCA and discusses lagged
PCA explicitly. Its full moving/non-stationary method is not implemented here.
An eventual simple causal lag-PCA comparator must be labeled as such. Avoid
adaptive target refitting or future-looking lag construction while describing
the result as a frozen source transformation. Kernel PCA, CORAL and TS2Vec are
research options, not launched arms or claims of superior results.

Recommendation: establish the no-PCA versus PCA comparison first, then test
one causal dynamic-PCA alternative under a separately frozen plan. Do not
launch a broad search and select the best Mission 2 benchmark result.

## Implemented checks and remaining execution work

The prototype accepts only explicitly declared Mission 1 training data with
increasing timestamps inside 2000–2005 and a boolean nominal mask. It excludes
nonfinite rows, has no anomalous-data fallback, checks the exact target channel
order, saves a pickle-free source artifact without overwriting existing files,
and transforms target arrays without fitting any target statistic.

Eight preprocessing tests cover agreement with scikit-learn full-SVD PCA,
saved source/target transform identity, rejected target/calibration fits,
excluded-row invariance, channel-order mistakes, explicit missingness,
discarded-subspace anomalies, full-rank behavior and Transformer inference.
Five integration tests cover independent original-coordinate scoring, physical
augmentation before projection, source calibration/FPR constraints, assessment
locking and bitwise recovery at batch, phase and terminal boundaries. All 224
thesis tests passed in the existing Python 3.9 environment.

Independent verification checked every prepared value and exclusion mask for
6,312,960 training and 1,051,200 calibration rows, source medians/IQRs, nominal
window counts and PCA eigenspaces. All 32 selected raw inputs/metadata files
match the original integrity receipt. Six actual GPU configurations (both arms,
both input panels and masked/unmasked training) passed finite forward/backward
and bitwise resume checks. The NVML monitoring utility reports a driver/library
mismatch; PyTorch CUDA computation and these model checks work. No driver or
package changes were made.

All assessment preparation/inference remains locked until the joint 18-model
source selection. Independently replay every calibration grid/selection,
checkpoint inference spot, prediction and all 864 event-metric rows before
publishing results. The alternative reduction methods are reviewed only.
