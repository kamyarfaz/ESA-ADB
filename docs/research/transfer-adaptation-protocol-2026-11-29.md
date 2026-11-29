# Mission1 to Mission2 calibration and limited adaptation, v1

29 November 2026. The user's explicit “no do it” authorizes execution of the
29 November proposal's B/C comparison. The proposal remains a historical review
document; this separate protocol records the execution settings. No fresh
random-weight Mission2 training, multi-domain training or domain-generalization
experiment is included. Historical experiments and disabled services stay intact.

## Design and inputs

Use all nine context-arm checkpoints from context_expansion_20261104_v1:
short_no_roll, pretrain_finetune and expanded_short_no_roll, seeds42/43/44.
The first two source families have ten inputs; the expanded family has thirteen.
Source names describe their Mission1 training history. All target adaptations use
the same objective, without repeating masked pretraining. ArmA is the already
verified direct-transfer reference in cross-mission-results-2026-11-25.md.
Do not rerun it or select a best source seed.

ArmB copies source weights unchanged and selects a target calibration rule.
ArmC copies the corresponding source weights and updates exactly
`channel_emb.weight`, `out_head.weight`, `out_head.bias`. Every other parameter
and buffer must remain bitwise equal to its source. Preserve source checkpoints
and record their hashes. Save target normalization in both B/C deployment copies.

Reuse the original mapping, in each checkpoint's channel order:
40→59,41→76,42→81,43→77,44→85,45→73,46→84,47→86,
33→87,49→90,14→58,21→89,29→91. No mapping search or polarity change.
The fixed-input evaluation scope is the first eight mapped channels (40–47).
The whole-system scope includes all supplied Mission2 annotation IDs.

Training: [2000-01-01,2001-01-01); calibration:
[2001-01-01,2001-10-01); assessment: [2001-10-01,2003-07-01).
Use the established 30-second split-contained causal grid with a 600-second
inclusive maximum observation age for every Mission2 input. Use the verified
historical transfer training and assessment preparation read-only; newly prepare
the same thirteen-channel union for calibration. Recheck relevant destination
data/artifact hashes before execution. This is scoped verification, not a claim
that the unresolved historical full-project migration discrepancy is repaired.

Reuse Mission2 training-only median/IQR normalization, fitted on nominal complete
rows of the thirteen-channel union, in each source model's mapped input order.
This common union mask is used by every method. Training excludes all annotated
system intervals overlapping each grid cell, unavailable observations, and
channel observations whose original timestamp is annotated. Windows:256samples,
stride16, all complete nominal windows, no subsampling. Missing scoring values
are median-imputed (scaled zero), standardized values clipped to the existing
config.CLIP_Z. Retain missingness diagnostics; no assessment row dropping.

## Fixed adaptation and selection

Nine sequential C fits: source method order listed above, seeds42/43/44.
For each source, calibrate B, then fit and calibrate C. Ten epochs, batch32,
AdamW over the three trainable tensors only, constant lr=1e-4,
weight_decay=1e-4, default betas=(0.9,0.999), eps=1e-8, gradient clip norm1.0.
No scheduler, AMP, early stopping or intermediate checkpoint selection. A single
terminal epoch10 checkpoint is used. Retain the existing architecture, float32,
dropout/train mode and seeded short_no_roll synthetic corruption. For each batch,
loss = mean(normal reconstruction MSE) + PA_LAMBDA *
mean(relu(PA_MARGIN - corrupted reconstruction MSE /
(detached mean normal reconstruction MSE +1e-8))), with PA_LAMBDA=1,
PA_MARGIN=10. Corrupted inputs are reconstructed against themselves, matching the
existing short-no-roll separation objective. Do not describe it as clean-target
denoising. Epoch order is default_rng(seed+zero_based_epoch).permutation(starts).
Checkpoint model, optimizer, RNG, epoch/batch cursor and accumulated history every
100 batches and at epoch boundaries; verify frozen tensors on every checkpoint.
Resume the same worker/checkpoint without changing settings.

Score both arms in eval mode, batch32, existing stride and final-tail coverage;
average overlapping window MSE per channel and take maximum across input channels.
For each terminal B/C score, sweep development.QUANTILES plus the maximum score,
merge gaps0/16/64 and minimum durations1/8/32 (samples). Strict score>threshold
ensures a no-alarm candidate. Select corrected **whole-system anomaly-only event
F0.5** among candidates with **nominal-time FPR≤0.01**, rejecting nonfinite values
and zero nominal duration. Rare-event intervals remain neutral for false alarms.
Tie order: F0.5 descending, false-positive seconds ascending, threshold descending,
merge gap ascending, minimum duration ascending. No fallback to the old sample
alarm-fraction cap or to assessment scores. Save every candidate and prediction.

Jointly freeze all18 B/C selections and checkpoint/calibration receipts before
assessment inference. All18 must complete; a failure stops progression and is
recorded, not replaced with a different seed/settings. Report annual2001/2002/2003
and pooled results for whole-system/fixed-base scopes and anomaly-only/combined
definitions:18×4×2×2=288 metric rows, with detected/missed IDs for each. Report all
seeds and paired C-minus-B differences. HistoricalA is a separate reference,
excluded from this new row count.

## Integrity, verification and operation

New output: results_longrun/transfer_adaptation_20261129_v1.
Service: esa-transfer-adaptation.service. Log:
/home/k_faz/project-backups/run-logs/transfer-adaptation-20261129.log.
Before launching: meaningful freeze/resume/selection/gating tests plus full thesis
suite; independent pandas preparation and scaler checks; actual GPU synthetic
forward/backward checks for both source sizes; source/settings/runtime/input
freeze and archived source snapshot. Use one worker and shared study locks.
Preflight requires6GiB host RAM,8GiB free GPU memory and80GiB free disk.
Service MemoryHigh10G/MemoryMax12G/MemorySwapMax0, no automatic restarts.
On interruption inspect cause/resources/fingerprints and absence of another
runner, then resume only the same service. Never modify frozen settings to bypass
a failure. Keep failures and logs. Changes require a separately versioned plan.

After computation independently replay all18 grids/selections, preparation,
source-vs-frozen tensors, checkpoint inference spots, all predictions,288 metrics
and all detected/missed IDs. Publish validated W&B evaluation runs, academic
report and additive sheets in the approved workbook, preserving historical rows.
Commit compact evidence and back up essential artifacts to a GitHub Release with
fresh-download SHA256 checks. Deliver actual results/links before disabling the
completed service and deleting the follow-up. Three-hour status messages must
state actual stage, fits/9, selections/18, failures, recent progress and next step.

## Interpretation limits declared before computation

Physical channel identities are anonymized; none of the original thirteen
assignments was stable across all four seasonal checks. Input coverage is not
event detection. Training uses target annotations to exclude abnormalities;
calibration uses five labeled anomalies. Assessment has only six anomalies, and
its years have already been examined. This is exploratory reused-benchmark domain
adaptation, not target-unseen generalization or proof of a robust F0.5≥0.85.
The primary event definition and duration cap differ from earlier studies.
Score sources include all ten/thirteen mapped inputs; disclose additional compute,
trainable counts and only three seeds. No matched random-initialization arm means
this study measures adaptation beyond recalibration, not pretraining benefit
versus training from scratch. New Mission1 assessment is outside this comparison;
source weights/results are preserved, but retention after adaptation is untested.
