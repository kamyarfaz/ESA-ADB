# Mission 1 to Mission 2 transfer learning proposal

29 November 2026. Status: proposal for supervisor and user review. The user
explicitly selected **prepare a research proposal first**. No adaptation,
training, new inference campaign or threshold fitting is authorized by this
proposal. The completed studies and disabled services remain unchanged.

The recommended next step is a controlled adaptation study starting from the
existing Mission 1 checkpoints. First test whether Mission 2 calibration alone
can make their scores useful; then compare a small, explicitly defined weight
update against that same calibration control. Multi-domain learning is a later
candidate. Strict unseen-domain generalization answers a different question.

## What is already complete

All nine historical Mission 1 context-arm models, covering three techniques and
seeds 42, 43 and 44, were tested on Mission 2 with unchanged weights. The source
models use channels 40–47 with the previously selected extra inputs. A fixed,
training-derived map supplied their Mission 2 inputs. Assessment covered
October 2001–June 2003, with all whole-system events in the denominator.

| Existing transfer condition | Short-no-roll mean F0.5 | Masked method mean F0.5 | Expanded method mean F0.5 | Mean nominal-time false-alarm rate |
|---|---:|---:|---:|---|
| Original Mission 1 scaling and thresholds | 0.0000 | 0.0000 | 0.0000 | 100% for every method |
| Mission 2 training normalization, original thresholds | 0.0816 | 0.0291 | 0.0478 | 76.61%, 95.99%, 81.05%, respectively |

These F0.5 values combine anomalies and rare events. The experiment establishes
failure of these specific unchanged-weight deployment conditions. It does not
establish that every useful representation is absent from the source models:
Mission 2 thresholds and model weights have not yet been adapted. The separate
fresh Mission 2 models are not evidence of successful transfer learning.
See the [verified results](cross-mission-results-2026-11-25.md).

## Distinguishing the options

| Approach | What learns from Mission 2 | Meaning for this project |
|---|---|---|
| Direct inference | No model weights; the existing map already used target training signals | Completed. Not a completely target-unseen benchmark. |
| Target calibration | Scaling and decision rule, with model weights fixed | Proposed control to isolate threshold portability. |
| Weight adaptation | A specified subset of the existing Mission 1 model parameters | Recommended first transfer-learning experiment, if approved. |
| Multi-domain learning | Shared parameters learn from both missions, with domain-specific components | Possible later study; Mission 2 is a training domain. |
| Domain generalization | Learning and selection exclude target-domain signals | Train using source-domain variation and evaluate an unseen domain. The existing target-derived map cannot support a strict target-unseen claim. |

Domain adaptation explicitly uses information from the target domain; DANN is
one example that learns domain-invariant representations using source and target
data. Its original supervised classification formulation is not a drop-in loss
for this reconstruction model. [Ganin et al., 2016](https://jmlr.org/papers/v17/15-239.html).

Domain generalization also requires a defensible model-selection procedure.
Training on both available missions and then testing later Mission 2 years
would measure temporal generalization within a seen mission, not generalization
to an unseen third mission. Mission 1 years or operating regimes could form
source environments for a future experiment, but these are not independent
spacecraft domains. [Gulrajani and Lopez-Paz, 2020](https://arxiv.org/abs/2007.01434).

## Why the input interface matters

The existing [MultivariateAE](../../esa_thesis/models.py) already contains
temporal and channel Transformer encoders and decoders. It has learned
channel-position embeddings, a shared patch projection and a reconstruction
output layer. The model uses LayerNorm, not BatchNorm. A BatchNorm-statistics
adaptation recipe therefore cannot simply be applied to this architecture.

Each source channel position carries learned meaning. A statistically similar
Mission 2 signal is not necessarily an equivalent sensor. Public physical
identities remain anonymized, and none of the 13 existing channel assignments
was stable across all four seasonal sensitivity checks. Domain alignment must
not be treated as proof that the sensors or anomaly mechanisms are equivalent.
The narrow mapped panels also do not directly observe all Mission 2 subsystems;
whole-system event counts must not be reduced to hide missed events.

## Recommended first comparison

Use all nine existing source checkpoints, without choosing the best assessment
seed or retraining a Mission 2 model from random weights. Preserve the existing
10-input panels for the first two source techniques and 13-input panel for the
expanded source technique, with the same fixed mapping within each comparison.
The technique names identify the source checkpoint's training history; target
adaptation should follow the same procedure across all three source families.

| Arm | Model weights | Target decision rule | Purpose |
|---|---|---|---|
| A | Historical Mission 1 weights | Historical Mission 1 rule | Preserve the already measured transfer reference. |
| B | Same frozen Mission 1 weights | Fit only on Mission 2 calibration | Measure the effect of recalibration without neural learning. |
| C | Copy Mission 1 weights; update target channel embeddings and reconstruction output layer only | Same calibration procedure as B | Test whether limited weight adaptation helps beyond recalibration. |

For B and C, use the same Mission 2 training-only normalization, channel order,
30-second grid, missing-data policy, score aggregation and postprocessing grid.
Keep temporal/channel Transformer blocks, patch projection and positional
embeddings fixed in C. Initialize the trainable components from the corresponding
source checkpoint. Retain an untouched source copy and record hashes and the
exact trainable parameter names. The proposed C loss uses the existing
short-no-roll denoising reconstruction objective on nominal Mission 2 training
windows. This is normal-data adaptation: using annotations to exclude abnormal
training intervals means it is not entirely label-free adaptation.

A concrete starting budget for review is ten adaptation epochs, batch 32,
AdamW learning rate 1e-4, no automatic early stopping and a single terminal
checkpoint per source model. These are proposed settings, not a frozen or
validated runtime configuration. A synthetic forward/backward memory check,
gradient-freezing tests and a new source/data/runtime freeze would precede any
approved run. Nine adaptation fits are proposed, plus nine frozen-model
calibrations; a smaller parameter count does not guarantee negligible runtime.

## Data and evaluation plan

Mission 2 training remains year 2000. Calibration remains January–September
2001. Assessment remains October 2001–June 2003. The read-only annotation
inventory finds 21 anomalies and 177 rare events in training, and 5 anomalies
and 80 rare events in calibration, counting distinct IDs intersecting each
period. January–June calibration contains all five anomalies; July–September
contains none. Splitting calibration at July would therefore not create an
anomaly-containing confirmation set. Boundary-spanning event IDs can appear
in both subperiod counts and must not be summed blindly.

Propose **corrected anomaly-only event F0.5 as the primary selection/reporting
criterion**, with combined-event F0.5 reported alongside it. The earlier primary
criterion combined anomalies and rare events; this proposed change must be
declared before any new calibration and prevents an apparent rare-event gain
from being presented as anomaly-detection success. Rare-event intervals retain
the corrected evaluator's neutral treatment for anomaly-only false alarms.

Use the same finite threshold/postprocessing candidates for B and C, selecting
on calibration only with a proposed maximum 1% nominal-time false-alarm rate.
This duration-based cap is distinct from the older sample-alarm-fraction cap
and does not guarantee the assessment false-alarm rate. Fix tie-breaking and
all settings in a separately versioned execution protocol. Freeze every B/C
selection jointly before opening new assessment outputs. Do not add an
assessment-driven threshold, map or method search afterward.

Report all seeds, paired C-minus-B changes, anomaly and rare-event detections,
missed IDs, time FPR, event TPR and F0.5 for both whole-system and fixed-input
scopes. Count failures and report compute and trainable-parameter totals.
Only five calibration anomalies and six assessment anomalies limit inference.
All historical assessment years have already been examined: any follow-up on
them is exploratory benchmark reuse, not new independent validation. A stronger
generalization claim needs genuinely untouched data. Without a matched
random-initialization arm, this comparison measures improvement over frozen
transfer, not the isolated benefit of pretraining versus training from scratch.

## Later candidates and reasons to defer them

A multi-domain extension could retain separate channel embeddings and output
components for each mission while reusing a shared temporal representation.
Balanced source replay could help preserve source behavior. This would still
update weights using Mission 2 data; it is not a way to avoid target learning.

If development evidence supports trying explicit feature alignment, compare
the same adaptation setup with and without one fixed alignment term. Deep CORAL
aligns feature covariance; it supplies a relatively simple candidate, but its
published results do not establish suitability for ESA telemetry.
[Sun and Saenko, 2016](https://arxiv.org/abs/1607.01719).

Avoid starting with a large adversarial or alignment-method sweep. Anomaly
transfer can be negative when domains have different abnormal patterns; matching
marginal feature distributions does not establish matched anomaly semantics.
Time-series work explicitly investigates this problem through context-aware
adaptation. [Lai et al., 2023](https://arxiv.org/abs/2304.07453).

These are research options, not implementation commitments. The immediate
review decision is whether to approve the matched frozen-calibration and
limited-adaptation comparison, change its data/label constraints, or pursue a
strict source-only question instead. No scientific outcome or completion time
is promised before implementation and runtime checks.

## Current status and follow-up

Proposal prepared; implementation awaits the user's review. The completed v2
service remains inactive and disabled. The new follow-up
`transfer-learning-proposal-follow-up` runs every three hours as requested and
must report the actual proposal/review state. It must not restart old services,
launch training, or present waiting for review as computational progress.
