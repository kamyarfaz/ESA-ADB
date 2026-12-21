# Mission2 reproduction of validation-gated continual learning

Status: implementation/preparation audit, **not frozen and not launched**.
This is the next external-method reproduction following the user's20 December
instruction to investigate papers and other researchers' Mission2 work. It is
not a new version of our native scaling/aggregation baseline.

## Research question and source

Can the public Mission2 recipe from Kuhn et al.,
[Validation-gated continual learning](https://doi.org/10.1016/j.actaastro.2026.07.065),
improve corrected anomaly-ID detection over its own static predictor, and what
annotation feedback and reporting delay does that require?

Source is the Apache-2.0 repository
[commit d69444b64d885c95f6165a4deb0c0237efbe4573](https://github.com/DerKuhno/validation-gated-continual-learning/tree/d69444b64d885c95f6165a4deb0c0237efbe4573).
The README Figure 8 recipe explicitly supplies Mission2 static, fine-tuning, ER
and SER comparisons. Full publisher results remain inaccessible; the abstract's
0.929 is not an established Mission2 anomaly-only score. This protocol reproduces
the public implementation, not an unverified paper result. No author has been
contacted, and no new fitting or real model inference has run.

## Proposed first comparison

Use the authors' channel 18–28 panel, v1 dataset and 21-month split, with static,
fine-tuning, ER and SER trajectories at seeds 42/43/44. This is 12 trajectories,
with three initial training fits and nine subsequent continual-learning paths.
It deliberately uses three rather than the paper recipe's ten seeds 42–51; report
every seed and failure, without selecting a method from assessment performance.
Do not expand the panel or change the detector to recover known missed IDs.

For each seed, fit one initial checkpoint and share the complete resulting
weights and Adam state across its four paths. Reset RNGs as in the author loop.
Sharing an identical initial state avoids repeated identical initial fitting;
verify all tensors and optimizer fields at the branch point. The source normally
fits each path separately, so disclose this execution change. Freeze all three
initial states and all 12 configurations before any stream pass. Updates then
follow the fixed forecast-validation gate; no anomaly metric selects an update.
Compute final metrics only after all 12 stream outputs are sealed. This is
evaluation of a supervised-feedback stream, not a fully untouched target test.

The author defaults to preserve are:

| Component | Fixed source recipe for the proposed comparison |
|---|---|
| Initial data | Last 537,600 rows of the 21-month training CSV; 16 weeks at 18 seconds |
| Initial clean data | Exclude any nonzero annotation on any of the 11 target channels, including rare events |
| Initial validation | Last 20% of elapsed time within the initial slice; clean windows do not cross annotation or train/validation boundaries |
| Scaling | Initial clean-training mean/std, float32 source arithmetic; exact-zero std becomes1; never target-stream refitting |
| Predictor | Two80-unit LSTM layers, dropout0.3,250 input samples,10 forecast samples; first horizon supplies residuals |
| Initial fitting | Adam lr0.001, batch 70, up to 1000 epochs, patience 20, improvement delta 0.0003 |
| Update schedule | After each7680 inference batches, with source window-index semantics |
| Update fitting | Up to 100 epochs, patience 5, same improvement delta; no fixed-epoch override |
| ER | New-data batch 70 and replay batch 280 |
| SER | New-data batch 70 and replay batch 70; backward/forward consistency weights0.3/0.05 |
| Replay storage | Default replay_strat='none'; source buffer grows, despite the separate unused70,000 buffer-size setting |
| Detector | Parametric rolling threshold; lowest99% of window; 1.3×mean+8.5×std; window 5000, stride70; smoothing span int(70×30×0.019)=39 |
| Alarm expansion | Source rolling_buffer200 produces a201-sample centered maximum filter,100 samples in each direction |

Preserve actual source loop semantics, including the potential1001 iterations
when a nominal1000-step limit is applied with `>` instead of `>=`. Record actual
optimizer steps rather than relying on returned training-count estimates.
The validation gate restores model weights, not the optimizer state from the
best epoch; record this behavior rather than silently implementing a different
rollback. Exact checkpoint/resume must additionally preserve RNG, optimizer,
replay data, old forecasts, validation segments and stream position.

## Data, feedback and latency contracts

The author recipe uses official preprocessed CSVs, not the native study's causal
600-second maximum-age arrays. Official preprocessing restores short annotated
events to the following resampling bin and fills values at boundaries. It is
annotation-assisted benchmark preprocessing. Reproducing it must not be called
annotation-free deployment. A future raw causal variant would be a separately
declared method adaptation, not a silent replacement here.

The initial slice in the actual local training CSV is
2001-06-11 00:00:18 through 2001-10-01 00:00:00 UTC, inclusive. The source's
elapsed-time split is 2001-09-08 14:24:03.6 UTC. The inclusive end is an author
benchmark convention, different from our previous half-open calibration split.
The CSV-to-raw audit must establish exact values/labels and disclose this boundary.
The assessment CSV's first timestamp and any boundary overlap must be audited
before it is permitted as a stream input.

For window starting at row i, the predictor consumes i…i+249 and residual
scoring uses target i+250. The dataset materializes targets through i+259,
although default aggregation uses only the first forecast horizon. Replay saves
the oldest input row i and its annotation after forecasting the batch. Thus,
annotations used for replay refer to past input rows, not unseen future labels;
however, the code supplies them without a real receipt-time or delay model.
The author-compatible path therefore explicitly assumes oracle annotations are
available by each scheduled update. Every used row needs a recorded availability
policy. Do not equate annotation availability in the dataset with operational
availability. The adapter rejects missing or future label receipts.

The detector is applied after the stream forecast pass. Its first 250 smoothed
errors use the first 500 errors, the first 500 thresholds use threshold index 500,
and each threshold block includes up to 69 later residuals. Symmetric dilation
backdates flags by 100 samples, or30 minutes. For a sufficiently long stream,
the first residual's final flag may depend on residual 559: 2h47m42s of data
lookahead. Outside warm-up, a conservative upper bound is 169 samples,50m42s.
These are data-dependency bounds, excluding compute and update time. The author
implementation actually writes final alarms after completing the stream; it
does not provide an operational emission-time trace. Report retrospective event
timestamps and these limitations separately. Do not call them real-time alarms.

## Source quirks and audit policy

The synthetic source audit executes only allowlisted, hash-checked function
bodies, with no neural forward pass, optimizer or telemetry input. It found:

- Replay computes its validation cutoff from the original row count, then
  applies it to the compressed clean rows. A1000-row fixture with 100 flagged
  initial rows produces800 training/100 validation rows, not an80/20 split of
  the clean rows. Preserve and disclose this in an author-compatible run.
- The author evaluator min-max scales already-binary channels. An always-one
  channel becomes all zeros. Preserve an author-reported view if reproduced,
  but feed unchanged binary predictions to our corrected evaluator.
- Dataset cache keys omit `last_16_weeks` and input fingerprints. Disable the
  author's cache and use a separate content-addressed preparation snapshot.
- The rolling detector raises IndexError with 500 or fewer scores; refuse short
  streams rather than padding a synthetic scientific result.

These findings do not establish that the published paper's result is wrong or
that the method cannot work. They specify what a faithful reproduction executes.
Any algorithm correction belongs in a separately named, predeclared comparison.

## Evaluation and evidence

Keep the author wrapper view separate from corrected metrics. Author evaluation
filters labels to input channels and discards boundary-crossing intervals.
Our corrected evaluation clips intervals and counts unique IDs. Produce both
anomaly-only and combined-event results, each for the input panel and whole
system. Whole-system labels retain all Mission2 target anomalies; panel temporal
overlap with an out-of-panel event is not channel localization. Preserve binary
predictions, raw/smoothed errors, forecasts, timestamps, coverage masks, detected
and missed IDs, false-alarm episode counts and durations, nominal-time FPR and
update decisions. Padding 250 initial and 9 final rows with zeros is retained for
author alignment, but a separate mask must mark those rows as unscored.

Do not import the native study's 1% calibration cap or selection grid into this
method and still call it the author's recipe. The proposed first run uses the
published repository's fixed detector constants. No assessment-driven threshold,
seed or method search. This is a reused benchmark, with very limited anomaly
counts and annotation feedback; it cannot establish independent generalization.

## Launch gates and current state

Completed: 23 pinned source/config files inventoried; 12 synthetic source checks;
12 adapter/preparation tests; 245 existing thesis tests; initial 537,600-row
preparation from the training CSV. A full raw-value/label replay reached all
11 channels, but the independent high-precision normalization criterion failed.
Keep the failed receipt and original 5e-6 tolerance; do not describe the overall
preparation verification as passed. Direct original-loader parity passed at
00:08:54 UTC on 21 December: all 26 training/10 validation segments and saved
float32 mean/std matched exactly. The largest mean difference from independent
float64 statistics was 0.00031585 standard deviations. This establishes author
execution parity, not a pass of the stricter numerical criterion. It is not
evidence that changing normalization would improve anomaly detection.

Still required before any fitting:

1. Resolve and document preparation arithmetic, retaining the failed check;
   complete source/adapter parity and independent preparation review.
2. Finish the isolated training/replay wrapper, exact interruption recovery,
   update-gate and inference parity tests, and source-license notices.
3. Use a separate pinned Python 3.12 runtime, as declared by the authors. The
   current research environment is Python 3.9; today's function-level audits
   are not validation of the authors' full Python 3.12 runtime. No environment
   or package has been changed. Verify GPU only in the actual selected runtime.
4. Freeze source, settings, initial inputs, runtime and one sequential service;
   independently verify the installed unit, resources and absence of workers.
5. Establish the applicable new-study current-machine authorization only when
   the full experiment is concrete and reviewable. The 19 December approval
   covered the completed native study; no new training is launched by this draft.

Both native services remain stopped. Migration artifacts remain preserved; no
destination verification has occurred. The three-hour follow-up remains active.
RecurRef-AD remains the next exploratory external reference after its separate
version/evaluator/license audit; its post-hoc author results are not ours.
