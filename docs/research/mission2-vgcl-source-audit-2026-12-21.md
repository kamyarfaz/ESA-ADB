# Mission2 external-method audit: validation-gated continual learning

The public Mission2 continual-learning recipe is now specified sufficiently to
test its data, timing and evaluation contracts. No new detector has been trained
or applied to assessment telemetry. The next comparison remains the external
method, not another native scaling ablation. See the
[draft reproduction protocol](mission2-vgcl-reproduction-protocol-2026-12-21.md).

The source is Kuhn et al.'s
[public repository at d69444b64d885c95f6165a4deb0c0237efbe4573](https://github.com/DerKuhno/validation-gated-continual-learning/tree/d69444b64d885c95f6165a4deb0c0237efbe4573).
Seven additional files were acquired, including the dataset, initial trainer,
base model and fine-tuning implementation. The combined manifest pins 23 files.
The publisher's full paper remained inaccessible on this check; the author's
[website](https://nilskuhn.com/) links back to the publisher and source but does
not resolve the exact Mission2 anomaly-only performance. No headline score has
been adopted as our result.

## Executed checks

Twelve synthetic checks ran directly against allowlisted source method bodies.
The harness verifies file hashes before loading them, does not execute external
module entrypoints or constructors, and does not create models or optimizers.
The external methods' statements are preserved; decorators are unwrapped and
annotations postponed to enable function-level testing in the research runtime.
This is not a full Python 3.12 environment reproduction.

| Check | Observation |
|---|---|
| Source integrity | All 23 pinned file hashes matched |
| Initial split | Uses 80% of elapsed time, not 80% of row count |
| Stream update indices | Adapter agrees with source on six stream lengths, including partial and exact batch endings |
| Forecast alignment | Default aggregation uses the first of 10 forecast horizons |
| Initial smoothing | Changing residual 300 changes smoothed error 0 |
| Initial thresholds | Changing residuals 530–549 changes threshold 0 |
| Alarm dilation | A pulse at 900 produces flags 800–1000: 100 samples/30 minutes each way |
| Timing bound | Six suffix-perturbation tests preserve flags finalized before their conservative data-availability bound |
| Short input | Source fails with 500 residuals; adapter refuses such streams |
| Author metric scaling | Constant-one binary channels become zero under the wrapper's min-max scaling |
| Replay validation split | Removing 100 initial flagged rows from 1000 yields 800 training and 100 validation rows |
| Cache identity | Changing last_16_weeks leaves the author's cache key unchanged |

The independent adapter/preparation suite passed 12 tests. These cover future or
missing feedback receipts, first-target/padding alignment, update boundaries,
short annotated-event resampling, unique-ID and clipped-boundary evaluation,
rare-event neutrality and separate input/whole-system scopes. All 245 existing
thesis tests also passed. Synthetic fixture fits in that regression suite are
software tests, not new real Mission2 fits or detection results.

## Actual initial preparation and retained numerical failure

Only the 21-month training CSV was prepared; the assessment CSV was not opened.
The initial 537,600 rows span 2001-06-11 00:00:18 to 2001-10-01 00:00:00 UTC.
Removing any nonzero channel 18–28 label leaves 422,599 training and 106,326
validation rows; 8,675 rows are excluded. There are 26 training and 10 validation
segments, yielding 415,865 and 103,736 windows of 250+10 samples.

Independent reconstruction from the 11 raw channels matched all 5,913,600
float32 value cells and 5,913,600 label cells, including the benchmark's
short-event restoration. It also checked the complete training/validation masks,
segment boundaries and window counts. Raw channel files contain the full mission;
the replay restricts calculations to the initial training interval and its
preceding resampling bin. No assessment values were prepared or scored.

The subsequent high-precision normalization check **failed** at 00:06:44 UTC.
Saved float32 means differed from independently calculated float64 means by up
to 0.00031585 standard deviations, exceeding the predeclared 5e-6 bound. Relative
std differences remained below 1.38e-7. The source, log, receipt and tolerance are
retained; no tolerance was relaxed and no model was altered.

A separate probe executed the original author loader on the actual training
CSV with a data-only storage class, avoiding Torch, caching and test loading.
It passed at 00:08:54 UTC: all 26/10 segments and float32 mean/std matched the new
preparation exactly. This identifies source arithmetic rather than an adapter
mismatch. It establishes author-loader parity but does not erase or supersede
the failed numerical check. No claim is made that the small discrepancy causes
missed anomalies or warrants another normalization campaign.

## Current next step

Finish the isolated execution wrapper and independently review the preparation
qualification before freezing a run. The proposed comparison is 12 trajectories:
static, fine-tuning, ER and SER at seeds 42/43/44, sharing three identical initial
states. The paper recipe uses ten seeds, so the reduced seed count is explicit.
Retain the author's annotated-feedback and retrospective-output assumptions in
the reproduction; a truly causal deployment adaptation would be a separate
declared method. Keep corrected metrics separate from the author's wrapper.

Python 3.12 is available through the bundled runtime, but it does not contain
the required scientific/training dependencies. No packages were installed and
the frozen Python 3.9 research environment was unchanged. Training/replay/resume
implementation, full runtime/GPU verification, experiment freeze and applicable
new-study launch authorization are still outstanding. Do not treat this report
as launch authorization or an overall preparation pass.

Both completed native services were checked as successful/inactive with PID 0;
they must not restart. There is no new real model fit, no assessment result and
no verified usable Mission2 detector yet. The prior baseline remains delivered.
Migration artifacts remain intact; no destination copy was verified.

## Evidence

- [Source manifest](tables/mission2-vgcl-2026-12-21/source-manifest.json)
- [Synthetic source execution](tables/mission2-vgcl-2026-12-21/source-audit-attempt01.json)
- [Initial preparation](tables/mission2-vgcl-2026-12-21/preparation.json)
- [Retained numerical verification failure](tables/mission2-vgcl-2026-12-21/verification-attempt01.json)
- [Original-loader parity](tables/mission2-vgcl-2026-12-21/author-loader-parity-attempt01.json)
- [Numerical differences](tables/mission2-vgcl-2026-12-21/normalization-diagnostic.json)

Detailed logs and the first verifier source are retained in
`outputs/mission2-vgcl-audit-20261221`; prepared arrays remain outside source Git
under `results_longrun/mission2_vgcl_initial_20261221_v1`.
