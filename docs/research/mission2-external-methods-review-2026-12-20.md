# Mission2: external research and reproduction priorities

The next work should reproduce external Mission2 methods before inventing
another local detector variant. This follows the user's explicit correction on
20 December. The completed native baseline remains useful evidence, but it does
not satisfy the request to find a working approach from papers and others' code.
The previous proposed scaling/aggregation ablation is deferred as the main study.

This review examines primary papers' methods/results, official ESA/Kaggle
materials and pinned public source code. Author-reported results below have
not been reproduced locally. No third-party training code was executed, no
packages were installed, and no new training or assessment scoring was started.

| Source | What it contributes | Mission2 evidence and limitation | Reproduction decision |
|---|---|---|---|
| [Kuhn et al., Validation-gated continual learning](https://doi.org/10.1016/j.actaastro.2026.07.065), Acta Astronautica 2026 | Forecasting models update with new telemetry and replay old observations; validation decides whether an update is retained. | Publisher preview confirms both missions. The accessible abstract's 0.929 headline cannot be assigned to Mission2 anomaly-only performance. Full publisher results were not accessible. | First published-method reproduction candidate: the authors provide explicit Mission2 static/fine-tuning/ER/SER recipes and public code. Resolve supervision, timing and metric details first. |
| [RecurRef-AD](https://github.com/jirungx/RecurRef-AD/tree/8eef53f9a2a1253414b1311087e886eda77bb7d7) | Screens recent reference windows against older history; handles recurring transitions and reset-like behavior; combines cross-channel evidence. | Stored M2 output reports anomaly-only F0.5=0.57579, 3/6 IDs: id_615, id_631, id_635. The configuration explicitly discloses post-hoc official-test design and no independent validation. It uses ESA-AD v2. | Strong exploratory reproduction target because it exposes IDs and ablations. First reconcile dataset/version, evaluator and source permissions; do not copy its result into our validated-results table. |
| [Alcarria et al., Structure-Aware Unsupervised Anomaly Detection with Adaptive EVT](https://arxiv.org/abs/2609.10017) | Mission-specific regime modeling, monthly updating, and tail-based thresholds. | Reports M2 F0.5=0.698 with TNR=0.801 under a different monthly protocol; this is not an established anomaly-only score. Preprocessing preserves annotated short events; mission characterization uses complete datasets. | Relevant adaptive-regime candidate. Our static, grouped feature baseline was not a reproduction and cannot refute this paper. Exact implementation/protocol alignment is still needed. |
| [Official ESA Kaggle final results](https://ai4gs.space-codev.org/esa-adb/competitions/) and [winning short paper](https://ai4gs.space-codev.org/esa-adb/papers/PablovVerde.pdf) | Telemanom errors with dynamic IQR thresholding; other finalists use statistical voting and ensembles. | The published winning recipe uses Mission1 channels41–46. Its centered window needs future context. Official final score0.865 and the short paper's earlier private-score0.888 refer to different stages. | Borrow residual-threshold ideas only through a declared causal adaptation; these are not Mission2 success or transfer results. |
| [ParsaBN competition paper](https://ai4gs.space-codev.org/esa-adb/papers/ParsaBN.pdf) | Statistical channel voting using distribution bounds; false-alarm control matters more than a complicated architecture. | Mission1 competition work; a high private score does not establish Mission2 performance. | A voting mechanism is a useful comparator, but manually selected Mission1 channels and thresholds must not be transplanted. |
| [Nguyen et al., Toward Deployable Satellite Anomaly Detection](https://arxiv.org/abs/2607.07335) | Compares supervised CNN/GCN/GAT with ECOD and Elliptic Envelope on both missions. | Full M2 table reports CNN F0.5=0.2792; no anomaly-only ID inventory establishes parity with our objective. Supervised and unsupervised preparation also differ. | Secondary architecture reference, not evidence that a GNN solves Mission2. A prediction-level evaluator audit precedes any reproduction claim. |
| [JSempereH benchmark code](https://github.com/JSempereH/ESA-ADB-anomaly-detection/tree/809b32c205a65f0ff5cbc5f12685087e377e0102) | Many CPU and streaming baselines, with reproducible-looking configuration infrastructure. | At the inspected commit, event accounting iterates annotation rows and detected intervals, rather than our unique-ID convention. | Useful implementation ideas; headline scores cannot be ranked against our corrected ID results without replay. |
| [Beyond Earthbound Benchmarks](https://openreview.net/pdf/6154099cad3804f7d7b3242e0748aa3b8d6fb68f.pdf) | Zero-shot forecasting with Chronos-2, TimesFM-2.5, TiRex and Credence. | Reports MASE/CRPS forecasting, not Mission2 anomaly-ID detection. The paper was readable through the browser; direct local download returned403. | Later representation candidate, not present evidence that foundation models solve detection. |
| [Steriod's own ESA case study](https://steriod.ai/blog/esa-benchmark) | Rule-based monitoring, episode merging and explicit handling of operating-regime changes. | Self-reports M2 full-set F0.5=0.307, or0.579 after three labeled simulated operator baseline approvals; uses a different walk-forward protocol and all labeled events. | Operational design reference. The reviewed page supplies no reproducible detector package or anomaly-only ID evidence. |

The [official benchmark, Table19](https://data.mlr.press/assets/pdf/v03-23.pdf)
confirms channels18–28 as the Mission2 lightweight panel and shows very poor
anomaly-only event scores for the original baselines. This establishes that
Mission2 is difficult, not impossible. The official Mission1 panel is41–46;
our older40–47 panel was a project extension. Keep all47 Mission2 target
channels in whole-system evaluation even when a method consumes only the panel.

The most useful new lead is the continual-learning implementation. Its pinned
commit is `d69444b64d885c95f6165a4deb0c0237efbe4573`, Apache-2.0 licensed.
Sixteen implementation/configuration files were saved and inspected, alongside
the README and repository tree. Important verified details:

- [Configuration](https://github.com/DerKuhno/validation-gated-continual-learning/blob/d69444b64d885c95f6165a4deb0c0237efbe4573/src/experiment_config.py): M2 inputs18–28; 21-month benchmark split; initial16-week history;250-step input and10-step forecast; two80-unit LSTM layers. It configures both anomaly-only and combined-event metrics.
- [Data loader](https://github.com/DerKuhno/validation-gated-continual-learning/blob/d69444b64d885c95f6165a4deb0c0237efbe4573/src/esaadb_dataset.py): train-derived normalization; annotation-based nominal segments; chronological validation. Reusing the method on another mission is not unchanged Mission1-weight transfer.
- [Streaming loop](https://github.com/DerKuhno/validation-gated-continual-learning/blob/d69444b64d885c95f6165a4deb0c0237efbe4573/src/Main_loop.py) passes observed-stream annotation flags into replay. [Replay preparation](https://github.com/DerKuhno/validation-gated-continual-learning/blob/d69444b64d885c95f6165a4deb0c0237efbe4573/src/dataset_manager.py) removes flagged observations. Reproduction must disclose this label-feedback assumption and when labels become available.
- [ER update](https://github.com/DerKuhno/validation-gated-continual-learning/blob/d69444b64d885c95f6165a4deb0c0237efbe4573/src/CL_methods/er.py) saves the old checkpoint, evaluates validation loss, and restores the best retained checkpoint after updating. This is a concrete useful mechanism to reproduce.
- [Detector](https://github.com/DerKuhno/validation-gated-continual-learning/blob/d69444b64d885c95f6165a4deb0c0237efbe4573/src/detector.py) uses batch-window thresholds and alarm expansion, so retrospective outputs must not silently be called zero-latency online detection.
- [Evaluator wrapper](https://github.com/DerKuhno/validation-gated-continual-learning/blob/d69444b64d885c95f6165a4deb0c0237efbe4573/src/metrics/MetricsEvaluator.py) filters labels to selected channels and drops boundary-crossing intervals. We need an unchanged author-result view and a separate corrected whole-system view, rather than conflating scopes.

The available text and source are enough to prioritize a reproduction audit;
they do not establish an exact verified Mission2 performance number. No results
CSV/checkpoints were present in the inspected repository tree. The full paper's
Mission2 figure and the exact label-feedback assumptions remain unresolved.

For RecurRef, the [expected output](https://github.com/jirungx/RecurRef-AD/blob/8eef53f9a2a1253414b1311087e886eda77bb7d7/config/expected_esa.json)
and [selection declaration](https://github.com/jirungx/RecurRef-AD/blob/8eef53f9a2a1253414b1311087e886eda77bb7d7/config/frozen_esa.json)
are both retained. They are evidence of an author-reported, exploratory result,
not fresh test evidence. The reported anomaly-only channel F0.5 is0.10417,
so systemwide temporal detection must also be separated from localization.

My recommendation is to prepare the authors' Mission2 continual-learning
static-versus-replay comparison as the first published-method reproduction,
and RecurRef as the second, explicitly exploratory reference. This ranking
reflects reproducibility and relevance, not a claim that either is already
successful on our data. The adaptive EVT paper remains a third candidate until
its exact code, score calibration and annotation-dependent preprocessing are
reconciled. Do not start another generic Transformer or scaling-only campaign
in place of this work.

Before a real run, preserve author source/configuration, inventory dataset and
label versions, test evaluator parity on synthetic cases, specify label-feedback
timing and permissible detection latency, and write the concrete comparison
protocol. Keep author-result reproduction separate from a leakage-controlled
adaptation. Report every seed, false-alarm duration, missed/detected ID, both
event definitions and both input scopes. No selection from the reused assessment
can support an independent-generalization claim. Any new fitting still needs
the applicable current-machine authorization and preparation/runtime freeze;
the completed services remain stopped.

Source snapshots are retained in `outputs/mission2-literature-20261220/sources`;
the compact [source inventory](tables/mission2-literature-2026-12-20/source-inventory.json)
records acquisition hashes. Full third-party texts and code are not committed
as our own source. The scheduled three-hour updates should now emphasize papers
read, code audited, reproduction progress and blockers. The usable-model
objective remains open.
