# Mission2 native baseline delivery

The baseline evaluation and its delivery are complete. The research objective of
a dependable Mission2 anomaly detector remains unresolved.

- [Academic report](mission2-native-results-2026-12-20.md)
- [Report PDF](../../outputs/mission2-native-20261220/mission2-native-results-20261220.pdf)
- [Historical workbook with three additive sheets](../../outputs/mission2-native-20261220/ESA_thesis_results_full_and_historical_20261220.xlsx)
- [All 280 metrics](tables/mission2-research-2026-12-18/verified_metrics_20261220.csv)
- [All 280 event-ID records](tables/mission2-research-2026-12-18/verified_event_ids_20261220.csv)
- [W&B evaluations](https://wandb.ai/kamyarfaz-politecnico-di-torino/esa-thesis-finetuning/groups/mission2-native-20261218-v1-evaluation)
- [Separate Mission2 PR](https://github.com/kamyarfaz/ESA-ADB/pull/2), stacked on the existing PCA PR
- [Essential artifact Release](https://github.com/kamyarfaz/ESA-ADB/releases/tag/mission2-native-20261218-v1)

Independent verification covers all 280 metric/ID records, complete prediction
and aggregation replay, and predetermined inference spots across 112 components.
All 14 W&B runs were freshly downloaded and checked, including 1,680 summary
values. Workbook checks preserve all 10 prior sheets, values, formulas, styles,
calculation settings and opening view. All four PDF pages were rendered and
inspected. Six GitHub downloads and all 80 original publication file object
hashes matched the local commit.

Fresh Release downloads passed four archive hashes and all 1,194 member hashes.
Direct PDF, workbook and CSV assets also passed fresh-download checks. Both
final verification receipts were uploaded, freshly downloaded and compared.
The published Release has 13 assets. Large prepared arrays and raw telemetry
are omitted from these essential archives; their manifests and generating
source are preserved. Full local study arrays and migration artifacts remain
intact. No migration destination or external-drive verification is claimed.

Both completed experiment services remain stopped (fit service disabled;
scoring-only unit static and not enabled at boot). No new training has started.
The four-test read-only diagnostic follows its separately documented
[training/calibration protocol](mission2-native-diagnostic-protocol-2026-12-20.md).
Its findings cannot be used to call the reused assessment independent validation.

The central result remains limited: reference Isolation Forest detects 1/6
systemwide anomalies per seed; full robust/regime detects 2/6 with more than
3,400 false alarm events. Every model misses id_631. The original numerical
audit failure remains a limitation. Passing execution checks and publishing
artifacts do not establish numerical robustness or a satisfactory detector.
