# Unchanged-service recovery after package inventory guard exit

The source-initialized transfer study began29November2026 at18:31:30 CET.
Short-no-roll seed42 completed all10 adaptation epochs and both B/C calibration
rules. At18:52:14 CET the next `check_frozen()` exited with “Source/runtime changed
after preparation”. There was no automatic restart and no assessment inference.

On30November the source inventory still matched all133 frozen hashes. A fresh
Python process exactly reproduced the frozen runtime. Loading the source model
did not change that inventory. Constructing the unchanged AdamW optimizer added
setuptools' bundled `_vendor` directory and a Torch temporary module directory
to sys.path. The package inventory then exposed16 bundled metadata entries,
increasing from65 to81, while every other recorded runtime field stayed equal.
This was reproduced without fitting a model. Details, locations and before/after
inventories are recorded in
tables/transfer-adaptation-2026-11-29/runtime-inventory-diagnosis.json.

The scientific settings, source, frozen manifests, service and installed packages
were not edited to bypass this failure. Independent recovery checks rehashed all
183 required raw files, prepared inputs and historical source checkpoints, and
verified the service/runtime/source freeze in a fresh process. Both completed
B/C receipts and checkpoints passed; B matches every source tensor, C differs
only in the three approved tensors, and target scalers match. Both99-row
calibration grids, selected rules and prediction arrays replayed exactly.
The C history contains all10 epochs with57,768 samples each. See
tables/transfer-adaptation-2026-11-29/recovery-verification-20261130.json.

After confirming no runner,23GiB available host RAM,10,574MiB free GPU memory and
663GiB disk, the same `esa-transfer-adaptation.service` was started at
00:07:52 CET on30November, PID3591367. It preserves and skips completed work.
The five-hour stopped interval must not be counted as productive training.

The unchanged guard can stop subsequent invocations after an adaptation fit
loads the same bundled metadata. Recovery is limited to the user's already
authorized procedure: inspect the exact cause and new failure log, verify fresh
runtime/source/data/service fingerprints and completed artifacts, check resources
and absence of another runner, then start the same unchanged service. A different
mismatch must be investigated; do not assume all future failures share this cause.
No new map, threshold search, model selection, training settings, interpreter or
guard suppression is authorized by this note. Keep each failure and recovery
timestamp. All18 rules remain required before assessment.
