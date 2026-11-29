"""Frozen-calibration control and limited source-weight adaptation, approved 29 Nov."""
import argparse
import fcntl
import gc
import json
import importlib.metadata
import math
import shutil
import tarfile
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import config, context_expansion as engine, cross_mission_study_v2 as history
from . import mission2_study as sampling
from .calibration_audit import digest
from .data import RobustChannelScaler
from .development import QUANTILES
from .development_recovery import atomic_save, capture_rng, restore_rng, check_protocol
from .evaluation.esa import EventEvaluator
from .full_combinations import inputs_at, load_model, nominal_starts
from .full_similarity_mosad import write_json, save_npy, verify_receipt
from .masked_pilot import reconstruction_error
from .runtime import set_seed
from .short_augmentation import make_training_anomaly
from .thresholds import sweep_thresholds, postprocess

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT/'results_longrun/transfer_adaptation_20261129_v1'
PROTOCOL = ROOT/'docs/research/transfer-adaptation-protocol-2026-11-29.md'
SERVICE = ROOT/'scripts/research/esa-transfer-adaptation.service'
INSTALLED_SERVICE = Path.home()/'.config/systemd/user/esa-transfer-adaptation.service'
TRAIN = history.PREP/'transfer_m2/train'
ASSESSMENT = history.PREP/'transfer_m2/assessment'
CALIBRATION = OUTPUT/'prepared/calibration'
TRAINABLE = ('channel_emb.weight', 'out_head.weight', 'out_head.bias')
EPOCHS = 10
BATCH = 32
LR = 1e-4
WEIGHT_DECAY = 1e-4
FPR_CAP = .01
LOCKS = ('.transfer-adaptation.lock', '.cross-mission-study.lock', '.mission2-study.lock',
         '.context-expansion.lock', '.combination-training.lock', '.wandb-finetuning.lock',
         '.short-no-roll-finetune.lock')


def utcnow():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text())


def seal(path, value):
    """Never silently replace a frozen record, including on recovery."""
    value = json.loads(json.dumps(value, default=str))
    if path.exists():
        if read(path) != value:
            raise ValueError('Frozen record changed: '+str(path))
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json(path, value)


def receipt(folder, name, filenames, **details):
    seal(folder/name, dict(**details, files={n:digest(folder/n) for n in filenames}))


def source_hashes():
    paths = list((ROOT/'esa_thesis').rglob('*.py')) + list((ROOT/'tests/thesis').glob('test_*.py'))
    paths += [PROTOCOL, SERVICE, ROOT/'requirements-test.txt',
              ROOT/'scripts/research/run_transfer_adaptation.sh',
              ROOT/'scripts/research/verify_transfer_adaptation_preparation.py',
              ROOT/'scripts/research/preflight_transfer_adaptation.py']
    return {str(p.relative_to(ROOT)):digest(p) for p in sorted(paths)}


def runtime():
    import sys
    return dict(**history.runtime(), executable=sys.executable,
        packages=sorted((d.metadata.get('Name',''),d.version) for d in importlib.metadata.distributions()),
        cudnn=torch.backends.cudnn.version(), cudnn_benchmark=torch.backends.cudnn.benchmark,
        cudnn_deterministic=torch.backends.cudnn.deterministic,
        deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
        cudnn_tf32=torch.backends.cudnn.allow_tf32,
        float32_matmul_precision=torch.get_float32_matmul_precision(),
        device_capability=list(torch.cuda.get_device_capability(0)))


def configure_trainable(model):
    names = dict(model.named_parameters())
    if not set(TRAINABLE).issubset(names):
        raise ValueError('Source architecture lacks approved parameters')
    for name, param in names.items():
        param.requires_grad_(name in TRAINABLE)
    return [names[n] for n in TRAINABLE]


def verify_frozen_state(model, source_state, adapted):
    actual = model.state_dict()
    if actual.keys() != source_state.keys():
        raise ValueError('Source state keys changed')
    changed = []
    for name, value in actual.items():
        same = torch.equal(value.detach().cpu(), source_state[name].cpu())
        if not same:
            if not adapted or name not in TRAINABLE:
                raise ValueError('Frozen source tensor changed: '+name)
            changed.append(name)
        if not torch.isfinite(value).all():
            raise ValueError('Nonfinite model tensor: '+name)
    return changed


def optimizer_for(model):
    return torch.optim.AdamW(configure_trainable(model), lr=LR, weight_decay=WEIGHT_DECAY,
                            betas=(.9, .999), eps=1e-8)


def adaptation_step(model, optimizer, inputs):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    normal = reconstruction_error(model, inputs, False, 0)
    corrupted = make_training_anomaly(inputs, mode='short_no_roll')
    abnormal = reconstruction_error(model, corrupted, False, 0)
    loss = normal.mean() + config.PA_LAMBDA * torch.relu(
        config.PA_MARGIN-abnormal/(normal.mean().detach()+1e-8)).mean()
    if not torch.isfinite(loss):
        raise ValueError('Nonfinite adaptation loss')
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], config.GRAD_CLIP)
    if not torch.isfinite(norm):
        raise ValueError('Nonfinite adaptation gradient')
    optimizer.step()
    return float(loss.detach())


def select_duration_capped(grid):
    required = ['val_esa_f05', 'val_false_positive_seconds', 'val_nominal_seconds',
                'val_nominal_false_alarm_rate', 'threshold', 'merge_gap', 'min_dur']
    if not np.isfinite(grid[required].to_numpy(dtype=float)).all() or (grid.val_nominal_seconds <= 0).any():
        raise ValueError('Invalid calibration candidates/nominal duration')
    allowed = grid[grid.val_nominal_false_alarm_rate <= FPR_CAP]
    if allowed.empty:
        raise ValueError('No duration-cap candidate; no fallback allowed')
    chosen = allowed.sort_values(['val_esa_f05', 'val_false_positive_seconds', 'threshold', 'merge_gap', 'min_dur'],
                                 ascending=[False, True, False, True, True], kind='stable').iloc[0].to_dict()
    chosen.update(selection_name='anomaly_only_f05_nominal_time_fpr_lte_0.01',
                  selection_type='calibration_only', selection_scope='system_all_channels')
    return chosen


def choose_rule(scores, times):
    ev = EventEvaluator(times, history.labels(2), ('Anomaly',))
    if not ev.by_id:
        raise ValueError('No calibration anomalies')
    grid = sweep_thresholds(scores, evaluator=ev, threshold_values=np.percentile(scores, QUANTILES),
                            merge_gaps=[0, 16, 64], min_durs=[1, 8, 32])
    return select_duration_capped(grid), grid


def verified_historical_split(folder, manifest):
    expected = {'values.npy','available.npy','age_ns.npy','times.npy','excluded.npy','metadata.json'}
    if set(read(folder/'complete.json')['files']) != expected or not verify_receipt(folder, 'complete.json'):
        raise ValueError('Historical preparation receipt inventory differs')
    refs = {}
    for name in sorted(expected):
        path = folder/name
        sha = manifest[str(path.relative_to(history.OUTPUT))]
        if digest(path) != sha:
            raise ValueError('Historical destination array differs: '+str(path))
        refs[str(path.relative_to(ROOT))] = sha
    # The historical top-level inventory deliberately omits nested complete.json
    # files. Authenticate all six members against it, then fingerprint the wrapper.
    refs[str((folder/'complete.json').relative_to(ROOT))] = digest(folder/'complete.json')
    return refs


def historical_inputs():
    """Check this destination's required historical artifacts against saved receipts."""
    manifest = read(history.OUTPUT/'complete.json')['files']
    paths = ['input-selection.json', 'target-normalization.json', 'preparation.json']
    refs = {}
    for relative in paths:
        path = history.OUTPUT/relative
        if digest(path) != manifest[relative]:
            raise ValueError('Historical destination artifact differs: '+relative)
        refs[str(path.relative_to(ROOT))] = manifest[relative]
    for split in ('train', 'assessment'):
        refs.update(verified_historical_split(history.PREP/'transfer_m2'/split, manifest))
    if digest(TRAIN/'complete.json') != read(history.OUTPUT/'preparation.json')['splits']['transfer_m2/train']:
        raise ValueError('Historical training preparation receipt differs')
    old = read(history.OUTPUT/'input-selection.json')
    if old['mapping'] != read(history.RESEARCH/'mapping.json')['primary']:
        raise ValueError('Historical mapping differs')
    sources = old['sources']
    if [(r['job']['method'], r['job']['seed']) for r in sources] != [(m,s) for m in engine.METHODS for s in engine.SEEDS]:
        raise ValueError('Unexpected source inventory')
    for source in sources:
        folder = history.SOURCE/source['job']['name']
        if not verify_receipt(folder, 'trained.json'):
            raise ValueError('Missing historical source receipt')
        for name, sha in [('model.pt',source['model_sha256']), ('trained.json',source['trained_sha256']),
                          ('frozen_rule.json',source['rule_sha256'])]:
            if digest(folder/name) != sha:
                raise ValueError('Source checkpoint changed')
            refs[str((folder/name).relative_to(ROOT))] = sha
    raw = history.verify_raw()
    return dict(mapping=old['mapping'], sources=sources, reference_files=refs, raw_files=raw,
                historical_complete_sha256=digest(history.OUTPUT/'complete.json'),
                scope='Required artifacts on this destination; not full migration reconciliation')


def prepare_calibration(features):
    if verify_receipt(CALIBRATION, 'complete.json'):
        return
    CALIBRATION.mkdir(parents=True, exist_ok=True)
    bounds = history.SPLITS[2]['calibration']
    start, end = [pd.Timestamp(x).value for x in bounds]
    times = np.arange(start, end, 30*10**9, dtype=np.int64)
    shape = (len(times), len(features))
    x = np.full(shape, np.nan, np.float32)
    available = np.zeros(shape, bool)
    age = np.full(shape, -1, np.int64)
    for j, channel in enumerate(features):
        raw = pd.read_pickle(ROOT/f'data/ESA-Mission2/channels/{channel}.zip')
        if raw.shape[1] != 1 or not pd.api.types.is_numeric_dtype(raw.iloc[:,0]):
            raise ValueError('Unsupported source channel')
        rt = pd.DatetimeIndex(raw.index).as_unit('ns').asi8
        values, valid, ages, _ = history.resample(rt, raw.iloc[:,0].to_numpy(), times, start, end, 2, channel)
        x[:,j], available[:,j], age[:,j] = values, valid, ages
        print('Prepared calibration', channel, flush=True)
        del raw, rt; gc.collect()
    for name, values in [('values',x), ('available',available), ('age_ns',age),
                         ('times',times), ('excluded',(~available.all(axis=1)).astype(np.int8))]:
        save_npy(CALIBRATION/(name+'.npy'), values)
    write_json(CALIBRATION/'metadata.json', dict(features=features, bounds=bounds, rows=len(times),
               cadence_seconds=30, max_age_seconds=[600]*len(features), split='calibration', mission=2))
    receipt(CALIBRATION, 'complete.json', ['values.npy','available.npy','age_ns.npy','times.npy','excluded.npy','metadata.json'])


def prepare():
    torch.set_num_threads(2)
    history.require_resources()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    inputs = historical_inputs()
    seal(OUTPUT/'inputs.json', inputs)
    prepare_calibration(list(inputs['mapping'].values()))
    seal(OUTPUT/'preparation.json', dict(inputs_sha256=digest(OUTPUT/'inputs.json'),
         calibration_sha256=digest(CALIBRATION/'complete.json'),
         source_sha256=source_hashes(), runtime=runtime()))
    print('PREPARATION COMPLETE; independent verification and freeze required.', flush=True)


def verify_prepared(full_raw=False):
    prep = read(OUTPUT/'preparation.json')
    if digest(OUTPUT/'inputs.json') != prep['inputs_sha256'] or digest(CALIBRATION/'complete.json') != prep['calibration_sha256']:
        raise ValueError('Preparation receipt changed')
    if not verify_receipt(CALIBRATION, 'complete.json'):
        raise ValueError('Missing calibration preparation')
    inp = read(OUTPUT/'inputs.json')
    refs = dict(inp['reference_files'])
    if full_raw:
        refs.update(inp['raw_files'])
    for name, sha in refs.items():
        if digest(ROOT/name) != sha:
            raise ValueError('Frozen input changed: '+name)
    if source_hashes() != prep['source_sha256'] or json.loads(json.dumps(runtime())) != prep['runtime']:
        raise ValueError('Source/runtime changed after preparation')
    return inp


def freeze():
    torch.set_num_threads(2)
    verify_prepared(True)
    names = ('test-verification.json', 'preflight-verification.json', 'gpu-preflight.json')
    for name in names:
        rec = read(OUTPUT/name)
        if not rec['passed'] or rec['source_sha256'] != source_hashes():
            raise ValueError('Prelaunch verification missing or stale: '+name)
    if read(OUTPUT/'preflight-verification.json')['preparation_sha256'] != digest(OUTPUT/'preparation.json'):
        raise ValueError('Preparation audit is stale')
    if digest(INSTALLED_SERVICE) != digest(SERVICE):
        raise ValueError('Installed service differs')
    plan = dict(experiment='transfer_adaptation_20261129_v1', source_sha256=source_hashes(),
                preparation_sha256=digest(OUTPUT/'preparation.json'), runtime=runtime(),
                receipts={n:digest(OUTPUT/n) for n in names}, installed_service_sha256=digest(SERVICE),
                settings={k:str(v) for k,v in vars(config).items() if k.isupper()},
                epochs=EPOCHS, batch=BATCH, lr=LR, weight_decay=WEIGHT_DECAY, scheduler=None,
                trainable=TRAINABLE, primary_event_definition='anomaly_only', nominal_time_fpr_cap=FPR_CAP,
                assessment_used_for_selection=False, benchmark_reuse=True)
    check_protocol(OUTPUT/'frozen', plan, (OUTPUT/'frozen').exists())
    archive = OUTPUT/'frozen-source.tar.gz'
    if not archive.exists():
        with tarfile.open(archive.with_suffix('.tmp'), 'w:gz') as tar:
            for relative in source_hashes():
                tar.add(ROOT/relative, arcname=relative)
        archive.with_suffix('.tmp').replace(archive)
    with tarfile.open(archive, 'r:gz') as tar:
        import hashlib
        for relative, sha in source_hashes().items():
            if hashlib.sha256(tar.extractfile(relative).read()).hexdigest() != sha:
                raise ValueError('Frozen source archive differs')
    seal(OUTPUT/'launch-ready.json', dict(plan_sha256=digest(OUTPUT/'frozen/protocol.json'),
         source_archive_sha256=digest(archive)))
    print('FROZEN; ready for a single sequential worker.', flush=True)


def check_frozen(full_raw=False):
    inp = verify_prepared(full_raw)
    plan = read(OUTPUT/'frozen/protocol.json')
    ready = read(OUTPUT/'launch-ready.json')
    if digest(OUTPUT/'frozen/protocol.json') != ready['plan_sha256']:
        raise ValueError('Frozen plan changed')
    if plan['source_sha256'] != source_hashes() or plan['runtime'] != json.loads(json.dumps(runtime())):
        raise ValueError('Frozen implementation/runtime changed')
    if plan['settings'] != {k:str(v) for k,v in vars(config).items() if k.isupper()}:
        raise ValueError('Frozen settings changed')
    if digest(INSTALLED_SERVICE) != plan['installed_service_sha256'] or digest(OUTPUT/'preparation.json') != plan['preparation_sha256']:
        raise ValueError('Service or preparation changed')
    for name, sha in plan['receipts'].items():
        if digest(OUTPUT/name) != sha:
            raise ValueError('Preflight receipt changed')
    history.require_resources()
    return inp


def load_target(folder, mapped):
    meta = read(folder/'metadata.json')
    indices = [meta['features'].index(c) for c in mapped]
    return np.load(folder/'values.npy', mmap_mode='r')[:,indices].copy(), np.load(folder/'excluded.npy'), np.load(folder/'times.npy')


def target_scaler(mapped):
    norm = read(history.OUTPUT/'target-normalization.json')
    indices = [norm['features'].index(c) for c in mapped]
    scaler = RobustChannelScaler()
    scaler.median_ = np.asarray(norm['median'],np.float32)[indices]
    scaler.iqr_ = np.asarray(norm['iqr'],np.float32)[indices]
    return scaler


def build_model(source, folder, arm, device='cuda'):
    if verify_receipt(folder, 'model-complete.json'):
        return
    job = source['job']; source_path = history.SOURCE/job['name']/'model.pt'
    set_seed(job['seed'])
    model, _, features, masked = load_model(source_path, device)
    if features != job['features'] or masked:
        raise ValueError('Unexpected source checkpoint interface')
    source_state = torch.load(source_path, map_location='cpu', weights_only=False)['model_state_dict']
    scaler = target_scaler(source['mapped_features'])
    history_rows = []; elapsed = 0.; changed = []
    if arm == 'C':
        optimizer = optimizer_for(model)
        x, excluded, _ = load_target(TRAIN, source['mapped_features'])
        engine.scale_inplace(x, scaler)
        starts = nominal_starts(excluded); batches = math.ceil(len(starts)/BATCH)
        epoch = batch = 0; loss_sum = 0.; count = 0
        checkpoint = folder/'checkpoint_last.pt'
        provenance = dict(source_sha256=source['model_sha256'], source_name=job['name'],
                          frozen_plan_sha256=digest(OUTPUT/'frozen/protocol.json'))
        if checkpoint.exists():
            saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
            if saved['provenance'] != provenance:
                raise ValueError('Resume provenance differs')
            model.load_state_dict(saved['model_state_dict']); optimizer.load_state_dict(saved['optimizer_state_dict'])
            epoch, batch = saved['epoch'], saved['batch']
            history_rows, loss_sum, count, elapsed = saved['history'], saved['loss_sum'], saved['count'], saved['elapsed_seconds']
            restore_rng(saved['rng'])
            verify_frozen_state(model, source_state, True)
        segment_start = time.monotonic()
        def save():
            verify_frozen_state(model, source_state, True)
            atomic_save(dict(provenance=provenance, model_state_dict=model.state_dict(),
                optimizer_state_dict=optimizer.state_dict(), rng=capture_rng(), epoch=epoch, batch=batch,
                history=history_rows, loss_sum=loss_sum, count=count,
                elapsed_seconds=elapsed+time.monotonic()-segment_start), checkpoint)
            write_json(folder/'progress.json', dict(stage='adaptation', epoch=epoch, batch=batch,
                       batches=batches, total_epochs=EPOCHS, at=utcnow()))
        if not checkpoint.exists():
            save()
        while epoch < EPOCHS:
            order = engine.epoch_order(starts, epoch, job['seed'])
            while batch < batches:
                inputs = inputs_at(x, order[batch*BATCH:(batch+1)*BATCH], device)
                loss_sum += adaptation_step(model, optimizer, inputs)*len(inputs); count += len(inputs)
                batch += 1
                if batch % 100 == 0 or batch == batches:
                    save()
                    print(job['name'], 'C epoch', epoch+1, '/', EPOCHS, 'batch', batch, '/', batches, flush=True)
            history_rows.append(dict(epoch=epoch+1, loss=loss_sum/count, samples=count, lr=LR))
            epoch += 1; batch = 0; loss_sum = 0.; count = 0; save()
        elapsed += time.monotonic()-segment_start
        changed = verify_frozen_state(model, source_state, True)
        if not changed:
            raise ValueError('Adaptation changed no trainable tensor')
        del x, optimizer
    else:
        verify_frozen_state(model, source_state, False)
    atomic_save(dict(model_state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()},
        features=features, mapped_features=source['mapped_features'], masked=False,
        scaler_median=scaler.median_, scaler_iqr=scaler.iqr_, source_model_sha256=source['model_sha256'],
        target_mission=2, arm=arm, seed=job['seed']), folder/'model.pt')
    pd.DataFrame(history_rows, columns=['epoch','loss','samples','lr']).to_csv(folder/'history.csv', index=False)
    write_json(folder/'weight-verification.json', dict(source_model_sha256=source['model_sha256'],
        all_frozen_tensors_equal=True, changed_tensors=changed,
        trainable_names=list(TRAINABLE) if arm=='C' else [],
        trainable_parameters=sum(p.numel() for n,p in model.named_parameters() if arm=='C' and n in TRAINABLE),
        total_parameters=sum(p.numel() for p in model.parameters()), adaptation_seconds=elapsed))
    receipt(folder, 'model-complete.json', ['model.pt','history.csv','weight-verification.json'])


def calibrate(source, folder, arm):
    if verify_receipt(folder, 'calibrated.json'):
        return
    model, scaler, _, _ = load_model(folder/'model.pt', 'cuda')
    x, _, times = load_target(CALIBRATION, source['mapped_features'])
    engine.scale_inplace(x, scaler)
    scores = sampling.score(model, x, 'cuda', BATCH)
    rule, grid = choose_rule(scores, times)
    save_npy(folder/'calibration_score.npy', scores)
    save_npy(folder/'calibration_prediction.npy', postprocess(scores>rule['threshold'],int(rule['merge_gap']),int(rule['min_dur'])))
    grid.to_csv(folder/'calibration_candidates.csv', index=False)
    seal(folder/'frozen_rule.json', dict(arm=arm, source=source['job']['name'], rule=rule,
         checkpoint_sha256=digest(folder/'model.pt'), benchmark_reuse=True, assessment_used=False))
    receipt(folder, 'calibrated.json', ['model-complete.json','calibration_score.npy','calibration_prediction.npy',
            'calibration_candidates.csv','frozen_rule.json'])
    print('CALIBRATED', source['job']['name'], arm, flush=True)


def joint_freeze(inputs):
    records = []
    for source in inputs['sources']:
        for arm in ('B','C'):
            folder = OUTPUT/source['job']['name']/arm
            if not verify_receipt(folder, 'model-complete.json') or not verify_receipt(folder, 'calibrated.json'):
                raise ValueError('All18 model/calibration receipts required before assessment')
            records.append(dict(source=source['job']['name'], arm=arm, model_sha256=digest(folder/'model.pt'),
                calibration_sha256=digest(folder/'calibrated.json'), rule=read(folder/'frozen_rule.json')))
    if len(records) != 18:
        raise ValueError('Exactly18 B/C selections required')
    seal(OUTPUT/'selection_complete.json', dict(selections=records, inputs_sha256=digest(OUTPUT/'inputs.json')))
    return records


def assess(source, folder, arm, mapping):
    # This gate is deliberately checked again at the assessment entry point.
    joint_freeze(read(OUTPUT/'inputs.json'))
    if verify_receipt(folder, 'assessed.json'):
        return
    model, scaler, _, _ = load_model(folder/'model.pt', 'cuda')
    x, _, times = load_target(ASSESSMENT, source['mapped_features'])
    engine.scale_inplace(x, scaler); scores = sampling.score(model, x, 'cuda', BATCH)
    job = source['job']
    identity = dict(name=job['name'], mission=2, method=job['method'], seed=job['seed'], arm=arm,
                    condition='target_calibration' if arm=='B' else 'limited_adaptation')
    history.report(folder, identity, 2, [mapping[f'channel_{n}'] for n in range(40,48)], times, scores,
                   read(folder/'frozen_rule.json')['rule'])


def run():
    torch.set_num_threads(2)
    inputs = check_frozen(True)
    for index, source in enumerate(inputs['sources'], 1):
        for arm in ('B','C'):
            check_frozen()
            folder = OUTPUT/source['job']['name']/arm; folder.mkdir(parents=True, exist_ok=True)
            print('SOURCE', index, '/9', source['job']['name'], 'ARM', arm, utcnow(), flush=True)
            build_model(source, folder, arm)
            gc.collect(); torch.cuda.empty_cache()
            calibrate(source, folder, arm)
            gc.collect(); torch.cuda.empty_cache()
    check_frozen(True); joint_freeze(inputs)
    print('ALL18 SELECTIONS FROZEN before assessment inference', utcnow(), flush=True)
    for source in inputs['sources']:
        for arm in ('B','C'):
            check_frozen()
            assess(source, OUTPUT/source['job']['name']/arm, arm, inputs['mapping'])
            gc.collect(); torch.cuda.empty_cache()
    paths = [OUTPUT/s['job']['name']/arm/'metrics.csv' for s in inputs['sources'] for arm in ('B','C')]
    results = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
    if len(results) != 288:
        raise ValueError('Expected288 metric rows')
    results.to_csv(OUTPUT/'all_results.csv', index=False)
    receipt(OUTPUT, 'complete.json', [str(p.relative_to(OUTPUT)) for p in OUTPUT.rglob('*') if p.is_file()
            and p.name != 'complete.json' and not p.name.endswith('.tmp')],
            computation_complete=True, independent_verification_pending=True, metric_rows=288)
    print('COMPUTATION COMPLETE; independent verification/publication pending.', flush=True)


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('stage', choices=['prepare','freeze','run'])
    args = parser.parse_args(); handles = []
    for name in LOCKS:
        handle = (ROOT/name).open('a'); fcntl.flock(handle, fcntl.LOCK_EX|fcntl.LOCK_NB); handles.append(handle)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    try:
        {'prepare':prepare, 'freeze':freeze, 'run':run}[args.stage]()
    except Exception:
        failures = OUTPUT/'failures'; failures.mkdir(exist_ok=True)
        write_json(failures/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')+'.json'),
                   dict(stage=args.stage, at=utcnow(), traceback=traceback.format_exc()))
        raise


if __name__ == '__main__':
    main()
