"""Matched source-only PCA transfer; historical studies are read-only inputs."""
import argparse
import fcntl
import gc
import importlib.metadata
import json
import platform
import shutil
import site
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import config, context_expansion as engine, mission2_study as sampling
from .calibration_audit import digest, detection_ids
from .development import QUANTILES
from .development_recovery import atomic_save, capture_rng, restore_rng
from .evaluation.esa import EventEvaluator
from .full_combinations import inputs_at, make_optimizer, nominal_starts, unmask
from .full_similarity_mosad import save_npy, verify_receipt, write_json
from .masked_pilot import MaskedAE, reconstruction_error
from .models import MultivariateAE
from .runtime import set_seed, log
from .short_augmentation import make_training_anomaly
from .source_pca import FrozenSourcePCA, fit_source_pca
from .thresholds import postprocess, sweep_thresholds
from .transfer_adaptation import select_duration_capped

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'results_longrun/pca_transfer_20261205_v1'
PROTOCOL = ROOT / 'docs/research/pca-transfer-protocol-2026-12-05.md'
MAPPING_FILE = ROOT / 'docs/research/tables/transfer-adaptation-2026-11-29/inputs.json'
INTEGRITY = ROOT / 'docs/research/tables/mission-cross-channel-2026-11-02/raw-integrity.json'
SERVICE = ROOT / 'scripts/research/esa-pca-transfer.service'
METHODS = ('short_no_roll', 'pretrain_finetune', 'expanded_short_no_roll')
EPOCHS, PRETRAIN_EPOCHS, BATCH, CAL_EVERY = 40, 20, 32, 5
SEEDS = (42, 43, 44)
STEP = 30_000_000_000
SPLITS = {
    'm1_train': (1, '2000-01-01', '2006-01-01'),
    'm1_calibration': (1, '2006-01-01', '2007-01-01'),
    'm1_assessment': (1, '2007-01-01', '2014-01-01'),
    'm2_assessment': (2, '2001-10-01', '2003-07-01'),
}


def read(path):
    return json.loads(Path(path).read_text())


def seal(path, value):
    value = json.loads(json.dumps(value, default=str))
    if path.exists():
        if read(path) != value:
            raise ValueError('Sealed artifact changed: ' + str(path))
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json(path, value)


def receipt(folder, name, files, **extra):
    seal(folder / name, dict(files={n: digest(folder / n) for n in files}, **extra))


def mapping():
    result = read(MAPPING_FILE)['mapping']
    expected = [f'channel_{i}' for i in (40,41,42,43,44,45,46,47,33,49,14,21,29)]
    if list(result) != expected or len(set(result.values())) != 13:
        raise ValueError('Historical correspondence schema changed')
    return result


def features(panel, mission=1):
    m = mapping()
    return list(m if mission == 1 else m.values())[:10 if panel == 'base' else 13]


def jobs():
    return [dict(name=f'{method}_s{seed}_{arm}', method=method, seed=seed, arm=arm,
                 panel='expanded' if method == 'expanded_short_no_roll' else 'base')
            for method in METHODS for seed in SEEDS for arm in ('control', 'pca')]


def labels(mission):
    root = ROOT / f'data/ESA-Mission{mission}'
    return pd.read_csv(root / 'labels.csv').merge(pd.read_csv(root / 'anomaly_types.csv'),
                                                on='ID', validate='many_to_one')


def verify_raw():
    recorded = {r['path']: r['sha256'] for m in read(INTEGRITY)['missions']
                for r in m['extracted_files']}
    required = []
    for mission in (1, 2):
        base = f'data/ESA-Mission{mission}/'
        required += [base + x for x in ('labels.csv', 'anomaly_types.csv', 'channels.csv')]
        required += [base + f'channels/{c}.zip' for c in features('expanded', mission)]
    checked = {}
    for name in required:
        if name not in recorded or digest(ROOT / name) != recorded[name]:
            raise ValueError('Original input fingerprint mismatch: ' + name)
        checked[name] = recorded[name]
    return checked


def prepare_split(key):
    if 'assessment' in key:
        path=OUTPUT/'selection_complete.json'
        if not path.exists():
            raise ValueError('Assessment is locked until all source selections are frozen')
        records=read(path)['selections']
        if [r['job'] for r in records] != jobs():
            raise ValueError('Joint selection inventory is incomplete or changed')
    folder = OUTPUT / 'prepared' / key
    if verify_receipt(folder, 'complete.json'):
        return
    folder.mkdir(parents=True, exist_ok=True)
    mission, start, end = SPLITS[key]
    start, end = pd.Timestamp(start).value, pd.Timestamp(end).value
    times = np.arange(start, end, STEP, dtype=np.int64)
    names = features('expanded', mission)
    shape = (len(times), len(names))
    values = np.lib.format.open_memmap(folder/'values.npy.tmp', mode='w+', dtype=np.float32, shape=shape)
    bad = np.lib.format.open_memmap(folder/'excluded_columns.npy.tmp', mode='w+', dtype=bool, shape=shape)
    ann = labels(mission)
    train = key == 'm1_train'
    all_annotations = sampling.interval_mask(times, ann, STEP) if train else np.zeros(len(times), bool)
    rows = []
    for j, channel in enumerate(names):
        raw = pd.read_pickle(ROOT / f'data/ESA-Mission{mission}/channels/{channel}.zip').iloc[:, 0]
        rt = pd.DatetimeIndex(raw.index).as_unit('ns').asi8
        val, available, age, original = sampling.resample(rt, raw.to_numpy(), times, start, end)
        values[:, j] = val
        excluded = ~available
        if train:
            excluded |= sampling.interval_mask(original, ann[ann.Channel == channel])
        bad[:, j] = excluded
        rows.append(dict(channel=channel, available_rows=int(available.sum())))
        log(f'Prepared {key} {channel}')
        del raw, rt, val, available, age, original, excluded
        gc.collect()
    for a in (values, bad):
        a.flush()
    del a, values, bad
    for n in ('values', 'excluded_columns'):
        (folder/f'{n}.npy.tmp').replace(folder/f'{n}.npy')
    save_npy(folder/'times.npy', times)
    save_npy(folder/'all_annotations.npy', all_annotations)
    write_json(folder/'metadata.json', dict(key=key, mission=mission, bounds=SPLITS[key][1:],
               features=names, cadence_seconds=30, max_age_seconds=600, rows=len(times), availability=rows))
    receipt(folder, 'complete.json', ['values.npy','excluded_columns.npy','times.npy',
                                    'all_annotations.npy','metadata.json'])


def raw_split(key, panel):
    folder = OUTPUT / 'prepared' / key
    width = len(features(panel))
    x = np.load(folder/'values.npy', mmap_mode='r')[:, :width]
    excluded = np.load(folder/'all_annotations.npy')
    bad = np.load(folder/'excluded_columns.npy', mmap_mode='r')
    excluded |= bad[:, :width].any(axis=1)
    return x, excluded, np.load(folder/'times.npy')


def projection(panel):
    return FrozenSourcePCA.load(OUTPUT / 'projections' / f'{panel}.npz')


def prepare():
    if (OUTPUT/'frozen/protocol.json').exists():
        raise ValueError('Preparation is already frozen; do not refit')
    OUTPUT.mkdir(parents=True, exist_ok=True)
    seal(OUTPUT/'inputs.json', dict(raw=verify_raw(), mapping=mapping(),
                                  mapping_sha256=digest(MAPPING_FILE), integrity_sha256=digest(INTEGRITY)))
    for key in ('m1_train', 'm1_calibration'):
        prepare_split(key)
    dest = OUTPUT/'projections'; dest.mkdir(exist_ok=True)
    summaries = {}
    for panel in ('base', 'expanded'):
        path = dest/f'{panel}.npz'
        if not path.exists():
            x, excluded, times = raw_split('m1_train', panel)
            fitted = fit_source_pca(x, mission=1, features=features(panel),
                 target_features=features(panel,2), timestamps=times.astype('datetime64[ns]'), nominal=~excluded)
            fitted.save(path)
            del x, excluded, times, fitted
            gc.collect()
        fitted = projection(panel)
        _, excluded, _ = raw_split('m1_train', panel)
        summaries[panel] = dict(input_channels=len(fitted.source_features), components=len(fitted.components),
                 retained_variance=float(fitted.variance_ratio[:len(fitted.components)].sum()),
                 fit_rows=fitted.n_fit_rows, windows=len(nominal_starts(excluded)), sha256=digest(path))
        log(f'PCA {panel}: {summaries[panel]}')
    files = [str(p.relative_to(OUTPUT)) for p in (OUTPUT/'prepared').rglob('*') if p.is_file()]
    files += ['inputs.json', 'projections/base.npz', 'projections/expanded.npz']
    receipt(OUTPUT, 'preparation.json', sorted(files), projections=summaries, assessment_used=False)


class ProjectionOperator:
    """Float32 tensor projection used identically in training and inference."""
    def __init__(self, fitted, arm, device):
        self.arm = arm
        self.components = torch.tensor(fitted.components, dtype=torch.float32, device=device)
        self.center = torch.tensor(fitted.center, dtype=torch.float32, device=device)
        self.width = len(fitted.components) if arm == 'pca' else len(fitted.source_features)
        if arm not in ('control', 'pca'):
            raise ValueError('Unknown representation arm')

    def encode(self, physical):
        if self.arm == 'control':
            return physical
        z = physical.squeeze(-1) - self.center[None, :, None]
        return torch.einsum('kc,bct->bkt', self.components, z).unsqueeze(-1).contiguous()

    def decode(self, latent):
        if self.arm == 'control':
            return latent
        return (torch.einsum('kc,bkt->bct', self.components, latent.squeeze(-1))
                + self.center[None, :, None]).unsqueeze(-1)


def scaled_split(key, panel):
    x, excluded, times = raw_split(key, panel)
    p = projection(panel)
    mission = SPLITS[key][0]
    scaled = np.empty(x.shape, dtype=np.float32)
    for start in range(0, len(x), 25000):
        scaled[start:start+25000] = p.standardize(x[start:start+25000], mission=mission,
                                        features=features(panel,mission), impute_missing=True)
    return scaled, excluded, times


def training_loss(model, physical, op, masked, phase):
    latent = op.encode(physical)
    normal = reconstruction_error(model, latent, masked, phase)
    loss = normal.mean()
    if not masked:
        # Corrupt physical telemetry inputs BEFORE projecting into components.
        corrupt = make_training_anomaly(physical, mode='short_no_roll')
        abnormal = reconstruction_error(model, op.encode(corrupt), False, phase)
        loss = loss + config.PA_LAMBDA * torch.relu(
            config.PA_MARGIN-abnormal/(normal.mean().detach()+1e-8)).mean()
    return loss


@torch.no_grad()
def score(model, x, op, device):
    starts = sampling.scoring_starts(len(x))
    errors = np.empty((len(starts), x.shape[1]), np.float32)
    model.eval()
    for offset in range(0, len(starts), BATCH):
        physical = inputs_at(x, starts[offset:offset+BATCH], device).contiguous()
        reconstructed = op.decode(model(op.encode(physical)))
        errors[offset:offset+len(physical)] = (reconstructed-physical).square().mean(dim=(2,3)).cpu().numpy()
        if offset == 0 or (offset // BATCH + 1) % 500 == 0:
            log(f'Scoring {offset+len(physical)}/{len(starts)} windows')
    if not np.isfinite(errors).all():
        raise ValueError('Nonfinite original-coordinate reconstruction score')
    return engine.aggregate_max(errors, starts, len(x))


def choose_rule(values, times):
    evaluator = EventEvaluator(times, labels(1), ('Anomaly',))
    if not evaluator.by_id:
        raise ValueError('No source calibration anomaly IDs')
    grid = sweep_thresholds(values, evaluator=evaluator, threshold_values=np.percentile(values, QUANTILES),
                            merge_gaps=[0,16,64], min_durs=[1,8,32])
    return select_duration_capped(grid), grid


def train(job, folder, device='cuda'):
    folder.mkdir(parents=True, exist_ok=True)
    if verify_receipt(folder, 'trained.json'):
        return
    set_seed(job['seed'])
    x, excluded, _ = scaled_split('m1_train', job['panel'])
    starts = nominal_starts(excluded); del excluded
    val, _, times = scaled_split('m1_calibration', job['panel'])
    op = ProjectionOperator(projection(job['panel']), job['arm'], device)
    pretrain = job['method'] == 'pretrain_finetune'
    model = (MaskedAE(op.width) if pretrain else MultivariateAE(op.width)).to(device)
    opt, scheduler = make_optimizer(model, PRETRAIN_EPOCHS if pretrain else EPOCHS)
    identity = dict(job=job, projection_sha256=digest(OUTPUT/'projections'/f'{job["panel"]}.npz'),
                    protocol_sha256=digest(OUTPUT/'frozen/protocol.json'))
    epoch, batch, best, history, loss_sum, loss_count = 1, 0, None, [], 0., 0
    path = folder/'last.pt'
    if path.exists():
        saved = torch.load(path, map_location='cpu', weights_only=False)
        if saved['identity'] != identity:
            raise ValueError('Resume identity differs')
        epoch, batch = saved['epoch'], saved['batch']
        if pretrain and epoch > PRETRAIN_EPOCHS:
            model = MultivariateAE(op.width).to(device)
            opt, scheduler = make_optimizer(model, EPOCHS-PRETRAIN_EPOCHS)
        model.load_state_dict(saved['model']); opt.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler'])
        best, history = saved['best'], saved['history']
        loss_sum, loss_count = saved['loss_sum'], saved['loss_count']
        for row in history:
            for name, sha in row.get('candidate_files', {}).items():
                if digest(folder/name) != sha:
                    raise ValueError('Completed calibration artifact changed')
        restore_rng(saved['rng']); del saved
        log(f'Resumed {job["name"]} epoch {epoch} batch {batch}')

    def checkpoint(ep, ba):
        atomic_save(dict(identity=identity, epoch=ep, batch=ba, model=model.state_dict(),
             optimizer=opt.state_dict(), scheduler=scheduler.state_dict(), best=best, history=history,
             loss_sum=loss_sum, loss_count=loss_count, rng=capture_rng()), path)

    while epoch <= EPOCHS:
        masked = pretrain and epoch <= PRETRAIN_EPOCHS
        order = engine.epoch_order(starts, epoch, job['seed'])
        total = (len(order)+BATCH-1)//BATCH
        model.train()
        for b in range(batch, total):
            physical = inputs_at(x, order[b*BATCH:(b+1)*BATCH], device).contiguous()
            opt.zero_grad(set_to_none=True)
            loss = training_loss(model, physical, op, masked, (epoch-1+b)%4)
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite training loss')
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.GRAD_CLIP)
            if not torch.isfinite(norm):
                raise ValueError('Nonfinite training gradients')
            opt.step(); loss_sum += float(loss); loss_count += 1
            if b == 0 or (b+1)%100 == 0 or b+1 == total:
                checkpoint(epoch,b+1)
                log(f'{job["name"]} epoch {epoch}/{EPOCHS} batch {b+1}/{total} loss {float(loss):.6g}')
        scheduler.step()
        row = dict(epoch=epoch, loss=loss_sum/loss_count)
        if epoch % CAL_EVERY == 0 and not masked:
            values = score(model,val,op,device)
            rule, grid = choose_rule(values,times)
            stem = f'epoch_{epoch:02d}'
            atomic_save(dict(identity=identity, width=op.width, model_state_dict=model.state_dict()), folder/(stem+'.pt'))
            save_npy(folder/(stem+'_score.npy'),values)
            grid.to_csv(folder/(stem+'_grid.csv'),index=False)
            row.update(calibration_f05=rule['val_esa_f05'], candidate_files={
                name:digest(folder/name) for name in (stem+'.pt',stem+'_score.npy',stem+'_grid.csv')})
            if best is None or rule['val_esa_f05'] > best['rule']['val_esa_f05']:
                best = dict(epoch=epoch,rule=rule)
        history.append(row)
        if pretrain and epoch == PRETRAIN_EPOCHS:
            model = unmask(model,op.width,device)
            opt,scheduler = make_optimizer(model,EPOCHS-PRETRAIN_EPOCHS)
        epoch += 1; batch = 0; loss_sum = 0.; loss_count = 0
        checkpoint(epoch,0)
        pd.DataFrame(history).to_csv(folder/'history.csv',index=False)
    if best is None:
        raise ValueError('No source-selected checkpoint')
    stem = f'epoch_{best["epoch"]:02d}'
    for source,dest in ((stem+'.pt','model.pt'),(stem+'_score.npy','calibration_score.npy'),
                        (stem+'_grid.csv','calibration_candidates.csv')):
        shutil.copyfile(folder/source,folder/dest)
    write_json(folder/'frozen_rule.json',best)
    pd.DataFrame(history).to_csv(folder/'history.csv',index=False)
    receipt(folder,'trained.json',['model.pt','calibration_score.npy','calibration_candidates.csv',
                                  'frozen_rule.json','history.csv'],identity=identity)
    del x,val,model,opt,scheduler
    gc.collect(); torch.cuda.empty_cache()


def source_hashes():
    paths = list((ROOT/'esa_thesis').rglob('*.py')) + list((ROOT/'tests/thesis').glob('test_*.py'))
    paths += [PROTOCOL, SERVICE, ROOT/'requirements-thesis.txt', ROOT/'requirements-test.txt',
              ROOT/'scripts/research/run_pca_transfer.sh', ROOT/'scripts/research/verify_pca_preparation.py',
              ROOT/'scripts/research/preflight_pca_transfer.py']
    return {str(p.relative_to(ROOT)):digest(p) for p in sorted(paths)}


def runtime():
    # Explicit environment roots avoid the historical AdamW/sys.path vendor-metadata issue.
    packages = sorted((d.metadata.get('Name',''),d.version) for d in
                      importlib.metadata.distributions(path=site.getsitepackages()))
    return dict(python=platform.python_version(), executable=sys.executable,
        packages=packages, torch=str(torch.__version__), cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(0), capability=list(torch.cuda.get_device_capability(0)),
        numpy=np.__version__, pandas=pd.__version__, threads=torch.get_num_threads(),
        cudnn=torch.backends.cudnn.version(), benchmark=torch.backends.cudnn.benchmark,
        deterministic=torch.are_deterministic_algorithms_enabled(),
        cudnn_deterministic=torch.backends.cudnn.deterministic, cudnn_tf32=torch.backends.cudnn.allow_tf32,
        matmul_tf32=torch.backends.cuda.matmul.allow_tf32, precision=torch.get_float32_matmul_precision())


def freeze():
    if not verify_receipt(OUTPUT,'preparation.json'):
        raise ValueError('Missing prepared inputs')
    for name in ('preparation-verification.json','preflight.json'):
        result=read(OUTPUT/name)
        if not result['passed'] or result['preparation_sha256'] != digest(OUTPUT/'preparation.json'):
            raise ValueError('Missing matching independent verification: '+name)
    if read(OUTPUT/'preflight.json')['source_sha256'] != source_hashes():
        raise ValueError('Source changed after preflight')
    installed=Path.home()/'.config/systemd/user/esa-pca-transfer.service'
    if digest(installed) != digest(SERVICE):
        raise ValueError('Installed service does not match reviewed service')
    if verify_raw() != read(OUTPUT/'inputs.json')['raw']:
        raise ValueError('Input inventory changed')
    plan=dict(jobs=jobs(), source_sha256=source_hashes(), runtime=runtime(),
        preparation_sha256=digest(OUTPUT/'preparation.json'), inputs_sha256=digest(OUTPUT/'inputs.json'),
        checks={n:digest(OUTPUT/n) for n in ('preparation-verification.json','preflight.json')},
        installed_service=str(installed), service_sha256=digest(installed),
        settings={k:str(v) for k,v in vars(config).items() if k.isupper()})
    seal(OUTPUT/'frozen/protocol.json',plan)
    for name in plan['source_sha256']:
        dest=OUTPUT/'frozen/source'/name; dest.parent.mkdir(parents=True,exist_ok=True)
        if dest.exists() and digest(dest)!=plan['source_sha256'][name]:
            raise ValueError('Frozen source copy changed')
        if not dest.exists(): shutil.copyfile(ROOT/name,dest)


def check_frozen():
    plan=read(OUTPUT/'frozen/protocol.json')
    if json.loads(json.dumps(runtime())) != plan['runtime'] or source_hashes()!=plan['source_sha256']:
        raise ValueError('Source/runtime freeze mismatch')
    if digest(Path(plan['installed_service'])) != plan['service_sha256']:
        raise ValueError('Installed service changed')
    for name,key in (('preparation.json','preparation_sha256'),('inputs.json','inputs_sha256')):
        if digest(OUTPUT/name)!=plan[key]: raise ValueError('Frozen manifest changed')
    if not verify_receipt(OUTPUT,'preparation.json') or verify_raw()!=read(OUTPUT/'inputs.json')['raw']:
        raise ValueError('Frozen input contents changed')
    for name,sha in plan['checks'].items():
        if digest(OUTPUT/name)!=sha: raise ValueError('Independent verification changed')
    return plan


def joint_freeze(all_jobs):
    if all_jobs != jobs():
        raise ValueError('Joint selection requires the complete declared job list')
    records=[]
    for job in all_jobs:
        folder=OUTPUT/'runs'/job['name']
        if not verify_receipt(folder,'trained.json'):
            raise ValueError('Every source fit must finish before assessment')
        records.append(dict(job=job, trained_sha256=digest(folder/'trained.json'),
               model_sha256=digest(folder/'model.pt'), rule=read(folder/'frozen_rule.json')))
    seal(OUTPUT/'selection_complete.json',dict(selections=records, selection_mission=1))
    return records


def assess(record,key):
    job=record['job']; root=OUTPUT/'runs'/job['name']; folder=root/key; folder.mkdir(exist_ok=True)
    if verify_receipt(folder,'assessed.json'): return
    if digest(root/'model.pt')!=record['model_sha256']: raise ValueError('Selected model changed')
    x,excluded,times=scaled_split(key,job['panel']); mission=SPLITS[key][0]
    saved=torch.load(root/'model.pt',map_location='cpu',weights_only=False)
    model=MultivariateAE(saved['width']).to('cuda');model.load_state_dict(saved['model_state_dict'])
    op=ProjectionOperator(projection(job['panel']),job['arm'],'cuda')
    values=score(model,x,op,'cuda');rule=record['rule']['rule']
    prediction=postprocess(values>rule['threshold'],int(rule['merge_gap']),int(rule['min_dur']))
    save_npy(folder/'score.npy',values);save_npy(folder/'prediction.npy',prediction)
    years=pd.DatetimeIndex(times).year; ann=labels(mission); rows=[]; ids={}
    base=features('base',mission)[:8]
    for period,keep in [(str(y),years==y) for y in sorted(set(years))]+[('pooled',np.ones(len(times),bool))]:
        for definition,categories in [('anomaly_only',('Anomaly',)),('anomaly_and_rare',('Anomaly','Rare Event'))]:
            for scope in ('system_all_channels','fixed_base_channels'):
                local=ann.copy()
                if scope=='fixed_base_channels':local.loc[~local.Channel.isin(base),'Category']='Out-of-scope (neutral)'
                ev=EventEvaluator(times[keep],local,categories)
                rows.append(dict(**job,mission=mission,period=period,event_definition=definition,scope=scope,**ev.score(prediction[keep])))
                found=sorted(detection_ids(ev,prediction[keep]))
                ids[period+'/'+definition+'/'+scope]=dict(detected=found,missed=sorted(set(ev.by_id)-set(found)))
    pd.DataFrame(rows).to_csv(folder/'metrics.csv',index=False);write_json(folder/'event_ids.json',ids)
    write_json(folder/'coverage.json',dict(total_rows=len(x),unavailable_rows=int(excluded.sum()),
                  score_sources=features(job['panel'],mission),event_denominator_restricted_to_inputs=False))
    receipt(folder,'assessed.json',['score.npy','prediction.npy','metrics.csv','event_ids.json','coverage.json'])
    del model,x,op;gc.collect();torch.cuda.empty_cache()


def require_resources():
    available=next(int(r.split()[1])*1024 for r in Path('/proc/meminfo').read_text().splitlines() if r.startswith('MemAvailable:'))
    if available < 12*1024**3 or shutil.disk_usage(OUTPUT).free < 40*1024**3:
        raise ValueError('Insufficient RAM or disk for frozen study')
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 4*1024**3:
        raise ValueError('CUDA unavailable or insufficient free GPU memory')


def run():
    require_resources();check_frozen()
    all_jobs=jobs()
    for job in all_jobs:
        train(job,OUTPUT/'runs'/job['name'])
        check_frozen()
    records=joint_freeze(all_jobs)
    for key in ('m1_assessment','m2_assessment'):
        prepare_split(key)
        for record in records:
            assess(record,key)
    tables=[pd.read_csv(OUTPUT/'runs'/j['name']/k/'metrics.csv') for j in all_jobs for k in ('m1_assessment','m2_assessment')]
    combined=pd.concat(tables,ignore_index=True)
    if len(combined)!=864:raise ValueError('Unexpected assessment metric inventory')
    combined.to_csv(OUTPUT/'metrics.csv',index=False)
    receipt(OUTPUT,'computation_complete.json',['metrics.csv','selection_complete.json'],
            metric_rows=864,independently_verified=False)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','freeze','run']);args=parser.parse_args()
    torch.set_num_threads(2)
    OUTPUT.mkdir(parents=True,exist_ok=True)
    with (OUTPUT/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        {'prepare':prepare,'freeze':freeze,'run':run}[args.stage]()


if __name__=='__main__':main()
