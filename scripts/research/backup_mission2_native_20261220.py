"""Essential native-study archive; verify downloaded archive and every member."""
import argparse
import hashlib
import json
import tarfile
from datetime import datetime, timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
RUN=ROOT/'results_longrun/mission2_native_20261218_v1'
TABLES=ROOT/'docs/research/tables/mission2-research-2026-12-18'
OUT=ROOT/'outputs/mission2-native-20261220'
DEST=Path('/home/k_faz/project-backups/mission2-native-20261218-v1/release-20261220')
URL='https://github.com/kamyarfaz/ESA-ADB/releases/tag/mission2-native-20261218-v1'

def digest(f):
    h=hashlib.sha256()
    for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
    return h.hexdigest()

def sha(p):
    with p.open('rb') as f:return digest(f)

def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['build','verify']);p.add_argument('--download',type=Path);args=p.parse_args()
    if args.mode=='build':
        for n,k in [('assessment-verification.json','passed'),('wandb-cloud-verification.json','verified'),('workbook-verification.json','passed'),('pdf-visual-verification.json','passed')]:
            assert json.loads((TABLES/n).read_text())[k],n
        files=set();excluded=[]
        for f in RUN.rglob('*'):
            if not f.is_file() or f.name=='worker.lock' or '__pycache__' in f.parts:continue
            if f.suffix=='.npy' and f.relative_to(RUN).parts[0] in ['prepared','assessment-prepared','prepared_attempt01_numerical_variance']:
                excluded.append(str(f.relative_to(ROOT)));continue
            files.add(f)
        files|={f for f in TABLES.rglob('*') if f.is_file()}
        files|={f for f in (ROOT/'docs/research').glob('*mission2*.md')}
        files|={f for f in (ROOT/'scripts/research').glob('*mission2*') if f.is_file()}
        files|={f for f in (ROOT/'esa_thesis').glob('mission2*.py')}
        files|={f for f in (ROOT/'tests/thesis').glob('test_mission2*.py')}
        files|={ROOT/n for n in ['AI_HANDOFF.md','AGENTS.md','MIGRATION.md','README.md','requirements-test.txt','ESA_thesis_results_full_and_historical.xlsx']}
        files|={f for f in OUT.iterdir() if f.is_file() and f.suffix in ['.xlsx','.pdf','.json','.png','.log']}
        files.add(OUT/'build/workbook.mjs')
        files|={f for f in (ROOT/'outputs/mission2-research-20261218/logs').rglob('*') if f.is_file()}
        for source in [Path('/home/k_faz/project-backups/run-logs/mission2-native-20261218.log'),Path('/home/k_faz/project-backups/run-logs/mission2-native-assessment-20261219.log'),Path('/home/k_faz/.config/systemd/user/esa-mission2-native.service'),Path('/home/k_faz/.config/systemd/user/esa-mission2-native-assessment.service')]:
            target=OUT/source.name
            if target.exists():assert target.read_bytes()==source.read_bytes()
            else:target.write_bytes(source.read_bytes())
            files.add(target)
        DEST.mkdir(parents=True,exist_ok=True)
        groups=[];current=[];size=0
        for f in sorted(files):
            assert not f.is_symlink()
            if current and size+f.stat().st_size>1400*1024**2:groups.append(current);current=[];size=0
            current.append(f);size+=f.stat().st_size
        if current:groups.append(current)
        assets=[];records=[]
        for i,paths in enumerate(groups,1):
            target=DEST/f'mission2-native-part-{i:02d}-20261220.tar.gz';assert not target.exists()
            with tarfile.open(target,'w:gz',compresslevel=1) as archive:
                for f in paths:
                    before=f.stat();h=sha(f);member=str(f.relative_to(ROOT));archive.add(f,arcname=member,recursive=False);after=f.stat()
                    assert (before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns),member
                    records.append(dict(archive=target.name,member=member,bytes=after.st_size,sha256=h))
            assert target.stat().st_size<2*1024**3
            assets.append(dict(name=target.name,bytes=target.stat().st_size,sha256=sha(target),members=len(paths)))
            print('Archived',target.name,len(paths),target.stat().st_size,flush=True)
        manifest=dict(created_at_utc=datetime.now(timezone.utc).isoformat(),assets=assets,members=records,
            scope='All native model components, samples, training scales, grids/selections, calibration and assessment scores, predictions, metrics/IDs, frozen source, audits/failures, logs, report and workbook.',
            exclusions='Raw telemetry and large prepared/failed-preparation .npy arrays are excluded. Their manifests/fingerprints and generating source are retained. Full arrays and migration artifacts remain locally preserved; no external-drive or migration destination verification is claimed.',excluded_prepared_arrays=excluded)
        (DEST/'artifact-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
        sums=assets+[dict(name='artifact-manifest.json',sha256=sha(DEST/'artifact-manifest.json'))]
        (DEST/'SHA256SUMS').write_text(''.join(f'{r["sha256"]}  {r["name"]}\n' for r in sums))
    else:
        assert args.download is not None
        assert sha(args.download/'artifact-manifest.json')==sha(DEST/'artifact-manifest.json')
        assert (args.download/'SHA256SUMS').read_bytes()==(DEST/'SHA256SUMS').read_bytes()
        manifest=json.loads((args.download/'artifact-manifest.json').read_text());checked=[]
        for asset in manifest['assets']:
            path=args.download/asset['name'];assert path.stat().st_size==asset['bytes'] and sha(path)==asset['sha256']
            expected={r['member']:r for r in manifest['members'] if r['archive']==asset['name']}
            with tarfile.open(path,'r:gz') as archive:
                members=archive.getmembers();assert len(members)==len(expected)==len({m.name for m in members})
                for member in members:
                    assert member.isfile() and member.name in expected
                    record=expected[member.name]
                    assert member.size==record['bytes'] and digest(archive.extractfile(member))==record['sha256'],member.name
            checked.append({**asset,'download_sha256_verified':True,'all_member_hashes_verified':True})
            print('Verified fresh download',asset['name'],len(expected),flush=True)
        (TABLES/'release-verification.json').write_text(json.dumps(dict(verified=True,
            checked_at_utc=datetime.now(timezone.utc).isoformat(),release_url=URL,download_directory=str(args.download),
            assets=checked,member_count=len(manifest['members']),manifest_sha256=sha(args.download/'artifact-manifest.json'),
            checksums_sha256=sha(args.download/'SHA256SUMS')),indent=2)+'\n')

if __name__=='__main__':main()
