"""Archive completed PCA study and verify fresh-download outer/member hashes."""
import argparse
import hashlib
import json
import tarfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / 'results_longrun/pca_transfer_20261205_v1'
TABLES = ROOT / 'docs/research/tables/pca-transfer-2026-12-05'
OUT = ROOT / 'outputs/pca-transfer-20261212'
DEST = Path('/home/k_faz/project-backups/pca-transfer-20261205-v1/release-20261212')
URL = 'https://github.com/kamyarfaz/ESA-ADB/releases/tag/pca-transfer-20261205-v1'


def digest(stream):
    h = hashlib.sha256()
    for b in iter(lambda: stream.read(8 * 1024**2), b''):
        h.update(b)
    return h.hexdigest()


def sha(path):
    with path.open('rb') as f:
        return digest(f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['build', 'verify'])
    parser.add_argument('--download', type=Path)
    args = parser.parse_args()
    if args.mode == 'build':
        for n, flag in [('assessment-results-20261212.json', 'passed'),
                        ('wandb-cloud-verification.json', 'verified'), ('workbook-verification.json', 'passed')]:
            assert json.loads((TABLES / n).read_text())[flag]
        files = {p for p in RUN.rglob('*') if p.is_file() and p.name != 'worker.lock'}
        files |= {p for p in TABLES.rglob('*') if p.is_file()}
        files |= {p for p in (ROOT / 'scripts/research').glob('*pca*.py')}
        files |= {p for p in (ROOT / 'docs/research').glob('*pca*.md')}
        files |= {ROOT / n for n in ('AI_HANDOFF.md', 'AGENTS.md', 'MIGRATION.md', 'README.md', 'requirements-test.txt')}
        files |= {p for p in OUT.glob('*') if p.is_file() and p.suffix in ['.xlsx', '.json', '.png']}
        files |= {OUT / 'build/workbook.mjs'}
        # Snapshot the external service and training log into the output package.
        for source, name in [(Path('/home/k_faz/.config/systemd/user/esa-pca-transfer.service'), 'esa-pca-transfer.service'),
                             (Path('/home/k_faz/project-backups/run-logs/pca-transfer-20261205.log'), 'training-complete.log')]:
            target = OUT / name
            if target.exists():
                assert target.read_bytes() == source.read_bytes()
            else:
                target.write_bytes(source.read_bytes())
            files.add(target)
        DEST.mkdir(parents=True, exist_ok=True)
        groups = []; current = []; size = 0
        for p in sorted(files):
            assert p.is_file() and not p.is_symlink(), str(p)
            if current and size + p.stat().st_size > 1500 * 1024**2:
                groups.append(current); current = []; size = 0
            current.append(p); size += p.stat().st_size
        if current:
            groups.append(current)
        assets = []; records = []
        for i, paths in enumerate(groups, 1):
            target = DEST / f'pca-transfer-part-{i:02d}-20261212.tar.gz'
            assert not target.exists()
            with tarfile.open(target, 'w:gz', compresslevel=1) as archive:
                for p in paths:
                    before = p.stat(); value = sha(p); member = str(p.relative_to(ROOT))
                    archive.add(p, arcname=member, recursive=False)
                    after = p.stat()
                    assert (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns), member
                    records.append(dict(archive=target.name, member=member, bytes=after.st_size, sha256=value))
            assert target.stat().st_size < 2 * 1024**3
            assets.append(dict(name=target.name, bytes=target.stat().st_size, sha256=sha(target), members=len(paths)))
            print('Archived', target.name, len(paths), target.stat().st_size, flush=True)
        manifest = dict(created_at_utc=datetime.now(timezone.utc).isoformat(), assets=assets, members=records,
                        scope='Complete PCA run including prepared arrays, source snapshot, all checkpoints, grids/scores/predictions/IDs/projections and verification; compact results, report, workbook, service and training log.',
                        exclusions='Raw telemetry archives and unrelated experiments are omitted. No destination migration verification is claimed.')
        (DEST / 'artifact-manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
        sums = assets + [dict(name='artifact-manifest.json', sha256=sha(DEST / 'artifact-manifest.json'))]
        (DEST / 'SHA256SUMS').write_text(''.join(f'{r["sha256"]}  {r["name"]}\n' for r in sums))
    else:
        assert args.download is not None
        assert sha(args.download / 'artifact-manifest.json') == sha(DEST / 'artifact-manifest.json')
        assert (args.download / 'SHA256SUMS').read_bytes() == (DEST / 'SHA256SUMS').read_bytes()
        manifest = json.loads((args.download / 'artifact-manifest.json').read_text()); checked = []
        for asset in manifest['assets']:
            path = args.download / asset['name']
            assert path.stat().st_size == asset['bytes'] and sha(path) == asset['sha256']
            expected = {r['member']: r for r in manifest['members'] if r['archive'] == asset['name']}
            with tarfile.open(path, 'r:gz') as archive:
                members = archive.getmembers(); assert len(members) == len(expected)
                assert len({m.name for m in members}) == len(members)
                for member in members:
                    assert member.isfile() and member.name in expected
                    record = expected[member.name]
                    assert member.size == record['bytes'] and digest(archive.extractfile(member)) == record['sha256'], member.name
            checked.append({**asset, 'download_sha256_verified': True, 'all_member_hashes_verified': True})
            print('Verified fresh download', asset['name'], len(expected), flush=True)
        receipt = dict(verified=True, checked_at_utc=datetime.now(timezone.utc).isoformat(), release_url=URL,
                       download_directory=str(args.download), assets=checked, member_count=len(manifest['members']),
                       manifest_sha256=sha(args.download / 'artifact-manifest.json'), checksums_sha256=sha(args.download / 'SHA256SUMS'))
        (TABLES / 'release-verification.json').write_text(json.dumps(receipt, indent=2) + '\n')


if __name__ == '__main__':
    main()
