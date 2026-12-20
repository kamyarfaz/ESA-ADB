"""Read-only prelaunch receipt; never authorizes, freezes, installs or runs fits."""
import argparse
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from esa_thesis import mission2_native_runner as runner
from esa_thesis.mission2_native_preparation import sha, write_json


def check(output):
    output=Path(output)
    if output.exists():raise FileExistsError('Retain previous readiness receipts')
    study=runner.OUTPUT
    prep=runner.checked_json(study/'prepared/preparation.json')
    audit_path=study/'preparation-verification.json'
    audit=json.loads(audit_path.read_text())
    assert audit['passed'] and audit['preparation_sha256']==sha(study/'prepared/preparation.json')
    assert audit['verifier_sha256']==sha(ROOT/'scripts/research/verify_mission2_native_preparation.py')
    assert len(audit['records'])==26 and len(audit['sampling_plans'])==52
    for path,digest in {**prep['raw'],**prep['source']}.items():assert sha(ROOT/path)==digest,path
    test_path=ROOT/'docs/research/tables/mission2-research-2026-12-18/implementation-test-receipt-20261218.json'
    tests=json.loads(test_path.read_text())
    assert tests['passed'] and tests['tests']==245
    assert sha(ROOT/tests['log'])==tests['log_sha256']
    for path,digest in tests['sources'].items():assert sha(ROOT/path)==digest,path
    env=dict(os.environ,DBUS_SESSION_BUS_ADDRESS=f'unix:path=/run/user/{os.getuid()}/bus')
    verify=subprocess.run(['systemd-analyze','--user','verify',str(runner.SERVICE)],env=env,
                          capture_output=True,text=True,check=True)
    services={}
    names=['esa-pca-transfer.service','esa-transfer-adaptation.service',
           'esa-cross-mission-study-v2.service','esa-mission2-native.service']
    for name in names:
        value=subprocess.check_output(['systemctl','--user','show',name,'-p','LoadState',
              '-p','ActiveState','-p','MainPID','-p','UnitFileState','-p','FragmentPath'],env=env,text=True)
        fields=dict(line.split('=',1) for line in value.splitlines() if '=' in line)
        assert fields['MainPID']=='0' and fields['ActiveState']=='inactive',name
        if name!='esa-mission2-native.service':assert fields['UnitFileState']=='disabled',name
        elif fields['FragmentPath']:
            assert sha(Path(fields['FragmentPath']))==sha(runner.SERVICE)
        services[name]=fields
    workers=[]
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit():continue
        try:
            if proc.stat().st_uid!=os.getuid():continue
            args=(proc/'cmdline').read_bytes().decode().strip('\0').split('\0')
        except (FileNotFoundError,PermissionError,ProcessLookupError):continue
        if not args or 'python' not in Path(args[0]).name:continue
        if '-m' in args:
            module=args[args.index('-m')+1]
            if module.startswith('esa_thesis.') and module!='esa_thesis.mission2_native_preparation':
                workers.append(dict(pid=int(proc.name),module=module))
    assert not workers,f'Existing thesis worker(s): {workers}'
    mem={line.split(':',1)[0]:int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines()}
    disk=shutil.disk_usage(ROOT)
    assert mem['MemAvailable']>=14*1024**3,'Need 12GiB service limit plus 2GiB available headroom'
    assert disk.free>=30*1024**3,'Insufficient working disk space'
    assert not (study/'freeze.json').exists(),'This is the pre-freeze readiness stage'
    assert not list((study/'runs').glob('*/complete.json')),'Unexpected completed study fits'
    source={p:sha(ROOT/p) for p in runner.SOURCE_FILES}
    source[str(Path(__file__).relative_to(ROOT))]=sha(__file__)
    receipt=dict(time=datetime.now(timezone.utc).isoformat(),ready_for_authorization=True,
        status='awaiting_current_machine_authorization_not_frozen_not_launched',
        collections=14,group_components=112,completed_fits=0,completed_selections=0,
        assessment_accessed=False,destination_copy_verified=False,
        current_machine_new_study_authorization_present=(study/'authorization.json').exists(),
        source=source,runtime=runner.runtime(),jobs=runner.jobs(),
        preparation_sha256=sha(study/'prepared/preparation.json'),
        preparation_audit_sha256=sha(audit_path),tests_sha256=sha(test_path),
        raw_files_checked=len(prep['raw']),prepared_files_checked=len(prep['files']),
        sampling_plans_checked=len(audit['sampling_plans']),services=services,
        service_verification=dict(returncode=verify.returncode,output=verify.stdout+verify.stderr),
        resource_snapshot=dict(available_ram_bytes=mem['MemAvailable'],free_swap_bytes=mem['SwapFree'],
                               free_disk_bytes=disk.free,cpu_count=os.cpu_count(),gpu_required=False),
        preparation_failure_receipt_sha256=sha(study/'preparation-failure01.json'))
    output.parent.mkdir(parents=True,exist_ok=True)
    write_json(output,receipt)
    print(json.dumps({k:receipt[k] for k in ('status','completed_fits','raw_files_checked',
                                           'prepared_files_checked','sampling_plans_checked','resource_snapshot')},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    check(parser.parse_args().output)
