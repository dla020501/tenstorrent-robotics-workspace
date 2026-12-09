"""Concurrent shorter audits cannot regress progress or hide a longer failure."""
from pathlib import Path
import pytest
from .storage import ROOT,read_json,write_json
from .decplm_parameter_world import digest
from .mujoco_box_prefix_observer import latest


@pytest.fixture
def audits(tmp_path):
    folder=tmp_path/'run';folder.mkdir();write_json(folder/'task-contract.json',{'backend':'fixture'})
    def add(count,passed=True):
        p=folder/'prefix-audits'/f'controls-{count:05d}';p.mkdir(parents=True)
        paths=[folder/f'policy-{i:05d}.npz' for i in range(1,count+1)]
        paths += [folder/'physics'/f'step-{i:05d}.npz' for i in range(1,count*4+1)]
        for file in paths:
            file.parent.mkdir(exist_ok=True)
            if not file.exists():file.write_bytes(file.name.encode())
        write_json(p/'manifest.json',{str(v.relative_to(folder)):digest(v) for v in paths});(p/'comparison.npz').write_bytes(b'independent comparison')
        r=dict(state='checked',passed=passed,controls=count,prefix_only=True,prefix_directory=str(p.relative_to(folder)),
            auditor_sha256=digest(ROOT/'tt_isaac/mujoco_box_task_prefix.py'),contract_sha256=digest(folder/'task-contract.json'),
            manifest_sha256=digest(p/'manifest.json'),comparison_sha256=digest(p/'comparison.npz'))
        write_json(p/'audit.json',r);return r,p
    return folder,add


def test_late_shorter_alias_does_not_regress_completed_prefix(audits):
    folder,add=audits;short,_=add(1);long,_=add(2)
    write_json(folder/'mujoco-prefix-audit.json',short)
    assert latest(folder,2)==long
    assert latest(folder,1)==short


def test_longer_failed_prefix_is_never_hidden_by_a_shorter_pass(audits):
    folder,add=audits;short,_=add(1);failed,_=add(2,False)
    write_json(folder/'mujoco-prefix-audit.json',short)
    assert latest(folder,2)==failed and latest(folder,2)['passed'] is False


@pytest.mark.parametrize('change',['raw','comparison','source','manifest','incomplete'])
def test_unclosed_or_incomplete_audit_never_advances_verified_progress(audits,change):
    folder,add=audits;short,_=add(1);long,path=add(2)
    if change=='raw':(folder/'policy-00002.npz').write_bytes(b'changed')
    if change=='comparison':(path/'comparison.npz').write_bytes(b'changed')
    if change in ('source','incomplete'):
        r=read_json(path/'audit.json')
        if change=='source':r['auditor_sha256']='changed'
        if change=='incomplete':r['state']='running'
        write_json(path/'audit.json',r)
    if change=='manifest':
        r=read_json(path/'manifest.json');r.pop('policy-00002.npz');write_json(path/'manifest.json',r)
        long['manifest_sha256']=digest(path/'manifest.json');write_json(path/'audit.json',long)
    assert latest(folder,2)==short
