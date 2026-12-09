import copy
from pathlib import Path
import pytest
from tt_isaac.storage import ROOT
from tt_isaac import mujoco_sfpu_status as module
BASE=ROOT/'outputs/tt_isaac/source_nominal/decplm/mujoco-adaptive'


def test_failures_remain_distinct_from_search_only_success():
    s=module.status(BASE)
    assert s['reduction_verified'] and s['reduction_cases']==8 and s['world_comparison_verified']
    assert [v['trajectory_verified'] for v in s['variants']]==[False,False,True]
    assert [len(v['failures']) for v in s['variants']]==[1,2,0]
    assert not s['cpu_speedup_verified'] and not s['complete_batched_physics_verified']


@pytest.mark.parametrize('change',['source','bounds','promote','failures','cases','speedup','scope'])
def test_inconsistent_world_evidence_rejected(monkeypatch,change):
    original=module.read_json
    def altered(path,*args):
        a=copy.deepcopy(original(path,*args))
        if Path(path)==BASE/'sfpu-reduce-v1/world-audit.json':
            if change=='source':a['sources_sha256'][str(BASE/'batch-world-v1/sfpu.json')]='bad'
            if change=='bounds':a['qvel_bound']=.002
            if change=='promote':a['variants'][0]['trajectory_verified']=True
            if change=='failures':a['variants'][0]['failures']=[]
            if change=='cases':a['variants'][2]['environments']=4
            if change=='speedup':a['cpu_speedup_verified']=True
            if change=='scope':a['complete_batched_physics_verified']=True
        return a
    monkeypatch.setattr(module,'read_json',altered)
    assert not module.status(BASE)['world_comparison_verified']
