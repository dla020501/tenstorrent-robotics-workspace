"""Keep isolated SFPU speed measurements separate from C trajectory acceptance."""
from pathlib import Path
from .storage import ROOT,read_json
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed


def status(root):
    root=Path(root);folder=root/'sfpu-reduce-v1';micro=read_json(folder/'audit.json',{});world=read_json(folder/'world-audit.json',{})
    def valid(a,script):
        p=ROOT/'tt_isaac'/script
        return bool(a.get('passed') and a.get('sources_sha256',{}).get(str(p))==digest(p) and closed(a.get('sources_sha256')))
    micro_ok=valid(micro,'mujoco_sfpu_reduce_audit.py');world_ok=valid(world,'mujoco_sfpu_world_comparison.py')
    if micro_ok:
        try:
            assert len(micro['records'])==8 and all(r['maximum_scaled_error']<=1e-6 and r['original_median_seconds']>0 and r['candidate_median_seconds']>0 for r in micro['records'])
        except (AssertionError,KeyError,TypeError,ValueError):micro_ok=False
    if world_ok:
        try:
            assert world['qpos_bound']==1e-4 and world['qvel_bound']==1e-3 and world['cpu_speedup_verified'] is False and world['complete_batched_physics_verified'] is False
            assert [v['name'] for v in world['variants']]==['sfpu','sfpu_linear','sfpu_search']
            for v in world['variants']:
                assert v['steps']==64 and v['environments']==256
                accepted=v['maximum_qpos_error']<1e-4 and v['maximum_qvel_error']<1e-3
                assert v['trajectory_verified']==accepted and (not v['failures'])==accepted
                assert all(0<=r['step']<64 and 0<=r['environment']<4 and (r['qpos']>=1e-4 or r['qvel']>=1e-3) for r in v['failures'])
        except (AssertionError,KeyError,TypeError,ValueError):world_ok=False
    return dict(reduction_verified=micro_ok,reduction_cases=8 if micro_ok else 0,isolated_reductions=micro.get('records') if micro_ok else [],world_comparison_verified=world_ok,variants=world.get('variants') if world_ok else [],cpu_speedup_verified=False,complete_batched_physics_verified=False,scope='Isolated reduction timing does not certify physical accuracy or whole-world acceleration; unchanged C trajectory bounds decide each variant')
