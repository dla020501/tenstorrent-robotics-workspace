"""Verified mixed-path component routing is not a complete batched simulator."""
from pathlib import Path
from .storage import ROOT,read_json
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed,live


def status(root):
    folder=Path(root)/'batch-fallback-v1';a=read_json(folder/'audit.json',{});n=read_json(folder/'native-v3.json',{})
    p=ROOT/'tt_isaac/mujoco_batch_fallback_audit.py'
    expected=[('normal',[0,0,0,0]),('forced-one',[0,1,0,0]),('forced-two',[1,0,0,1]),('forced-all',[1,1,1,1]),('overflow-65',[0,1,0,0]),('overflow-80',[0,0,1,0])]
    verified=bool(a.get('passed') and closed(a.get('sources_sha256')) and a.get('sources_sha256',{}).get(str(p))==digest(p) and a.get('environments')==24 and a.get('original_fixture_environments')==22 and a.get('synthetic_overflow_environments')==2 and a.get('full_solves')==9 and a.get('unaffected_lane_checks')==11 and a.get('actual_overflow_counts')==[65,80] and a.get('original_fixture_c_budget_preserved') and [(r.get('name'),r.get('full_mask')) for r in a.get('scenarios',[])]==expected and all(r.get('passed') for r in a['scenarios']))
    return dict(full_fallback_verified=verified,environments=24 if verified else 0,original_fixture_environments=22 if verified else 0,synthetic_overflow_environments=2 if verified else 0,unaffected_lane_checks=11 if verified else 0,actual_overflow_counts=[65,80] if verified else [],state='checked' if verified else n.get('state','pending'),live=live(n,'tt_isaac.mujoco_batch_fallback_native_v3'),error=n.get('error'),failed_attempts=[dict(file=k,error=read_json(folder/k,{}).get('error')) for k in ('native.json','native-v2.json') if read_json(folder/k,{}).get('state')=='failed'],physics_cpu_fallback=False,complete_batched_physics_verified=False,cpu_speedup_verified=False,scope='Mixed compact/full constraint solver on original fixtures plus synthetic finite overflow equations; continuous full-scene collision/dynamics/integration and throughput remain unverified')
