"""Accurate sparse FP64 path, with implementation gains distinct from CPU gains."""
from pathlib import Path
from .storage import ROOT,read_json
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed
from .mujoco_fp64_crb_status import evaluate

def status(root,baseline):
 root=Path(root);result=evaluate(root,'v8','v5','mujoco_batch16_control_affine_search_timing.py',handoff_key='all_steps_bit_exact_to_audited_native')
 f=read_json(root/'batch16-affine-fallback-v1/audit.json',{});p=ROOT/'tt_isaac/mujoco_batch16_affine_fallback_audit.py'
 mixed=bool(f.get('passed') and f.get('sources_sha256',{}).get(str(p))==digest(p) and closed(f.get('sources_sha256')) and f.get('scenarios')==22 and f.get('environments')==352 and f.get('individual_fallback_lanes')==16 and f.get('overflow_contacts')==[65,80] and f.get('unaffected_lanes_bit_exact') and f.get('recovery_bit_exact') and f.get('physics_cpu_fallback') is False)
 improved=result['measurement_verified'] and baseline.get('measurement_verified')
 result.update(mixed_fallback_verified=mixed,npu_baseline_speed_ratio=result['native_environment_steps_per_second']/baseline['native_environment_steps_per_second'] if improved else None,scope='Affine FP64 search with reused directional products; controlled/reset64x16 accuracy and matched throughput. NPU implementation improvement is separate from CPU speedup; policy task success remains unverified.')
 return result
