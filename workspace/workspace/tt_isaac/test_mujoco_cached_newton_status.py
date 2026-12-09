from copy import deepcopy
import pytest
from .test_mujoco_fp64_crb_status import evidence,timing
from . import mujoco_cached_newton_status as target

@pytest.fixture
def affine(evidence,timing):
 for (folder,name),value in list(evidence.items()):
  if folder not in ('batch16-control-v4','batch16-control-timing-v1'):continue
  value=deepcopy(value);value['sources_sha256']={k.replace('_v4.py','_v11.py').replace('mujoco_batch16_control_timing.py','mujoco_batch16_control_cached_search_timing.py'):v for k,v in value['sources_sha256'].items()}
  if name=='native.json' and folder=='batch16-control-timing-v1':value['all_steps_bit_exact_to_audited_native']=value.pop('all_steps_bit_exact_to_v4')
  evidence[(folder.replace('control-v4','control-v11').replace('timing-v1','timing-v8'),name)]=value
 return evidence

def test_affine_accuracy_and_measured_npu_gain(affine):
 r=target.status('/unused',dict(measurement_verified=True,native_environment_steps_per_second=4.))
 assert r['control_verified'] and r['measurement_verified'] and r['npu_baseline_speed_ratio']==2. and not r['cpu_speedup_verified']

def test_unverified_new_trajectory_cannot_claim_measurement(affine):
 affine[('batch16-control-timing-v8','native.json')].pop('all_steps_bit_exact_to_audited_native')
 r=target.status('/unused',dict(measurement_verified=False));assert r['control_verified'] and not r['measurement_verified']

def test_old_producer_is_not_affine_proof(affine):
 affine[('batch16-control-v11','audit.json')]['sources_sha256']=affine[('batch16-control-v4','audit.json')]['sources_sha256']
 assert not target.status('/unused',dict(measurement_verified=False))['control_verified']
