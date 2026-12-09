from copy import deepcopy
import pytest
from .test_mujoco_fp64_crb_status import evidence,timing
from . import mujoco_sparse_newton_status as target

@pytest.fixture
def sparse(evidence,timing):
 for (folder,name),value in list(evidence.items()):
  if folder not in ('batch16-control-v4','batch16-control-timing-v1'):continue
  value=deepcopy(value);value['sources_sha256']={k.replace('_v4.py','_v6.py').replace('mujoco_batch16_control_timing.py','mujoco_batch16_control_sparse_search_timing.py'):v for k,v in value['sources_sha256'].items()}
  evidence[(folder.replace('control-v4','control-v6').replace('timing-v1','timing-v3'),name)]=value
 return evidence

def test_npu_improvement_does_not_claim_cpu_gain(sparse):
 r=target.status('/unused',dict(measurement_verified=True,native_environment_steps_per_second=4.))
 assert r['control_verified'] and r['measurement_verified'] and r['npu_baseline_speed_ratio']==2.
 assert not r['cpu_speedup_verified'] and not r['mixed_fallback_verified']

def test_no_unmeasured_baseline_ratio(sparse):
 r=target.status('/unused',dict(measurement_verified=False));assert r['measurement_verified'] and r['npu_baseline_speed_ratio'] is None

def test_baseline_proof_cannot_validate_candidate(sparse):
 sparse[('batch16-control-v6','audit.json')]['sources_sha256']=deepcopy(sparse[('batch16-control-v4','audit.json')]['sources_sha256'])
 r=target.status('/unused',dict(measurement_verified=True,native_environment_steps_per_second=4.));assert not r['control_verified'] and not r['measurement_verified'] and r['npu_baseline_speed_ratio'] is None
