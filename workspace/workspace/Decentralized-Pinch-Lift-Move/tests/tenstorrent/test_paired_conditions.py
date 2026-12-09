"""같은 seed 표기만으로 서로 다른 실제 평가 조건을 통과시키지 않는다."""
import json
import numpy as np
from decplm_mujoco.experiments.audit_paired_conditions import compare_episode


def episode(path,noise=0.,readback=True):
    path.mkdir()
    (path/'result.json').write_text(json.dumps({'seed':42,'backend':'cpu','observation_profile':{'profile':'released_finetune'}}))
    (path/'randomization.json').write_text(json.dumps({'property_checks':[{'kind':1,'attribute':'mass','requested':{'robot':[1.,2.]},'passed':readback,'max_abs_readback_error':0. if readback else .2}],'external_force_events':[]}))
    x=np.zeros((2,1,2,52),dtype=np.float32);x[...,33:37]=noise
    np.savez(path/'policy_io.npz',actor_inputs=x)
    (path/'measurements.json').write_text(json.dumps([{'time':.02,'command':[0.,0.,0.,.2]},{'time':.04,'command':[0.,0.,0.,.2]}]))
    return path


def test_actual_noise_mismatch_is_detected_despite_same_seed(tmp_path):
    a=episode(tmp_path/'reference');b=episode(tmp_path/'different',noise=.5)
    row=compare_episode(a,b)
    assert row['seed']==42 and row['requested_properties_max_difference']==0.
    assert row['quaternion_abs_noise_max_difference']==.5 and not row['passed']


def test_requested_properties_alone_cannot_hide_native_readback_failure(tmp_path):
    a=episode(tmp_path/'reference');b=episode(tmp_path/'bad-readback',readback=False)
    assert compare_episode(a,a)['passed']
    row=compare_episode(a,b)
    assert row['requested_properties_max_difference']==0. and not row['each_native_readback_passed']
    assert not row['passed']
