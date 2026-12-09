"""Unverified kernels and unrelated CPU reports cannot grant native learner credit."""
import pytest

from .storage import write_json,read_json
from .decplm_jobs import read_training


@pytest.mark.parametrize('field',['parameter','exp_avg','exp_avg_sq','step'])
def test_saved_policy_and_optimizer_must_equal_actual_native_outputs(tmp_path,field):
    import numpy as np
    import torch
    from .decplm_native_learner_audit import verify_checkpoint
    parameter=torch.tensor([1.,2.]);state={'exp_avg':torch.tensor([.1,.2]),
        'exp_avg_sq':torch.tensor([.01,.02]),'step':torch.tensor(4.)}
    checkpoint={'model_state_dict':{'p':parameter},'optimizer_state_dict':{
        'param_groups':[{'params':[0]}],'state':{0:state}}}
    final=[x.numpy().copy() for x in (parameter,state['exp_avg'],state['exp_avg_sq'],state['step'])]
    path=tmp_path/'runner/model_latest.pt';path.parent.mkdir();torch.save(checkpoint,path)
    layout=[{'name':'p','shape':[2]}]
    assert verify_checkpoint(tmp_path,layout,final)['parameters_and_adam_state_exact']
    if field=='parameter':parameter.add_(1.)
    else:state[field].add_(1.)
    torch.save(checkpoint,path)
    with pytest.raises(ValueError,match='final actual native'):
        verify_checkpoint(tmp_path,layout,final)


@pytest.mark.parametrize('physics_profile',['nominal','mass-gains'])
def test_offline_reference_cannot_open_a_physical_training_world(tmp_path,monkeypatch,physics_profile):
    from . import decplm_train,decplm_rsl
    monkeypatch.setattr(decplm_train,'DATA',tmp_path)
    monkeypatch.setattr(decplm_train,'sources',lambda backend,profile='nominal':{})
    def forbidden(*args,**kwargs):raise AssertionError('Unverified learner opened physical simulation')
    monkeypatch.setattr(decplm_rsl,'OriginalRslVecEnv',forbidden)
    capture=tmp_path/'offline';capture.mkdir()
    write_json(capture/'reference.json',{'passed':True,'source_is_native_training':False})
    with pytest.raises(ValueError,match='actual original training'):
        decplm_train.run('unverified-learner',1,42,learner_backend='native-ttnn',native_learner_capture=capture,
                         physics_profile=physics_profile)
    report=read_json(tmp_path/'decplm/training/unverified-learner/status.json')
    assert report['state']=='failed' and not report['native_learner_execution_verified']


def test_cpu_or_mismatched_audits_cannot_grant_native_training_credit(tmp_path):
    report={'id':'actual','state':'finished','learner_backend':'torch-cpu','optimizer_updates':20}
    audit={'source_run':'actual','passed':True,'native_learner_execution_verified':True,'cases':[{}]*20}
    write_json(tmp_path/'status.json',report);write_json(tmp_path/'native-learner-audit.json',audit)
    assert not read_training(tmp_path)['native_learner_execution_verified']
    report['learner_backend']='native-ttnn';write_json(tmp_path/'status.json',report)
    audit['source_run']='other';write_json(tmp_path/'native-learner-audit.json',audit)
    assert not read_training(tmp_path)['native_learner_execution_verified']
    audit.update(source_run='actual',cases=[{}]*19);write_json(tmp_path/'native-learner-audit.json',audit)
    assert not read_training(tmp_path)['native_learner_execution_verified']
    from .jax_ppo import POLICY
    report.update(physics_backend='native-ttnn',physics_cpu_fallback=False,training_execution_verified=True)
    audit.update(cases=[{}]*20,policy=POLICY)
    write_json(tmp_path/'status.json',report);write_json(tmp_path/'native-learner-audit.json',audit)
    assert not read_training(tmp_path)['native_learner_execution_verified']
    import hashlib
    checkpoint=tmp_path/'runner/model_latest.pt';checkpoint.parent.mkdir();checkpoint.write_bytes(b'audited checkpoint')
    audit['checkpoint_mirror']={'passed':True,'parameters_and_adam_state_exact':True,
                               'sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest()}
    write_json(tmp_path/'native-learner-audit.json',audit)
    assert read_training(tmp_path)['native_learner_execution_verified']
    checkpoint.write_bytes(b'replaced after audit')
    assert not read_training(tmp_path)['native_learner_execution_verified']
