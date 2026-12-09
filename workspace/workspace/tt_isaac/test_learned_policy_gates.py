"""A selected trained actor needs native inference and matching source transforms."""
import pytest

from .storage import write_json
from .decplm_dynamic_policy import training_checkpoint


def test_learned_checkpoint_requires_actual_training_and_matching_transforms(tmp_path):
    directory=tmp_path/'training/run';(directory/'runner').mkdir(parents=True)
    (directory/'runner/model_latest.pt').write_bytes(b'checkpoint path fixture')
    state={'id':'run','state':'finished','training_execution_verified':True,
           'physics_backend':'ovphysx-cpu-reference','physics_cpu_fallback':False,'learner_backend':'torch-cpu'}
    config={'empirical_normalization':False,'policy':{'activation':'ELU'}}
    write_json(directory/'status.json',state);write_json(directory/'runner-config.json',config)
    with pytest.raises(ValueError,match='native physical stepping'):training_checkpoint(tmp_path,'run')
    state['physics_backend']='native-ttnn';write_json(directory/'status.json',state)
    assert training_checkpoint(tmp_path,'run')[0]==directory/'runner/model_latest.pt'
    config['empirical_normalization']=True;write_json(directory/'runner-config.json',config)
    with pytest.raises(ValueError,match='normalization'):training_checkpoint(tmp_path,'run')
    config['empirical_normalization']=False;config['policy']['bound_scale']=1
    write_json(directory/'runner-config.json',config)
    with pytest.raises(ValueError,match='output transform'):training_checkpoint(tmp_path,'run')
    state['learner_backend']='native-ttnn';write_json(directory/'status.json',state)
    with pytest.raises(ValueError,match='independent connected learner audit'):training_checkpoint(tmp_path,'run')


def test_unverified_dynamic_policy_is_rejected_before_physical_world(tmp_path,monkeypatch):
    from . import decplm_learned_env,decplm_world
    monkeypatch.setattr(decplm_learned_env,'DATA',tmp_path)
    monkeypatch.setenv('TT_ISAAC_GRAPH_TRACE','1')
    def forbidden():raise AssertionError('Unverified learned actor opened a physical device')
    monkeypatch.setattr(decplm_world,'NpuWorld',forbidden)
    with pytest.raises(ValueError,match='independent reference checks'):
        decplm_learned_env.LearnedPolicyNpuEnv(policy_training_run='unverified')


def full_evaluation_evidence():
    selected={'training_run':'trained','checkpoint_sha256':'selected-checkpoint'}
    final={'id':'evaluated','state':'finished','requested_controls':750,'controls':750,
           'completed_physics_steps':3000,'physics_backend':'native-ttnn',
           'policy_backend':'native-ttnn','physics_cpu_fallback':False,'policy_override':selected,
           'learned_policy_runtime':{'policy_override':selected,'policy_backend':'native-ttnn',
                'upper_forward_calls':751,'physics_state_unchanged_during_attachment':True,
                'loaded_checkpoint_inference':{'passed':True}}}
    audit={'passed':True,'controls':750,'source_run':'evaluated','policy_override':selected,
           'task_success':False}
    return final,audit


@pytest.mark.parametrize('change',[
    {'state':'failed'},{'state':'terminated'},{'requested_controls':100},
    {'controls':100},{'completed_physics_steps':2999},
    {'physics_backend':'ovphysx-cpu-reference'},{'physics_cpu_fallback':True},
])
def test_audited_prefix_or_cpu_run_does_not_count_as_full_learned_evaluation(change):
    from .decplm_learned_policy_followthrough import verify_full_evaluation
    final,audit=full_evaluation_evidence();final.update(change)
    with pytest.raises(RuntimeError,match='750 controls'):
        verify_full_evaluation(final,audit,'trained')


def test_full_evaluation_keeps_execution_separate_from_task_success():
    from .decplm_learned_policy_followthrough import verify_full_evaluation
    final,audit=full_evaluation_evidence()
    verify_full_evaluation(final,audit,'trained')
    assert audit['task_success'] is False
    with pytest.raises(RuntimeError,match='selected-checkpoint'):
        verify_full_evaluation(final,audit,'other-training')
    final['learned_policy_runtime']['upper_forward_calls']=1
    with pytest.raises(RuntimeError,match='selected-checkpoint'):
        verify_full_evaluation(final,audit,'trained')
