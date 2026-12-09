"""정책 개선 대조가 가중치·backend·실행 코드의 차이를 섞지 않도록 검사한다."""
import json
import pytest
from decplm_mujoco.experiments.compare_evaluation_backends import paired_comparison


def batch(path,checkpoint='original',**overrides):
    path.mkdir();record={'id':path.name,'status':'completed','requested_episodes':2,'completed_episodes':2,
        'checkpoint_sha256':checkpoint,'scene_sha256':'scene','locomotion_checkpoint_sha256':'low',
        'high_noise':'released_finetune','pose_mode':'continuous','seed_start':42000,'episode_seconds':14,
        'domain_randomization':True,'initial_jitter':True,'collision_monitor_enabled':True,'simulation_device':'cpu',
        'backend':'cpu','runtime_versions':{'torch':'same'},'source_sha256':{'env.py':'same'},'summary':{}}
    record.update(overrides);(path/'batch.json').write_text(json.dumps(record))
    for i in range(2):
        p=path/f'episode-{i:05d}';p.mkdir();(p/'result.json').write_text(json.dumps({'seed':42000+i,'tracking':{
            'linear_vector_rmse_m_s':.2+i*.01,'linear_component_rmse_m_s':.1,'angular_rmse_rad_s':.2,
            'height_mae_m':.1,'height_rmse_m':.12}}))
    return path


def test_backend_comparison_rejects_different_policy_but_explicit_policy_comparison_accepts_it(tmp_path):
    a=batch(tmp_path/'original');b=batch(tmp_path/'trained',checkpoint='trained')
    with pytest.raises(RuntimeError,match='checkpoint_sha256'):paired_comparison(a,b)
    row=paired_comparison(a,b,bootstrap_samples=20,comparison_kind='policy')
    assert row['reference_checkpoint_sha256']!=row['candidate_checkpoint_sha256']
    assert row['metrics']['linear_vector_rmse_m_s']['candidate_minus_reference_mean']==0.
    assert not row['paper_reproduced']


@pytest.mark.parametrize('change',[{'backend':'ttnn'},{'runtime_versions':{'torch':'changed'}},{'source_sha256':{'env.py':'changed'}}])
def test_policy_comparison_rejects_other_execution_changes(tmp_path,change):
    a=batch(tmp_path/'original');b=batch(tmp_path/'trained',checkpoint='trained',**change)
    with pytest.raises(RuntimeError,match='평가 조건 불일치'):paired_comparison(a,b,comparison_kind='policy')
