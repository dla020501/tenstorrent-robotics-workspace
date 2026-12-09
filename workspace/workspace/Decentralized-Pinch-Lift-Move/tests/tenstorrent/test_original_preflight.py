"""다른 환경/가중치를 원본 실행 준비 완료로 표시하지 않는지 검사한다."""
import hashlib
from decplm_mujoco.experiments import preflight_isaaclab as p


def valid_facts():
    return {'python':[3,10,19],'versions':{'isaacsim':'4.5.0','torch':'2.5.1+cu121'},
        'module_origins':{'isaacsim':'/sim/__init__.py'},'cuda_build':'12.1',
        'isaaclab_commit':p.ISAACLAB_COMMIT,'isaaclab_loaded_from_requested_root':True,
        'rsl_reference_files':{name:{'passed':True} for name in p.RSL_HASHES},
        'public_head':p.PUBLIC_COMMIT,'original_source_changes':[],'drail_loaded_from_requested_root':True,
        'assets':[{'passed':True}]*3,'cuda_available':True,'nvidia_device_nodes':['/dev/nvidia0']}


def test_preflight_rejects_missing_gpu_even_when_software_matches():
    facts=valid_facts();assert all(c['passed'] for c in p.assess(facts))
    facts.update(cuda_available=False,nvidia_device_nodes=[])
    assert not next(c['passed'] for c in p.assess(facts) if c['id']=='nvidia_cuda_access')


def test_preflight_rejects_a_correct_checkout_with_a_different_loaded_module():
    facts=valid_facts();facts['isaaclab_loaded_from_requested_root']=False
    assert not next(c['passed'] for c in p.assess(facts) if c['id']=='isaaclab_pin')
    facts=valid_facts();facts['original_source_changes']=['drail_extensions/mdp/rewards.py']
    assert not next(c['passed'] for c in p.assess(facts) if c['id']=='public_reference_sources')


def test_asset_identity_rejects_lfs_pointer_and_tampering(tmp_path,monkeypatch):
    data=b'actual checkpoint bytes';digest=hashlib.sha256(data).hexdigest()
    pointer=f'version https://git-lfs.github.com/spec/v1\noid sha256:{digest}\nsize {len(data)}\n'.encode()
    monkeypatch.setattr(p,'git',lambda root,*args:pointer)
    path=tmp_path/'model.pt';path.write_bytes(pointer);assert not p.asset_identity(tmp_path,'model.pt')['passed']
    path.write_bytes(data);assert p.asset_identity(tmp_path,'model.pt')['passed']
    path.write_bytes(data+b'changed');assert not p.asset_identity(tmp_path,'model.pt')['passed']


def test_missing_evidence_is_not_a_vacuous_pass():
    facts=valid_facts();facts.update(rsl_reference_files={},assets=[])
    rows={r['id']:r['passed'] for r in p.assess(facts)}
    assert not rows['rsl_rl_v2_3_0'] and not rows['public_assets']


def test_equivalent_release_padding_is_accepted_but_other_releases_are_rejected():
    assert p.same_release('4.5.0.0','4.5.0') and p.same_release('2.5.1+cu121','2.5.1')
    assert not p.same_release('4.5.1','4.5.0') and not p.same_release('4.5.0rc1','4.5.0')
