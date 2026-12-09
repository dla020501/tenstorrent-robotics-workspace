from tt_isaac.storage import ROOT
from tt_isaac import mujoco_acceleration_split_status as module


def test_explicit_evidence_directory_independent_of_default_data_root():
    folder=ROOT/'outputs/tt_isaac/source_nominal/decplm/mujoco-adaptive/acceleration-split-v1'
    s=module.status(folder)
    assert s['native_verified'] and s['mass_cases']==33 and s['force_cases']==12
    assert len(s['failed_attempts'])==2
    assert not s['connected_physics_verified'] and not s['speedup_verified']


def test_missing_mass_evidence_blocks_component_credit(monkeypatch):
    original=module.read_json
    def read(path,*args):
        if str(path).endswith('mass-solve-v1/audit.json'):return {}
        return original(path,*args)
    monkeypatch.setattr(module,'read_json',read)
    s=module.status(ROOT/'outputs/tt_isaac/source_nominal/decplm/mujoco-adaptive/acceleration-split-v1')
    assert not s['native_verified'] and s['mass_cases']==0
