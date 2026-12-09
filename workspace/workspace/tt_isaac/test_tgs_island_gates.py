"""Incomplete or changed coupled physics cannot enter continuous native execution."""
import pytest

from .decplm_parameter_world import digest
from .storage import write_json
from . import decplm_tgs_island_reference as reference


def test_missing_full_scene_coupled_proof_rejects(tmp_path):
    with pytest.raises(ValueError, match='complete original-scene coupled TGS'):
        reference.checked_reference(tmp_path)


@pytest.mark.parametrize('change', ['source', 'header', 'fixture'])
def test_changed_coupled_physics_evidence_rejects(tmp_path, change):
    source=tmp_path/'source.py';source.write_text('verified coupled impulse implementation')
    header=tmp_path/'header.h';header.write_text('pinned source helper')
    fixture=tmp_path/'frame.npz';fixture.write_bytes(b'actual full-scene physical state')
    proof=dict(passed=True,scene_cases=[{}]*8,full_scene_dofs=54,four_substeps_verified=True,
        whole_chain_impulse_balance_verified=True,inputs_sha256={str(source):digest(source)},
        cpp_oracle={'source_rows':{'source_sha256':{str(header):digest(header)}},'joint_source_sha256':{}},
        fixtures_sha256={fixture.name:digest(fixture)})
    write_json(tmp_path/'reference.json',proof)
    assert reference.checked_reference(tmp_path)==proof
    {'source':source,'header':header,'fixture':fixture}[change].write_bytes(b'changed after verification')
    with pytest.raises(ValueError, match='(input changed|source changed|fixture changed)'):
        reference.checked_reference(tmp_path)


def test_unverified_continuous_tgs_cannot_construct_task(tmp_path,monkeypatch):
    from . import decplm_tgs_world as world
    from . import decplm_tgs_env as env
    monkeypatch.setattr(world,'checked_native',lambda:None)
    monkeypatch.setattr(env,'DATA',tmp_path)
    def forbidden(*args,**kwargs):raise AssertionError('Unverified TGS task opened hardware')
    monkeypatch.setattr(env.IntervalTrainingNpuEnv,'__init__',forbidden)
    with pytest.raises(ValueError,match='independently verified current continuous'):
        env.TgsTrainingNpuEnv()


@pytest.mark.parametrize('change',['output','trajectory','reference'])
def test_changed_continuous_evidence_cannot_enter_task(tmp_path,monkeypatch,change):
    from pathlib import Path
    from . import decplm_tgs_world as world
    from . import decplm_tgs_env as env
    monkeypatch.setattr(world,'checked_native',lambda:None)
    monkeypatch.setattr(env,'DATA',tmp_path)
    directory=tmp_path/'decplm/tgs-island/connected';directory.mkdir(parents=True)
    outputs={}
    for i in range(8):
        p=directory/f'step-{i}.npz';p.write_bytes(b'actual native physical output');outputs[p.name]=digest(p)
    native=dict(state='native_recorded',steps=[{'file':name} for name in outputs],
        runtime_sha256=digest(Path(world.__file__)),
        recorder_sha256=digest(Path(world.__file__).with_name('decplm_tgs_connected.py')))
    write_json(directory/'native.json',native)
    inputs=[Path(world.__file__).with_name(name) for name in ('decplm_tgs_connected.py',
        'decplm_tgs_same_state_audit.py','decplm_tgs_force_diagnostic.py')]
    for name in ('same-state-validation.json','force-diagnostic.json'):
        p=directory/name;p.write_text('sealed independent reference fixture');inputs.append(p)
    write_json(directory/'validation.json',dict(passed=True,continuous_native_original_scene_physics_verified=True,
        steps=[{}]*8,native_report_sha256=digest(directory/'native.json'),
        audit_source_sha256=digest(Path(world.__file__).with_name('decplm_tgs_connected_audit.py')),
        original_template_source_sha256=native['recorder_sha256'],same_input_source_frames_verified=True,
        free_running_source_trajectory_verified=True,audit_inputs_sha256={str(p):digest(p) for p in inputs},outputs_sha256=outputs))
    assert env.checked_connected()['passed']
    if change=='output':
        (directory/'step-6.npz').write_bytes(b'changed after independent validation')
    elif change=='trajectory':
        value=__import__('json').loads((directory/'validation.json').read_text())
        value['free_running_source_trajectory_verified']=False;write_json(directory/'validation.json',value)
    else:
        (directory/'same-state-validation.json').write_text('reference changed after certification')
    with pytest.raises(ValueError,match='(physical output changed|independently verified current|comparison input changed)'):
        env.checked_connected()


def test_changed_specialized_collision_graph_rejects_before_core_construction(tmp_path,monkeypatch):
    from pathlib import Path
    from . import decplm_tgs_world as world
    monkeypatch.setattr(world,'DATA',tmp_path)
    graph=tmp_path/'decplm/contacts/g33/codegen/graph_0/main.py';graph.parent.mkdir(parents=True)
    graph.write_text('verified complete 30-pair graph')
    write_json(tmp_path/'decplm/component-contact-g33-compact-metal.json',dict(passed=True,group='g33',
        graph_sha256=digest(graph),
        large_repeat_adapter_sha256=digest(Path(world.__file__).with_name('large_repeat_runtime.py')),
        compact_edge_selection_sha256=digest(Path(world.__file__).with_name('jax_compact_edge_selection.py'))))
    assert set(world.checked_collision_adapters())=={'g33'}
    graph.write_text('changed after native verification')
    with pytest.raises(ValueError,match='layout/compact-edge proof changed'):
        world.checked_collision_adapters()
