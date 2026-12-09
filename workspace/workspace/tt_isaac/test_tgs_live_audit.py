"""Live auditing follows committed immutable controls, not a racing next row."""
import numpy as np
import pytest

from .decplm_tgs_live_audit import snapshot
from .decplm_parameter_world import digest
from .storage import write_json


def fixture(tmp_path):
    rows=[]
    for i in (1,2):
        path=tmp_path/f'control-{i:04d}.npz'
        np.savez(path,qpos=np.zeros(57),qvel=np.zeros(54),actor=np.zeros((1,2,52)),
            critic=np.zeros((1,2,104)),upper=np.zeros((1,2,9)),lower=np.zeros((1,2,12)),
            contact_forces=np.array([[.1,.2]]))
        rows.append(dict(control=i,file=path.name,output_sha256=digest(path),pad_box_force_newtons=[.1,.2]))
    write_json(tmp_path/'status.json',dict(controls=1))
    write_json(tmp_path/'trajectory.json',dict(samples=rows))
    return rows


def test_uncommitted_next_control_is_not_read_or_credited(tmp_path):
    fixture(tmp_path)
    (tmp_path/'control-0002.npz').write_bytes(b'in-progress next output')
    state,rows,positions,velocities,outputs=snapshot(tmp_path)
    assert state['controls']==len(rows)==len(positions)==len(velocities)==1
    assert set(outputs)=={'control-0001.npz'}
    write_json(tmp_path/'status.json',dict(controls=2))
    with pytest.raises(ValueError,match='output changed'):snapshot(tmp_path)


def test_missing_committed_prefix_is_rejected(tmp_path):
    rows=fixture(tmp_path)
    write_json(tmp_path/'trajectory.json',dict(samples=rows[1:]))
    with pytest.raises(ValueError,match='missing or repeated controls'):snapshot(tmp_path)


def test_changed_committed_output_is_rejected(tmp_path):
    fixture(tmp_path)
    (tmp_path/'control-0001.npz').write_bytes(b'changed native state')
    with pytest.raises(ValueError,match='output changed'):snapshot(tmp_path)
