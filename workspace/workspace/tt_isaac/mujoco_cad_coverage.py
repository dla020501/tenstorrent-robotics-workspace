"""Independent CPU coverage for64-step continuations of actual CAD states.

These held-control continuations are capability probes, not original policy
episodes and never supply corrections to the live native trajectory.
"""
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .decplm_replay_probe import BroadphaseOracle

SEEDS=[('g26',532),('g27',464),('g137',548),('g137-late',1600)]


def directory():return DATA/'decplm/mujoco-adaptive/cad-coverage-v1'


def prepare():
    import mujoco
    if mujoco.__version__!='3.3.2':raise ValueError('Pinned independent C required')
    folder=directory();folder.mkdir(parents=True,exist_ok=True)
    if (folder/'reference.json').exists():raise FileExistsError('Preserve CAD continuation coverage')
    root=DATA/'decplm';model=mujoco.MjModel.from_binary_path(str(root/'scene-mjx.mjb'))
    if (model.nbody,model.ngeom,model.nq,model.nv,model.nu)!=(54,118,57,54,36):raise ValueError('Complete original model required')
    schema=read_json(root/'runtime/schema.json');groups=schema['groups'];oracle=BroadphaseOracle(root)
    solver=root/'mujoco-adaptive/g293031-solver-v1/contract.json';supported=set(read_json(solver)['groups'])
    arrays={k:[] for k in ('qpos','qvel','qacc','geom_xpos','geom_xmat','pairs','groups','initial_qpos','initial_qvel','ctrl')}
    recorded={};rows=[];missing=set()
    for label,step in SEEDS:
        file=root/'rollouts/mujoco-policy-box-8bc17d02b0524731/physics'/f'step-{step:05d}.npz';recorded[str(file)]=digest(file)
        data=mujoco.MjData(model)
        with np.load(file) as a:initial=dict(qpos=a['before_qpos'].copy(),qvel=a['before_qvel'].copy(),ctrl=a['after_ctrl'].copy())
        for name,value in initial.items():getattr(data,name)[:]=value
        arrays['initial_qpos'].append(initial['qpos']);arrays['initial_qvel'].append(initial['qvel']);arrays['ctrl'].append(initial['ctrl'])
        trajectory={k:[] for k in ('qpos','qvel','qacc','geom_xpos','geom_xmat','pairs','groups')};counts={};first_missing=None
        for index in range(64):
            mujoco.mj_step(model,data);pairs,flags=oracle.evaluate(data.geom_xpos,data.geom_xmat.reshape(-1,3,3))
            if not all(np.isfinite(getattr(data,n)).all() for n in ('qpos','qvel','qacc')):raise FloatingPointError('Nonfinite independent C continuation')
            active=[g['id'] for g,f in zip(groups,flags,strict=True) if f]
            for group in active:counts[group]=counts.get(group,0)+1
            absent=sorted(set(active)-supported);missing.update(absent)
            if absent and first_missing is None:first_missing=dict(index=index,step=index+1,groups=absent)
            for name in ('qpos','qvel','qacc','geom_xpos'):trajectory[name].append(getattr(data,name).copy())
            trajectory['geom_xmat'].append(data.geom_xmat.reshape(-1,3,3).copy());trajectory['pairs'].append(pairs);trajectory['groups'].append(flags)
        for name,value in trajectory.items():arrays[name].append(value)
        rows.append(dict(seed=label,source_physics_step=step,steps=64,active_group_counts=counts,
            first_unsupported=first_missing,unsupported_groups=sorted(set(counts)-supported)))
    np.savez(folder/'continuations.npz',**{name:np.asarray(values) for name,values in arrays.items()})
    files=[Path(__file__),ROOT/'tt_isaac/decplm_replay_probe.py',root/'scene-mjx.mjb',root/'runtime/schema.json',root/'runtime/initial.npz',solver,
        ROOT/'.venv-mjx/lib/python3.12/site-packages/mujoco/libmujoco.so.3.3.2']
    report=dict(passed=True,trajectories=rows,steps_per_trajectory=64,physics_steps=256,
        sources_sha256={str(p):digest(p) for p in files},recorded_sources_sha256=recorded,
        outputs_sha256={'continuations.npz':digest(folder/'continuations.npz')},current_solver_groups=sorted(supported),
        missing_solver_groups=sorted(missing),current_native_capability_covers_continuations=not missing,
        native_verified=False,task_success=False,physics_cpu_fallback=False,
        scope='Independent full-scene CPU held-control continuations from actual NPU CAD states; capability coverage only, not original-policy episodes',checked_at=now())
    write_json(folder/'reference.json',report);print('CAD_CONTINUATION_COVERAGE',report['missing_solver_groups'],flush=True);return report


if __name__=='__main__':prepare()
