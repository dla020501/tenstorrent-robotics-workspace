"""Original nominal C articulated dynamics for all 18 physical poses and applied forces."""
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now
from .decplm_parameter_world import digest

FIELDS=('subtree_com','cdof','cinert','crb','qM','actuator_length','actuator_moment','actuator_velocity','cvel','cdof_dot','qfrc_bias','qfrc_gravcomp','qfrc_passive','qfrc_actuator','actuator_force','qfrc_smooth','qacc_smooth')
PARAMETERS=('body_mass','body_inertia','body_subtreemass','body_invweight0','dof_invweight0','actuator_gainprm','actuator_biasprm')


def directory():return DATA/'decplm/mujoco-adaptive/batch-dynamics-v1'


def prepare():
    import mujoco
    assert mujoco.__version__=='3.3.2'
    folder=directory();folder.mkdir(parents=True,exist_ok=True);path=folder/'reference.json'
    if path.exists():raise FileExistsError('Preserve nominal batch dynamics reference')
    root=DATA/'decplm';full=root/'mujoco-adaptive/allrows-solver-v2';ref=read_json(full/'reference.json');model=mujoco.MjModel.from_binary_path(str(root/'scene-mjx.mjb'));sources={str(p):digest(p) for p in (Path(__file__),root/'scene-mjx.mjb',root/'runtime/schema.json',full/'reference.json',ROOT/'.venv-mjx/lib/python3.12/site-packages/mujoco/libmujoco.so.3.3.2')}
    trajectory=root/'mujoco-adaptive/cad-coverage-v1/continuations.npz';sources[str(trajectory)]=digest(trajectory)
    with np.load(trajectory) as a:tr={k:a[k].copy() for k in a.files}
    np.savez(folder/'parameters.npz',**{k:np.asarray(getattr(model,k),dtype='float32') for k in PARAMETERS})
    report=dict(passed=False,cases=[],sources_sha256=sources,complete_batched_physics_verified=False,cpu_speedup_verified=False)
    try:
        for spec in ref['cases'][:18]:
            if spec['kind']=='actual-native-state':
                p=root/'rollouts/mujoco-policy-box-8bc17d02b0524731/physics'/f"step-{spec['step']:05d}.npz";sources[str(p)]=digest(p)
                with np.load(p) as a:initial={k:a[v].astype('float32') for k,v in [('qpos','before_qpos'),('qvel','before_qvel'),('ctrl','after_ctrl')]}
            else:
                seed,index=spec['seed'],spec['index'];initial={k:np.asarray(tr['initial_'+k][seed] if index==0 else tr[k][seed,index-1],dtype='float32') for k in ('qpos','qvel')};initial['ctrl']=tr['ctrl'][seed].astype('float32')
            for variant in range(4):
                d=mujoco.MjData(model)
                for k,v in initial.items():getattr(d,k)[:]=v
                rng=np.random.default_rng(spec['case']*100+variant)
                if variant in (1,3):d.qfrc_applied[:]=rng.uniform(-1,1,54).astype('float32')
                if variant in (2,3):d.xfrc_applied[:]=rng.uniform(-1,1,(54,6)).astype('float32')
                mujoco.mj_forward(model,d);mass=np.empty((54,54));mujoco.mj_fullM(model,mass,d.qM)
                # C actuator moments have sparse row storage; recover full rows.
                moment=np.zeros((36,54))
                for k in range(36):
                    adr,num=int(d.moment_rowadr[k]),int(d.moment_rownnz[k]);moment[k,d.moment_colind[adr:adr+num]]=d.actuator_moment[adr:adr+num]
                outputs={k:np.asarray(getattr(d,k)).copy() for k in FIELDS if k not in ('qM','actuator_moment')};outputs.update(qM=mass,actuator_moment=moment)
                i=len(report['cases']);file=f'case-{i}.npz';np.savez_compressed(folder/file,**{'input_'+k:v for k,v in initial.items()},input_qfrc_applied=d.qfrc_applied.astype('float32'),input_xfrc_applied=d.xfrc_applied.astype('float32'),**outputs)
                report['cases'].append(dict(case=i,original_case=spec['case'],variant=variant,file=file,sha256=digest(folder/file)))
        report.update(passed=True,original_states=18,cases_count=72,parameters_sha256=digest(folder/'parameters.npz'))
    except BaseException as error:report['error']=f'{type(error).__name__}: {error}';raise
    finally:write_json(path,{**report,'checked_at':now()})
    print('BATCH_DYNAMICS_REFERENCE_PASS',len(report['cases']),flush=True)

if __name__=='__main__':prepare()
