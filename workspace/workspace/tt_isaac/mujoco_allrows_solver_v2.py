"""Original full37521-row equations, isolated CPU constant-folding correction.

CPU reference preparation only. Collision dispatch and actual device graph/
world validation remain separate; missing native narrowphases stay hard errors.
"""
import os
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now
from .decplm_parameter_world import digest


def directory():return DATA/'decplm/mujoco-adaptive/allrows-solver-v2'


def sources():
    from mujoco.mjx._src import constraint
    from . import jax_newton,mjx_partition,mujoco_cbox_layout,mujoco_ground_variant
    paths=[Path(__file__),Path(constraint.__file__),Path(jax_newton.__file__),Path(mjx_partition.__file__),
        Path(mujoco_cbox_layout.__file__),Path(mujoco_ground_variant.__file__),
        DATA/'decplm/scene-mjx.mjb',DATA/'decplm/runtime/schema.json',DATA/'decplm/runtime/initial.npz',
        DATA/'decplm/mujoco-adaptive/cad-coverage-v1/reference.json',DATA/'decplm/mujoco-adaptive/cad-coverage-v1/audit.json',
        DATA/'decplm/mujoco-adaptive/cad-coverage-v1/continuations.npz',
        ROOT/'.venv-mjx/lib/python3.12/site-packages/mujoco/libmujoco.so.3.3.2']
    return {str(p):digest(p) for p in paths}


def programs(model,template,schema):
    import jax
    from mujoco.mjx._src import constraint
    from .mjx_partition import DataStage
    from .jax_newton import iteration
    stage=DataStage('all-original-constraints',model,template,constraint.make_constraint)
    leaves,_=jax.tree_util.tree_flatten(template);names=schema['names']
    dynamic={names[n] for n in ('contact.dist','contact.pos','contact.frame')}
    contact_leaves={i for name,i in names.items() if name.startswith('contact.')}
    constants={i:leaves[i] for i in stage.inputs if i in contact_leaves-dynamic or i==names['efc_type']}
    live=[i for i in stage.inputs if i not in constants];output_fields=('efc_J','efc_D','efc_aref');positions=[stage.outputs.index(names[n]) for n in output_fields]
    def constraints_program(*values):
        args=dict(zip(live,values));args.update(constants)
        result=stage.function(*[args[i] for i in stage.inputs])
        return tuple(result[i] for i in positions)
    def newton_program(acceleration,mass,smooth,free,friction,jac,weight,target):
        state=template.replace(qM=mass,qfrc_smooth=smooth,qacc_smooth=free,contact=template.contact.replace(friction=friction),
            efc_J=jac,efc_D=weight,efc_aref=target)
        return iteration(model,state,acceleration)
    return constraints_program,newton_program,live,output_fields


def prepare():
    os.environ['JAX_PLATFORMS']='cpu'
    import jax
    import jax.numpy as jp
    import mujoco
    from mujoco import mjx
    from mujoco.mjx._src import constraint
    from .decplm_broadphase import metadata
    from .mujoco_cbox_layout import expand_state
    from .mujoco_ground_variant import place_c_contacts
    if mujoco.__version__!='3.3.2':raise ValueError('Pinned independent C required')
    folder=directory();folder.mkdir(parents=True,exist_ok=True)
    if (folder/'reference.json').exists():raise FileExistsError('Preserve full all-row solver reference')
    root=DATA/'decplm';schema=read_json(root/'runtime/schema.json');model_c=mujoco.MjModel.from_binary_path(str(root/'scene-mjx.mjb'));model=mjx.put_model(model_c)
    coverage=root/'mujoco-adaptive/cad-coverage-v1';probe=read_json(coverage/'reference.json');audit=read_json(coverage/'audit.json')
    if not audit.get('passed') or audit.get('reference_sha256')!=digest(coverage/'reference.json'):raise ValueError('Require independent full-scene continuation coverage')
    with np.load(coverage/'continuations.npz') as a:trajectory={k:a[k].copy() for k in ('initial_qpos','initial_qvel','ctrl','qpos','qvel','groups')}
    samples=[];recorded={};chosen=set()
    for step in (462,776,1600):
        file=root/'rollouts/mujoco-policy-box-8bc17d02b0524731/physics'/f'step-{step:05d}.npz';recorded[str(file)]=digest(file)
        with np.load(file) as a:initial=dict(qpos=a['before_qpos'].copy(),qvel=a['before_qvel'].copy(),ctrl=a['after_ctrl'].copy())
        samples.append((dict(kind='actual-native-state',step=step),initial))
    for missing in probe['missing_solver_groups']:
        group_index=next(i for i,g in enumerate(schema['groups']) if g['id']==missing)
        locations=np.argwhere(trajectory['groups'][:,:,group_index]);seed,index=map(int,locations[0]);key=(seed,index)
        if key in chosen:continue
        chosen.add(key)
        initial=dict(qpos=trajectory['initial_qpos'][seed] if index==0 else trajectory['qpos'][seed,index-1],
            qvel=trajectory['initial_qvel'][seed] if index==0 else trajectory['qvel'][seed,index-1],ctrl=trajectory['ctrl'][seed])
        samples.append((dict(kind='actual-cpu-continuation-state',seed=seed,index=index,trigger_group=missing),initial))
    report=dict(state='preparing',passed=False,pid=os.getpid(),cases=[],sources_sha256=sources(),recorded_sources_sha256=recorded,
        groups=[g['id'] for g in schema['groups']],contact_slots=12495,constraint_rows=37521,limit_rows=36,
        required_additional_groups=probe['missing_solver_groups'],native_verified=False,full_physics_integration_verified=False,task_success=False,
        cpu_constraints_compiler_options={'xla_disable_hlo_passes':'constant_folding'},cpu_full_reference_compiler_options={},prior_failed_reference_sha256=digest(directory().with_name('allrows-solver-v1')/'reference.json'),scope='Full original185-group/37521-row CPU constraints versus unchanged default full MJX; CPU stage constant folding disabled to preserve unfused F32 metadata arithmetic; no equation/tolerance or native credit change')
    write_json(folder/'reference.json',report);make=newton=None;full_make=None;names=schema['names'];all_inputs=None
    try:
        work=[]
        for description,initial in samples:
            data=mujoco.MjData(model_c)
            for name,value in initial.items():getattr(data,name)[:]=np.asarray(value,dtype='float32')
            mujoco.mj_forward(model_c,data);raw=mjx.put_data(model_c,data);contacts,_,_=metadata(model,raw)
            full,expanded,_=expand_state(raw.replace(contact=contacts),schema);full,_=place_c_contacts(full,full,data,expanded['groups'])
            if (full.ncon,full.nefc,full.nl)!=(12495,37521,36):raise ValueError('Every original force/contact row must remain')
            work.append((description,full,data.qacc.copy()))
        # Explicit numeric witnesses exercise new group row metadata even when
        # broadphase overlap in a real state still has zero narrowphase contact.
        baseline=work[0][1]
        for group_id in probe['missing_solver_groups']:
            group=next(g for g in expanded['groups'] if g['id']==group_id);start=group['contact_start']
            dist=jp.ones(baseline.ncon).at[start].set(-.001)
            pos=jp.zeros((baseline.ncon,3)).at[start].set(baseline.geom_xpos[int(baseline.contact.geom[start,1])])
            frame=jp.broadcast_to(jp.eye(3),(baseline.ncon,3,3))
            state=baseline.replace(contact=baseline.contact.replace(dist=dist,pos=pos,frame=frame))
            work.append((dict(kind='static-required-group-constraint-witness',group=group_id,loaded_contact=start),state,None))
        for index,(description,state,c_qacc) in enumerate(work):
            if make is None:
                constraints_function,newton_function,live,outputs=programs(model,state,schema)
                make=jax.jit(constraints_function,backend='cpu',compiler_options={'xla_disable_hlo_passes':'constant_folding'});newton=jax.jit(newton_function,backend='cpu');full_make=jax.jit(lambda x:constraint.make_constraint(model,x),backend='cpu')
                contract=dict(groups=report['groups'],contact_slots=12495,constraint_rows=37521,full_contact_slots=12495,full_constraint_rows=37521,limit_rows=36,
                    input_leaves=live,outputs=list(outputs),model_sha256=digest(root/'scene-mjx.mjb'),force_expansion='identity-full-37521',task_success=False)
                write_json(folder/'contract.json',contract);np.savez(folder/'metadata.npz',friction=np.asarray(state.contact.friction))
            leaves,_=jax.tree_util.tree_flatten(state);inputs=[leaves[i] for i in live];actual=make(*inputs);expected=full_make(state)
            errors={name:float(abs(value-getattr(expected,name)).max()) for name,value in zip(outputs,actual)}
            for name,value in zip(outputs,actual):np.testing.assert_allclose(value,getattr(expected,name),rtol=1e-6,atol=1e-5)
            if description['kind'].startswith('static-'):
                start=36+description['loaded_contact']*3
                if not np.any(np.asarray(actual[0])[start:start+3]) or not np.any(np.asarray(actual[2])[start:start+3]):raise ValueError('Required group Jacobian/target dropped')
            values=[state.qacc_smooth,state.qM,state.qfrc_smooth,state.qacc_smooth,state.contact.friction,*actual]
            prefix=f'case-{index}';np.savez(folder/(prefix+'-constraint-inputs.npz'),**{str(i):np.asarray(value) for i,value in zip(live,inputs)})
            np.savez(folder/(prefix+'-constraint-reference.npz'),**{name:np.asarray(value) for name,value in zip(outputs,actual)})
            np.savez(folder/(prefix+'-newton-inputs.npz'),**{str(i):np.asarray(value) for i,value in enumerate(values)})
            for iteration in range(50):
                out=newton(*values);values[0]=out[0]
                if int(out[3]):break
            if not int(out[3]):raise ValueError('Full original-row Newton failed to converge within original50iterations')
            error=float(abs(np.asarray(out[0])-c_qacc).max()) if c_qacc is not None else None
            if error is not None and error*.005>=1e-3:raise ValueError('All-row C qacc comparison exceeds original one-step velocity bound: '+str(error))
            np.savez(folder/(prefix+'-newton-reference.npz'),**{str(i):np.asarray(value) for i,value in enumerate(out)})
            row=dict(case=index,**description,passed=True,constraint_errors=errors,iterations=iteration+1,max_c_qacc_error=error)
            report['cases'].append(row);report['state']='running';write_json(folder/'reference.json',report);print('ALLROWS_CPU_CASE',row,flush=True)
        sentinel=np.arange(37521,dtype='float32')+1;np.savez(folder/'force-identity.npz',input=sentinel,expected=sentinel.copy())
        report.update(state='checked',passed=True,all_original_rows_preserved=True,all_rows_force_expansion_exact=True,
            static_required_groups=probe['missing_solver_groups'],fixtures_sha256={p.name:digest(p) for p in folder.glob('*.npz')})
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
    finally:write_json(folder/'reference.json',{**report,'checked_at':now()})
    return report


if __name__=='__main__':prepare()
