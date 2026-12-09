"""Offline original full-scene proof for the expanded ground-storage bridge."""
import os
from pathlib import Path
import numpy as np

from .storage import DATA,ROOT,read_json,write_json,now
from .decplm_parameter_world import digest


def directory():return DATA/'decplm/mujoco-adaptive/nativeccd-ground-v1'


def sources():
    from mujoco.mjx._src import constraint
    from .mujoco_ground_variant import checked_native,target
    from . import jax_newton,mjx_partition,decplm_compact,mujoco_cbox_layout,mujoco_nativeccd_ground_bridge
    checked_native();ground=target()
    paths=[Path(__file__),Path(constraint.__file__),*[Path(v.__file__) for v in (jax_newton,mjx_partition,decplm_compact,mujoco_cbox_layout,mujoco_nativeccd_ground_bridge)],
        DATA/'decplm/scene-mjx.mjb',DATA/'decplm/runtime/schema.json',
        DATA/'decplm/mujoco-adaptive/cbox-scene-v1/schema-expanded.json',
        *[ground/n for n in ('contract.json','reference.json','export.json','native.json','metadata.npz')],
        *[ground/k/'codegen/graph_0/main.py' for k in ('constraints','newton','expand')]]
    return {str(p):digest(p) for p in paths}


def prepare():
    os.environ['JAX_PLATFORMS']='cpu'
    import jax
    import jax.numpy as jp
    import mujoco
    from mujoco import mjx
    from mujoco.mjx._src import constraint
    from .mujoco_ground_variant import target,place_c_contacts
    from .decplm_broadphase import metadata
    from .mujoco_cbox_layout import expand_state
    from .decplm_compact import subset_state
    from .mjx_partition import DataStage
    from .jax_newton import iteration
    from .mujoco_nativeccd_ground_bridge import layout,project,extend
    if mujoco.__version__!='3.3.2':raise ValueError('Pinned original C3.3.2 required')
    source_hashes=sources();folder=directory();folder.mkdir(parents=True,exist_ok=True)
    if (folder/'reference.json').exists():raise FileExistsError('Preserve original expanded-ground proof')
    root=DATA/'decplm';old_schema=read_json(root/'runtime/schema.json');new_schema=read_json(root/'mujoco-adaptive/cbox-scene-v1/schema-expanded.json')
    old_contract=read_json(target()/'contract.json');info=layout(old_schema,new_schema,old_contract);names=old_schema['names']
    model_c=mujoco.MjModel.from_binary_path(str(root/'scene-mjx.mjb'));model=mjx.put_model(model_c)
    raw=mjx.make_data(model_c);contacts,_,_=metadata(model,raw);raw=raw.replace(contact=contacts)
    full,expanded_schema,_=expand_state(raw,old_schema)
    groups=[g for g in expanded_schema['groups'] if g['id'] in info['groups']]
    old_groups=[g for g in old_schema['groups'] if g['id'] in info['groups']]
    compact,indices,rows=subset_state(full,groups);old_compact,old_indices,old_rows=subset_state(raw,old_groups)
    np.testing.assert_array_equal(indices,old_indices);np.testing.assert_array_equal(rows,old_rows)
    stage=DataStage('original-ground-constraints',model,old_compact,constraint.make_constraint)
    leaves,_=jax.tree_util.tree_flatten(old_compact)
    dynamic=set(info['dynamic_leaves']);contact_leaves={v for n,v in names.items() if n.startswith('contact.')}
    constants={i:leaves[i] for i in stage.inputs if i in contact_leaves-dynamic or i==names['efc_type']}
    live=[i for i in stage.inputs if i not in constants]
    if live!=info['input_leaves']:raise ValueError('Original compiled dependencies changed')
    outputs=('efc_J','efc_D','efc_aref');positions=[stage.outputs.index(names[n]) for n in outputs]
    def original_constraints(*values):
        args=dict(zip(live,values));args.update(constants)
        for leaf in dynamic:
            if leaf in args:args[leaf]=jp.concatenate([args[leaf][g['contact_start']:g['contact_stop']] for g in old_groups])
        out=stage.function(*[args[i] for i in stage.inputs]);return tuple(out[i] for i in positions)
    original_make=jax.jit(original_constraints,backend='cpu');full_make=jax.jit(lambda d:constraint.make_constraint(model,d),backend='cpu')
    def newton(a,mass,smooth,free,friction,jac,weight,target):
        state=compact.replace(qM=mass,qfrc_smooth=smooth,qacc_smooth=free,contact=compact.contact.replace(friction=friction),
            efc_J=jac,efc_D=weight,efc_aref=target)
        return iteration(model,state,a)
    solve=jax.jit(newton,backend='cpu')
    report=dict(passed=False,state='running',cases=[],sources_sha256=source_hashes,recorded_sources_sha256={},
        **info,native_verified=False,full_physics_integration_verified=False,task_success=False,
        scope='Offline complete expanded-state vs existing ground equations; projected contact inputs and full force/sensor buffer; native switching/timing pending')
    write_json(folder/'contract.json',{**info,'sources_sha256':source_hashes,'checked_at':now()})
    try:
        files=[root/'rollouts/mujoco-policy-g29-215592abadef428e/physics'/f'step-{n:05d}.npz' for n in (1,8,24,48,80,120,160,200)]
        for i,file in enumerate(files):
            report['recorded_sources_sha256'][str(file)]=digest(file)
            with np.load(file) as a:record={k:a[k].copy() for k in a.files}
            if any(new_schema['groups'][j]['id'] not in info['groups'] for j,b in enumerate(record['groups']) if b):
                raise ValueError('Ground proof fixture contains another active original group')
            data=mujoco.MjData(model_c);data.qpos[:]=record['before_qpos'];data.qvel[:]=record['before_qvel'];data.ctrl[:]=record['after_ctrl']
            mujoco.mj_forward(model_c,data)
            raw_state=mjx.put_data(model_c,data);raw_contacts,_,_=metadata(model,raw_state)
            template,_,_=expand_state(raw_state.replace(contact=raw_contacts),old_schema)
            full_state,_=place_c_contacts(template,template,data,new_schema['groups'])
            compact_state,new_indices,new_rows=subset_state(full_state,groups)
            np.testing.assert_array_equal(new_indices,indices);np.testing.assert_array_equal(new_rows,rows)
            full_leaves,_=jax.tree_util.tree_flatten(full_state);values=[full_leaves[n] for n in live]
            result=original_make(*project(values,info));expected=full_make(full_state);errors={};omitted=np.setdiff1d(np.arange(full.nefc),rows)
            for name,value in zip(outputs,result):
                errors[name]=float(abs(value-getattr(expected,name)[rows]).max())
                np.testing.assert_allclose(value,getattr(expected,name)[rows],rtol=1e-6,atol=1e-5)
                if name in ('efc_J','efc_aref') and np.any(np.asarray(getattr(expected,name)[omitted])):
                    raise ValueError('Selected ground rows omit an active physical constraint')
            prefix=f'case-{i}'
            np.savez(folder/(prefix+'-constraint-inputs.npz'),**{str(n):np.asarray(x) for n,x in zip(live,values)})
            np.savez(folder/(prefix+'-constraint-reference.npz'),**{n:np.asarray(x) for n,x in zip(outputs,result)})
            values=[compact_state.qacc_smooth,compact_state.qM,compact_state.qfrc_smooth,compact_state.qacc_smooth,compact_state.contact.friction,*result]
            np.savez(folder/(prefix+'-newton-inputs.npz'),**{str(n):np.asarray(x) for n,x in enumerate(values)})
            for count in range(50):
                out=solve(*values);values[0]=out[0]
                if int(out[3]):break
            if not int(out[3]):raise ValueError('Ground Newton exceeded unchanged50 iteration limit')
            error=float(abs(np.asarray(out[0])-data.qacc).max())
            if error*model_c.opt.timestep>=1e-3:raise ValueError('Ground solution exceeds original C one-step velocity bound')
            np.savez(folder/(prefix+'-newton-reference.npz'),**{str(n):np.asarray(x) for n,x in enumerate(out)})
            row=dict(case=i,step=(1,8,24,48,80,120,160,200)[i],passed=True,iterations=count+1,constraint_errors=errors,
                max_c_qacc_error=error,omitted_jacobian_and_target_exactly_zero=True,kind='actual-original-policy-state',c_contacts=int(data.ncon))
            report['cases'].append(row);write_json(folder/'reference.json',report);print('NATIVECCD_GROUND_CPU',row,flush=True)
        sentinel=np.arange(246,dtype='float32')+1;old_force=np.zeros(info['old_constraint_rows'],dtype='float32');old_force[rows]=sentinel
        force=extend(old_force,info);expected=np.zeros(info['full_constraint_rows'],dtype='float32');expected[rows]=sentinel
        np.testing.assert_array_equal(force,expected)
        np.savez(folder/'force-expansion.npz',input=sentinel,old=old_force,expected=expected,actual=force)
        np.savez(folder/'metadata.npz',friction=np.asarray(compact.contact.friction),indices=indices,rows=rows)
        with np.load(target()/'metadata.npz') as a:np.testing.assert_array_equal(np.asarray(compact.contact.friction),a['friction'])
        report.update(state='checked',passed=True,all_rows_force_expansion_exact=True,
            fixtures_sha256={p.name:digest(p) for p in folder.glob('*.npz')})
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
    finally:write_json(folder/'reference.json',{**report,'checked_at':now()})
    return report


if __name__=='__main__':prepare()
