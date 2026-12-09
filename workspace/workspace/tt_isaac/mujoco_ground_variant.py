"""Isolated g0+g5 contact-storage specialization for the complete original scene.

Reference/export/native stages reuse the original compact equations explicitly.
This is selected only when the complete native broadphase has no other active
shape group; all other groups use the existing full NPU solver. No source model,
collision filtering, joint-limit row, physical objective or old graph is changed.
"""
import argparse
import fcntl
import hashlib
import os
from pathlib import Path
import site
import sys
import traceback
import numpy as np

from .storage import DATA,read_json,write_json,now,device_lock_path
from .decplm_parameter_world import digest
from .decplm_compact import subset_state


def target():return DATA/'decplm/mujoco-adaptive/g0-g5-v1'


def place_c_contacts(raw,template,c_data,groups):
    """Map real C contacts into all original fixed geometry slots, for proof only.

    MJX put_data packs C contacts by dimension, not static geometry-pair address.
    The older helper deliberately accepts only initial payload contacts. Preserve
    that helper; explicitly map the new foot contacts and check their materials.
    """
    import jax.numpy as jnp
    contacts=template.contact
    pair_slots={}
    for index,pair in enumerate(np.asarray(contacts.geom)):
        pair_slots.setdefault(tuple(map(int,pair)),[]).append(index)
    used={};rows=[];source=[]
    for i,pair in enumerate(np.asarray(c_data.contact.geom)):
        key=tuple(map(int,pair));offset=used.get(key,0)
        if key not in pair_slots or offset>=len(pair_slots[key]):
            raise ValueError('C contact has no original fixed geometry slot: '+str(key))
        index=pair_slots[key][offset];used[key]=offset+1;rows.append(index);source.append(i)
        for name in ('friction','solref','solreffriction','solimp','includemargin'):
            np.testing.assert_allclose(np.asarray(getattr(contacts,name))[index],getattr(c_data.contact,name)[i],rtol=1e-6,atol=1e-6)
    updates=dict(dist=np.ones(template.ncon,dtype='float32'),pos=np.zeros((template.ncon,3),dtype='float32'),
        frame=np.broadcast_to(np.eye(3,dtype='float32'),(template.ncon,3,3)).copy())
    for name,array in updates.items():
        value=np.asarray(getattr(c_data.contact,name))
        if name=='frame':value=value.reshape(-1,3,3)
        array[rows]=value[source]
    contacts=contacts.replace(**{name:jnp.asarray(value) for name,value in updates.items()})
    ground=next(g for g in groups if g['id']=='g5')
    count=sum(ground['contact_start']<=row<ground['contact_stop'] for row in rows)
    return raw.replace(contact=contacts),count


def sources():
    from mujoco.mjx._src import constraint
    from . import jax_newton,mjx_partition,decplm_reference,decplm_compact,jax_mjx_compat
    files=[Path(__file__),Path(constraint.__file__),Path(jax_newton.__file__),Path(mjx_partition.__file__),
        Path(decplm_reference.__file__),Path(decplm_compact.__file__),Path(jax_mjx_compat.__file__),
        DATA/'decplm/scene-mjx.mjb',DATA/'decplm/initial.npz',DATA/'decplm/runtime/schema.json']
    return {str(p):digest(p) for p in files}


def checked_reference():
    directory=target();r=read_json(directory/'reference.json',{})
    if not (r.get('passed') and r.get('groups')==['g0','g5'] and r.get('contact_slots')==70
            and r.get('limit_rows')==36 and r.get('constraint_rows')==246 and len(r.get('cases',[]))==6
            and r.get('omitted_jacobian_and_target_exactly_zero') and r.get('inputs_sha256')
            and r.get('fixtures_sha256')):
        raise ValueError('Require complete full-model adaptive contact CPU proof')
    if ({c.get('case') for c in r['cases']}!=set(range(6))
            or any(c.get('scene_steps')!=32 or not c.get('active_ground_sphere_contacts') for c in r['cases'] if c['case']>=3)
            or {c.get('group') for c in r.get('contact_cases',[])}!={'g0','g5'}):
        raise ValueError('Require real foot-contact Newton and constraint fixtures')
    for p,sha in r['inputs_sha256'].items():
        if not Path(p).is_file() or digest(p)!=sha:raise ValueError('Adaptive variant source changed: '+p)
    for name,sha in r['fixtures_sha256'].items():
        if Path(name).name!=name or not (directory/name).is_file() or digest(directory/name)!=sha:
            raise ValueError('Adaptive variant CPU output changed')
    return r


def checked_export():
    checked_reference();directory=target();r=read_json(directory/'export.json',{})
    if not (r.get('state')=='exported' and r.get('adapter_sha256')==digest(__file__)
            and r.get('reference_sha256')==digest(directory/'reference.json')
            and set(r.get('graphs_sha256',{}))=={'constraints','newton','expand'}):
        raise ValueError('Require current adaptive contact native export')
    for name,sha in r['graphs_sha256'].items():
        if digest(directory/name/'codegen/graph_0/main.py')!=sha:raise ValueError('Adaptive variant graph changed')
    return r


def checked_native():
    export=checked_export();directory=target();r=read_json(directory/'native.json',{})
    if not (r.get('passed') and r.get('adapter_sha256')==digest(__file__)
            and r.get('reference_sha256')==export['reference_sha256']
            and r.get('export_sha256')==digest(directory/'export.json')
            and r.get('graphs_sha256')==export['graphs_sha256'] and len(r.get('cases',[]))==6
            and r.get('all_rows_force_expansion_exact') and r.get('outputs_sha256')
            and r.get('physics_cpu_fallback') is False):
        raise ValueError('Adaptive world requires actual complete native compact proof')
    if ({c.get('case') for c in r['cases']}!=set(range(6))
            or {c.get('group') for c in r.get('contact_cases',[])}!={'g0','g5'}
            or not all(c.get('passed') for c in r['contact_cases'])):
        raise ValueError('Ground variant requires all actual native foot-contact fixtures')
    for name,sha in r['outputs_sha256'].items():
        if Path(name).name!=name or not (directory/name).is_file() or digest(directory/name)!=sha:
            raise ValueError('Adaptive variant native outputs changed')
    return directory,r

def prepare(export=False):
    identifiers=('g0','g5')
    os.environ['TT_VISIBLE_DEVICES']='0';os.environ['JAX_PLATFORMS']='tt,cpu' if export else 'cpu'
    directory=target();directory.mkdir(parents=True,exist_ok=True)
    if export:checked_reference()
    if (directory/('export.json' if export else 'reference.json')).exists():raise FileExistsError('Preserve previous adaptive variant evidence')
    lock=None
    if export:
        temporary=directory/f'tmp-{os.getpid()}';temporary.mkdir(exist_ok=True);os.environ['TMPDIR']=str(temporary)
        site.addsitedir('/opt/venvs/forge/lib/python3.12/site-packages')
        lock=device_lock_path().open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    import jax
    import jax.numpy as jnp
    import mujoco
    from mujoco import mjx
    from mujoco.mjx._src import constraint
    from .decplm_reference import complete_contact_metadata
    from .mjx_partition import DataStage
    from .jax_newton import iteration
    cpu=jax.devices('cpu')[0]
    if export:
        from .jax_linalg import install_tt_lowerings
        from .jax_mjx_compat import install
        install_tt_lowerings();install()
    root=DATA/'decplm';schema=read_json(root/'runtime/schema.json');names=schema['names']
    groups=[group for group in schema['groups'] if group['id'] in identifiers]
    if {g['id'] for g in groups}!=set(identifiers):raise ValueError('Unknown compact shape group')
    m=mujoco.MjModel.from_binary_path(str(root/'scene-mjx.mjb'));d=mujoco.MjData(m)
    initial=np.load(root/'initial.npz')
    for name in ('qpos','qvel','ctrl'):getattr(d,name)[:]=initial[name]
    for _ in range(8):mujoco.mj_step(m,d)
    mujoco.mj_forward(m,d)
    with jax.default_device(cpu):
        model=mjx.put_model(m);full=complete_contact_metadata(model,mjx.put_data(m,d))
        compact,indices,rows=subset_state(full,groups)
    stage=DataStage('compact-constraints',model,compact,constraint.make_constraint)
    leaves,_=jax.tree_util.tree_flatten(compact)
    dynamic_contacts={names[key] for key in ('contact.dist','contact.pos','contact.frame')}
    contact_indices={index for key,index in names.items() if key.startswith('contact.')}
    # Contact material/body-pair metadata and row types are model constants.
    constants={i:leaves[i] for i in stage.inputs if i in contact_indices-dynamic_contacts or i==names['efc_type']}
    live=[i for i in stage.inputs if i not in constants]
    output_fields=('efc_J','efc_D','efc_aref')
    output_positions=[stage.outputs.index(names[name]) for name in output_fields]
    def constraint_program(*values):
        arguments=dict(zip(live,values));arguments.update(constants)
        for index in dynamic_contacts:
            if index in arguments:
                value=arguments[index]
                arguments[index]=jnp.concatenate([value[g['contact_start']:g['contact_stop']] for g in groups])
        result=stage.function(*[arguments[i] for i in stage.inputs])
        return tuple(result[i] for i in output_positions)
    def newton_program(a,mass,force,free_acc,friction,jac,weight,target):
        state=compact.replace(qM=mass,qfrc_smooth=force,qacc_smooth=free_acc,
                              contact=compact.contact.replace(friction=friction),efc_J=jac,efc_D=weight,efc_aref=target)
        return iteration(model,state,a)
    def expand_program(force):
        pieces=[force[:compact.nl]];cursor=0;offset=compact.nl
        for group in groups:
            start,stop=group['contact_start'],group['contact_stop']
            if start>cursor:pieces.append(jnp.zeros((start-cursor)*3,dtype=force.dtype))
            size=(stop-start)*3;pieces.append(force[offset:offset+size]);offset+=size;cursor=stop
        if cursor<full.ncon:pieces.append(jnp.zeros((full.ncon-cursor)*3,dtype=force.dtype))
        return (jnp.concatenate(pieces),)
    full_leaves,_=jax.tree_util.tree_flatten(full)
    constraint_inputs=[full_leaves[i] for i in live]
    with jax.default_device(cpu):solved=jax.jit(lambda state:constraint.make_constraint(model,state),backend='cpu')(compact)
    newton_inputs=[solved.qacc_smooth,solved.qM,solved.qfrc_smooth,solved.qacc_smooth,solved.contact.friction,
                   solved.efc_J,solved.efc_D,solved.efc_aref]
    programs={'constraints':(constraint_program,constraint_inputs),'newton':(newton_program,newton_inputs),
              'expand':(expand_program,[jnp.zeros(compact.nefc,dtype=jnp.float32)])}
    contract={'groups':[g['id'] for g in groups],'full_contact_slots':int(full.ncon),'contact_slots':int(compact.ncon),
              'full_constraint_rows':int(full.nefc),'constraint_rows':int(compact.nefc),'limit_rows':int(compact.nl),
              'input_leaves':live,'outputs':list(output_fields),'task_success':False,
              'model_sha256':hashlib.sha256((root/'scene-mjx.mjb').read_bytes()).hexdigest(),'checked_at':now()}
    from .jax_newton import POLICY as SOLVER_POLICY
    from .jax_manifold import POLICY as MANIFOLD_POLICY
    contract.update(contact_solver_policy=SOLVER_POLICY,contact_manifold_policy=MANIFOLD_POLICY)
    write_json(directory/'contract.json',contract)
    try:
        if export:
            from tt_jax import codegen_py
            for name,(function,values) in programs.items():
                print('EXPORT',name,flush=True)
                codegen_py(function,*[jax.device_put(value,jax.devices('tt')[0]) for value in values],
                    compiler_options={'optimization_level':0,'math_fidelity':'hifi4','fp32_dest_acc_en':'true'},
                    export_path=str(directory/name/'codegen'))
            write_json(directory/'contract.json',contract)
            write_json(directory/'export.json',dict(state='exported',adapter_sha256=digest(__file__),
                reference_sha256=digest(directory/'reference.json'),
                graphs_sha256={name:digest(directory/name/'codegen/graph_0/main.py') for name in programs}))
            print('EXPORTED',contract,flush=True)
        else:
            expected=jax.jit(lambda state:constraint.make_constraint(model,state),backend='cpu')(full)
            omitted=np.setdiff1d(np.arange(full.nefc),rows)
            errors={}
            result=jax.jit(constraint_program,backend='cpu')(*constraint_inputs)
            for name,value in zip(output_fields,result):
                errors[name]=float(abs(value-getattr(expected,name)[rows]).max())
                assert errors[name]<1e-5,(name,errors[name])
                if name in ('efc_J','efc_aref'):
                    assert not np.any(np.asarray(getattr(expected,name)[omitted])),name
            # Exercise newly supported active narrow phases, not only the
            # initial separated poses. These are static numerical fixtures;
            # their deliberately placed geometries are never rollout states.
            contact_cases=[]
            for group in groups:
                alias={'g0':'g0','g5':'plane-sphere','g14':'box-box'}.get(group['id'],group['id'])
                fixture=root/'contacts'/alias/('reference-0.npz' if group['id']=='g0' else 'reference-3.npz')
                if not fixture.is_file():continue
                narrow=np.load(fixture)
                if not np.any(narrow['0']<.001):continue
                start,stop=group['contact_start'],group['contact_stop']
                contact=full.contact.replace(**{name:getattr(full.contact,name).at[start:stop].set(jnp.asarray(narrow[str(i)]))
                                               for i,name in enumerate(('dist','pos','frame'))})
                test_state=full.replace(contact=contact)
                test_leaves,_=jax.tree_util.tree_flatten(test_state)
                test_inputs=[test_leaves[i] for i in live]
                test_expected=jax.jit(lambda state:constraint.make_constraint(model,state),backend='cpu')(test_state)
                test_result=jax.jit(constraint_program,backend='cpu')(*test_inputs)
                test_errors={name:float(abs(value-getattr(test_expected,name)[rows]).max())
                             for name,value in zip(output_fields,test_result)}
                for name,value in zip(output_fields,test_result):
                    # Deliberate deep-overlap fixtures have large acceleration
                    # targets; compare relative FP32 error as well as absolute.
                    np.testing.assert_allclose(value,getattr(test_expected,name)[rows],rtol=1e-6,atol=1e-5,
                                               err_msg=f'{group["id"]} {name}')
                for name in ('efc_J','efc_aref'):assert not np.any(np.asarray(getattr(test_expected,name)[omitted]))
                prefix=directory/f'constraints-contact-{group["id"]}'
                np.savez(str(prefix)+'-inputs.npz',**{str(i):np.asarray(x) for i,x in zip(live,test_inputs)})
                np.savez(str(prefix)+'-reference.npz',**{name:np.asarray(x) for name,x in zip(output_fields,test_result)})
                contact_cases.append({'group':group['id'],'prefix':prefix.name,'errors':test_errors,
                                      'acceptance':'Selected full/compact arrays: rtol 1e-6, atol 1e-5; omitted J/target exactly zero',
                                      'scope':'Static contact-array constraint equivalence; no dynamics/task success'})
            compiled=jax.jit(newton_program,backend='cpu');cases=[]
            for case in range(6):
                values=list(newton_inputs)
                if case==1:values[0]=values[0].at[0].add(25.)
                if case==2:
                    payload=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'payload');d.xfrc_applied[payload,0]=25.
                    mujoco.mj_forward(m,d)
                    with jax.default_device(cpu):
                        forced_full=complete_contact_metadata(model,mjx.put_data(m,d))
                        forced,_,_=subset_state(forced_full,groups)
                        forced=jax.jit(lambda x:constraint.make_constraint(model,x),backend='cpu')(forced)
                    values=[forced.qacc_smooth,forced.qM,forced.qfrc_smooth,forced.qacc_smooth,forced.contact.friction,
                            forced.efc_J,forced.efc_D,forced.efc_aref]
                ground_contacts=0
                if case>=3:
                    ground=mujoco.MjData(m)
                    for name in ('qpos','qvel','ctrl'):getattr(ground,name)[:]=initial[name]
                    for _ in range(32):mujoco.mj_step(m,ground)
                    if case==5:
                        payload=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'payload')
                        ground.xfrc_applied[payload,0]=25.
                    mujoco.mj_forward(m,ground)
                    with jax.default_device(cpu):
                        raw=mjx.put_data(m,ground)
                        grounded,ground_contacts=place_c_contacts(raw,full,ground,groups)
                        chosen,_,_=subset_state(grounded,groups)
                        chosen=jax.jit(lambda x:constraint.make_constraint(model,x),backend='cpu')(chosen)
                        all_rows=jax.jit(lambda x:constraint.make_constraint(model,x),backend='cpu')(grounded)
                    assert ground_contacts>0,'Ground case must actually load foot-ground rows'
                    for name in ('efc_J','efc_aref'):
                        assert not np.any(np.asarray(getattr(all_rows,name))[omitted]),name
                    values=[chosen.qacc_smooth,chosen.qM,chosen.qfrc_smooth,chosen.qacc_smooth,chosen.contact.friction,
                            chosen.efc_J,chosen.efc_D,chosen.efc_aref]
                    if case==4:values[0]=values[0].at[0].add(25.)
                    if case==3:
                        ground_leaves,_=jax.tree_util.tree_flatten(grounded)
                        ground_inputs=[ground_leaves[i] for i in live]
                        ground_result=jax.jit(constraint_program,backend='cpu')(*ground_inputs)
                        ground_errors={}
                        for name,value in zip(output_fields,ground_result):
                            expected_value=getattr(all_rows,name)[rows]
                            np.testing.assert_allclose(value,expected_value,rtol=1e-6,atol=1e-5)
                            ground_errors[name]=float(abs(value-expected_value).max())
                        prefix=directory/'constraints-contact-g5'
                        np.savez(str(prefix)+'-inputs.npz',**{str(i):np.asarray(x) for i,x in zip(live,ground_inputs)})
                        np.savez(str(prefix)+'-reference.npz',**{name:np.asarray(x) for name,x in zip(output_fields,ground_result)})
                        contact_cases.append(dict(group='g5',prefix=prefix.name,errors=ground_errors,
                            actual_ground_sphere_contacts=ground_contacts,scene_steps=32,
                            scope='Actual C32-step loaded feet plus payload, full vs compact constraint arrays'))
                    np.savez(directory/f'ground-state-{case}.npz',qpos=ground.qpos,qvel=ground.qvel,
                        geom=ground.contact.geom,dist=ground.contact.dist,pos=ground.contact.pos,frame=ground.contact.frame)
                    c_qacc=ground.qacc
                else:c_qacc=d.qacc
                np.savez(directory/f'newton-inputs-{case}.npz',**{str(i):np.asarray(x) for i,x in enumerate(values)})
                for count in range(50):
                    outputs=compiled(*values);values[0]=outputs[0]
                    if int(outputs[3]):break
                else:raise AssertionError('Compact Newton did not converge')
                error=float(abs(outputs[0]-c_qacc).max())
                assert np.allclose(outputs[0],c_qacc,rtol=1e-4,atol=1e-2),error
                expanded=jax.jit(expand_program,backend='cpu')(outputs[1])[0]
                np.testing.assert_array_equal(expanded[rows],outputs[1]);assert not np.any(np.asarray(expanded)[omitted])
                np.savez(directory/f'newton-reference-{case}.npz',**{str(i):np.asarray(x) for i,x in enumerate(outputs)},c_qacc=c_qacc)
                cases.append({'case':case,'iterations':count+1,'max_c_qacc_error':error,
                    'scene_steps':32 if case>=3 else 8,'active_ground_sphere_contacts':ground_contacts})
            np.savez(directory/'constraints-inputs.npz',**{str(i):np.asarray(x) for i,x in zip(live,constraint_inputs)})
            np.savez(directory/'constraints-reference.npz',**{name:np.asarray(value) for name,value in zip(output_fields,result)})
            np.savez(directory/'metadata.npz',friction=np.asarray(compact.contact.friction))
            write_json(directory/'reference.json',{**contract,'passed':True,'constraint_errors':errors,'omitted_jacobian_and_target_exactly_zero':True,
                      'contact_cases':contact_cases,'cases':cases,'scope':'CPU full-model vs compact storage equivalence; no NPU/task acceptance'})
            sealed=read_json(directory/'reference.json');sealed.update(inputs_sha256=sources(),
                fixtures_sha256={p.name:digest(p) for p in directory.glob('*.npz')})
            write_json(directory/'reference.json',sealed)
            print('REFERENCE',errors,cases,flush=True)
    finally:
        if lock:lock.close()


def run_native(constraint_repeats=1):
    checked_export()
    os.environ['TT_VISIBLE_DEVICES']='0'
    import torch
    torch.set_num_threads(1)
    import ttnn
    from .decplm_world import Program
    from .generated_runtime import device_only
    root=DATA/'decplm';directory=target();contract=read_json(directory/'contract.json')
    report={**contract,'component':'compact-contacts','runtime':'0.79.0','state':'running','passed':False,'cases':[]}
    path=directory/'native.json'
    if path.exists():raise FileExistsError('Preserve previous adaptive native proof')
    report.update(adapter_sha256=digest(__file__),reference_sha256=digest(directory/'reference.json'),export_sha256=digest(directory/'export.json'))
    device=None
    with device_lock_path().open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            write_json(path,report)
            sys.path.insert(0,str(directory/'constraints/codegen/graph_0'));import utils
            device=utils.DeviceGetter.get_device((1,1),fabric_config=ttnn.FabricConfig.DISABLED)
            programs={name:Program(directory/name/'codegen/graph_0',utils) for name in ('constraints','newton','expand')}
            report['graphs_sha256']={name:program.graph_sha256 for name,program in programs.items()}
            def upload(value):
                return ttnn.from_torch(torch.from_numpy(np.asarray(value)),dtype=ttnn.int32 if value.dtype.kind in 'iu' else ttnn.float32,
                                      layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
            source=np.load(directory/'constraints-inputs.npz')
            values=[upload(source[str(i)]) for i in contract['input_leaves']]
            with device_only(utils):result=programs['constraints'](values)
            reference=np.load(directory/'constraints-reference.npz');errors={}
            actuals={name:ttnn.to_torch(tensor).numpy() for name,tensor in zip(contract['outputs'],result)}
            np.savez(directory/'constraints-actual.npz',**actuals)
            for name,tensor in zip(contract['outputs'],result):
                value=actuals[name];errors[name]=float(abs(value-reference[name]).max())
                assert np.allclose(value,reference[name],rtol=1e-4,atol=1e-4),(name,errors[name])
            report['constraint_errors']=errors
            report['contact_cases']=[]
            reference_report=read_json(directory/'reference.json',{})
            if reference_report.get('groups')!=contract['groups']:raise RuntimeError('Compact reference group contract is stale')
            for case in reference_report.get('contact_cases',[])*constraint_repeats:
                prefix=directory/case['prefix'];source=np.load(str(prefix)+'-inputs.npz')
                values=[upload(source[str(i)]) for i in contract['input_leaves']]
                with device_only(utils):result=programs['constraints'](values)
                expected=np.load(str(prefix)+'-reference.npz');errors={};actuals={}
                for name,tensor in zip(contract['outputs'],result):
                    actuals[name]=ttnn.to_torch(tensor).numpy()
                    errors[name]=float(abs(actuals[name]-expected[name]).max())
                np.savez(str(prefix)+'-actual.npz',**actuals)
                for name in contract['outputs']:
                    assert np.allclose(actuals[name],expected[name],rtol=1e-4,atol=1e-4),(case['group'],name,errors[name])
                report['contact_cases'].append({**case,'native_errors':errors,'passed':True,'dynamic_cpu_readback_blocked':True})
            groups=read_json(root/'runtime/schema.json')['groups'];selected=[g for g in groups if g['id'] in contract['groups']]
            indices=np.concatenate([np.arange(g['contact_start'],g['contact_stop']) for g in selected])
            rows=np.r_[np.arange(contract['limit_rows']),contract['limit_rows']+(indices[:,None]*3+np.arange(3)).ravel()]
            # Initial Newton cases mostly load ground rows. Fill every row so
            # newly active pad/mesh force addresses cannot hide behind zeros.
            sentinel=np.arange(contract['constraint_rows'],dtype='float32')+1
            with device_only(utils):expanded=programs['expand']([upload(sentinel)])[0]
            expected=np.zeros(contract['full_constraint_rows'],dtype='float32');expected[rows]=sentinel
            np.testing.assert_array_equal(ttnn.to_torch(expanded).numpy(),expected)
            report['all_rows_force_expansion_exact']=True
            for case in range(6):
                source=np.load(directory/f'newton-inputs-{case}.npz');values=[upload(source[str(i)]) for i in range(8)]
                with device_only(utils,allow_control_scalars=True) as flags:
                    for count in range(50):
                        result=programs['newton'](values);values[0]=result[0]
                        if utils.get_scalar_from_tensor(result[3]):break
                    else:raise AssertionError('Compact native Newton did not converge')
                    expanded=programs['expand']([result[1]])[0]
                actual=ttnn.to_torch(result[0]).numpy();force=ttnn.to_torch(result[1]).numpy()
                full_force=ttnn.to_torch(expanded).numpy();reference=np.load(directory/f'newton-reference-{case}.npz')
                np.savez(directory/f'newton-actual-{case}.npz',**{str(i):ttnn.to_torch(x).numpy().copy() for i,x in enumerate(result)},full_force=full_force)
                error=float(abs(actual-reference['c_qacc']).max());assert np.isfinite(actual).all()
                assert np.allclose(actual,reference['c_qacc'],rtol=1e-4,atol=1e-2),error
                expected=np.zeros(contract['full_constraint_rows'],dtype='float32');expected[rows]=force
                np.testing.assert_array_equal(full_force,expected)
                report['cases'].append({'case':case,'iterations':count+1,'max_c_qacc_error':error,
                                        'force_expansion_exact':True,'control_flag_reads':len(flags)})
            from .generated_runtime import RUNTIME_AUDIT_VERSION
            report.update(outputs_sha256={p.name:digest(p) for p in directory.glob('*actual*.npz')})
            report.update(passed=True,state='passed',runtime_audit_version=RUNTIME_AUDIT_VERSION,
                          constraint_fixture_repeats=constraint_repeats,
                          view_safe_deallocation=True,logical_operand_dtypes_normalized=True,physics_cpu_fallback=False)
        except BaseException as error:
            report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
        finally:
            write_json(path,{**report,'checked_at':now()})
            if device is not None:ttnn.close_mesh_device(device)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['reference','export','run','check']);a=p.parse_args()
    directory=target();directory.mkdir(parents=True,exist_ok=True)
    path=directory/'build.json'
    report=dict(state=a.mode,pid=os.getpid(),started_at=now(),task_success=False,speedup_verified=False)
    write_json(path,report)
    try:
        if a.mode=='check':checked_native()
        elif a.mode=='run':run_native()
        else:prepare(a.mode=='export')
        report.update(state='checked',completed_mode=a.mode)
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc());raise
    finally:write_json(path,{**report,'checked_at':now()})
