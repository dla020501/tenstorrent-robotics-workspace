"""Keep all model pairs in broadphase; solve only its supported shape groups.

An omitted group must be broadphase-negative at runtime. Its padded constraint
rows are identically zero. This changes storage/work, never contact filtering.
"""
import argparse
import fcntl
import hashlib
import os
import site
import sys
import numpy as np
from .storage import DATA,now,read_json,write_json,device_lock_path


def subset_state(full,groups):
    import jax
    indices=np.concatenate([np.arange(g['contact_start'],g['contact_stop']) for g in groups]).astype('int32')
    rows=np.r_[np.arange(full.nl),full.nl+(indices[:,None]*3+np.arange(3)).ravel()].astype('int32')
    contact=jax.tree_util.tree_map(lambda a:a[indices],full.contact).replace(
        dim=full.contact.dim[indices],efc_address=np.arange(len(indices))*3+full.nl)
    fields=('efc_type','efc_J','efc_pos','efc_margin','efc_frictionloss','efc_D','efc_aref','efc_force')
    compact=full.replace(ncon=len(indices),nefc=len(rows),contact=contact,**{name:getattr(full,name)[rows] for name in fields})
    return compact,indices,rows


def prepare(export=False,identifiers=('g0','g5','g14')):
    os.environ['TT_VISIBLE_DEVICES']='0';os.environ['JAX_PLATFORMS']='tt,cpu' if export else 'cpu'
    directory=DATA/'decplm'/'compact';directory.mkdir(parents=True,exist_ok=True)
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
                fixture=root/'contacts'/alias/'reference-3.npz'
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
            for case in range(3):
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
                np.savez(directory/f'newton-inputs-{case}.npz',**{str(i):np.asarray(x) for i,x in enumerate(values)})
                for count in range(50):
                    outputs=compiled(*values);values[0]=outputs[0]
                    if int(outputs[3]):break
                else:raise AssertionError('Compact Newton did not converge')
                error=float(abs(outputs[0]-d.qacc).max())
                assert np.allclose(outputs[0],d.qacc,rtol=1e-4,atol=1e-2),error
                expanded=jax.jit(expand_program,backend='cpu')(outputs[1])[0]
                np.testing.assert_array_equal(expanded[rows],outputs[1]);assert not np.any(np.asarray(expanded)[omitted])
                np.savez(directory/f'newton-reference-{case}.npz',**{str(i):np.asarray(x) for i,x in enumerate(outputs)},c_qacc=d.qacc)
                cases.append({'case':case,'iterations':count+1,'max_c_qacc_error':error})
            np.savez(directory/'constraints-inputs.npz',**{str(i):np.asarray(x) for i,x in zip(live,constraint_inputs)})
            np.savez(directory/'constraints-reference.npz',**{name:np.asarray(value) for name,value in zip(output_fields,result)})
            np.savez(directory/'metadata.npz',friction=np.asarray(compact.contact.friction))
            write_json(directory/'reference.json',{**contract,'passed':True,'constraint_errors':errors,'omitted_jacobian_and_target_exactly_zero':True,
                      'contact_cases':contact_cases,'cases':cases,'scope':'CPU full-model vs compact storage equivalence; no NPU/task acceptance'})
            print('REFERENCE',errors,cases,flush=True)
    finally:
        if lock:lock.close()





class CompactSystem:
    def __init__(self,world,program_class):
        self.directory=world.directory/'compact';self.contract=read_json(self.directory/'contract.json',{})
        validation=read_json(world.directory/'component-compact-metal.json',{})
        if not validation.get('passed'):raise RuntimeError('Compact contact storage has not passed native validation')
        if validation.get('groups')!=self.contract.get('groups'):
            raise RuntimeError('Compact group contract needs native revalidation')
        from .jax_newton import POLICY as SOLVER_POLICY
        from .jax_manifold import POLICY as MANIFOLD_POLICY
        for key,expected in (('contact_solver_policy',SOLVER_POLICY),('contact_manifold_policy',MANIFOLD_POLICY)):
            if self.contract.get(key)!=expected or validation.get(key)!=expected:
                raise RuntimeError('Compact '+key+' needs native revalidation')
        model_hash=hashlib.sha256((world.directory/'scene-mjx.mjb').read_bytes()).hexdigest()
        if self.contract.get('model_sha256')!=model_hash:raise RuntimeError('Compact model provenance mismatch')
        self.programs={}
        for name in ('constraints','newton','expand'):
            path=self.directory/name/'codegen/graph_0'
            digest=hashlib.sha256((path/'main.py').read_bytes()).hexdigest()
            if digest!=validation.get('graphs_sha256',{}).get(name):raise RuntimeError('Compact graph needs native revalidation: '+name)
            self.programs[name]=program_class(path,world.utils)
        self.friction=world.upload(np.load(self.directory/'metadata.npz')['friction'])

    def jobs(self,world):
        fixture=np.load(self.directory/'newton-inputs-0.npz')
        return [(self.programs['constraints'],[world.state[i] for i in self.contract['input_leaves']]),
                (self.programs['newton'],[world.upload(fixture[str(i)]) for i in range(8)]),
                (self.programs['expand'],[world.upload(np.zeros(self.contract['constraint_rows'],dtype='float32'))])]

    def constraints(self,world,active):
        missing=set(active)-set(self.contract['groups'])
        if missing:raise RuntimeError('Rebuild compact solver to include active groups: '+','.join(sorted(missing)))
        return self.programs['constraints']([world.state[i] for i in self.contract['input_leaves']])


def run_native(constraint_repeats=1):
    os.environ['TT_VISIBLE_DEVICES']='0'
    import torch
    torch.set_num_threads(1)
    import ttnn
    from .decplm_world import Program
    from .generated_runtime import device_only
    root=DATA/'decplm';directory=root/'compact';contract=read_json(directory/'contract.json')
    report={**contract,'component':'compact-contacts','runtime':'0.79.0','state':'running','passed':False,'cases':[]}
    path=root/'component-compact-metal.json';write_json(path,report);device=None
    with device_lock_path().open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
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
            for case in range(3):
                source=np.load(directory/f'newton-inputs-{case}.npz');values=[upload(source[str(i)]) for i in range(8)]
                with device_only(utils,allow_control_scalars=True) as flags:
                    for count in range(50):
                        result=programs['newton'](values);values[0]=result[0]
                        if utils.get_scalar_from_tensor(result[3]):break
                    else:raise AssertionError('Compact native Newton did not converge')
                    expanded=programs['expand']([result[1]])[0]
                actual=ttnn.to_torch(result[0]).numpy();force=ttnn.to_torch(result[1]).numpy()
                full_force=ttnn.to_torch(expanded).numpy();reference=np.load(directory/f'newton-reference-{case}.npz')
                error=float(abs(actual-reference['c_qacc']).max());assert np.isfinite(actual).all()
                assert np.allclose(actual,reference['c_qacc'],rtol=1e-4,atol=1e-2),error
                expected=np.zeros(contract['full_constraint_rows'],dtype='float32');expected[rows]=force
                np.testing.assert_array_equal(full_force,expected)
                report['cases'].append({'case':case,'iterations':count+1,'max_c_qacc_error':error,
                                        'force_expansion_exact':True,'control_flag_reads':len(flags)})
            from .generated_runtime import RUNTIME_AUDIT_VERSION
            report.update(passed=True,state='passed',runtime_audit_version=RUNTIME_AUDIT_VERSION,
                          constraint_fixture_repeats=constraint_repeats,
                          view_safe_deallocation=True,logical_operand_dtypes_normalized=True,physics_cpu_fallback=False)
        except BaseException as error:
            report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
        finally:
            write_json(path,{**report,'checked_at':now()})
            if device is not None:ttnn.close_mesh_device(device)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['reference','export','run']);parser.add_argument('--groups',default='g0,g5,g14')
    parser.add_argument('--constraint-repeats',type=int,default=1)
    args=parser.parse_args()
    if not 1<=args.constraint_repeats<=100:parser.error('Invalid constraint repeat count')
    if args.mode=='run':run_native(args.constraint_repeats)
    else:prepare(args.mode=='export',tuple(args.groups.split(',')))
