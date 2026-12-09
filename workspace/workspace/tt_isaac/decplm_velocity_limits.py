"""Compile/validate source joint-speed impulses on the full articulated model."""
import argparse
import hashlib
import os
import numpy as np
from .storage import DATA,ROOT,read_json,write_json,now


def prepare(export=False):
    os.environ['TT_VISIBLE_DEVICES']='0';os.environ['JAX_PLATFORMS']='tt,cpu' if export else 'cpu'
    root=DATA/'decplm';directory=root/'velocity-limits';directory.mkdir(exist_ok=True)
    lock=None
    if export:
        import fcntl,site
        from .storage import device_lock_path
        tmp=directory/f'tmp-{os.getpid()}';tmp.mkdir();os.environ['TMPDIR']=str(tmp)
        site.addsitedir('/opt/venvs/forge/lib/python3.12/site-packages')
        lock=device_lock_path().open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    import jax
    import jax.numpy as jnp
    import mujoco
    from mujoco import mjx
    from .jax_velocity_limits import functions,POLICY,predict_velocity,limited_advance
    from .mjx_partition import DataStage
    model_path=root/'scene-mjx.mjb';m=mujoco.MjModel.from_binary_path(str(model_path))
    if m.na:raise ValueError('Original decPLM speed integration expects stateless actuators')
    programs,dofs,limits=functions(m)
    cpu=jax.devices('cpu')[0]
    if export:
        from .jax_linalg import install_tt_lowerings
        from .jax_mjx_compat import install
        install_tt_lowerings();install()
    initial=np.load(root/'initial.npz');d=mujoco.MjData(m)
    for field in ('qpos','qvel','ctrl'):getattr(d,field)[:]=initial[field]
    mujoco.mj_forward(m,d)
    with jax.default_device(cpu):model=mjx.put_model(m);template=mjx.put_data(m,d)
    prediction=DataStage('predict_velocity',model,template,predict_velocity)
    leaves,_=jax.tree_util.tree_flatten(template)
    live=prediction.inputs
    qvel_index=next(i for i,(path,_) in enumerate(jax.tree_util.tree_flatten_with_path(template)[0])
                     if '.'.join(p.name for p in path)=='qvel')
    output=prediction.outputs.index(qvel_index)
    def predict(*values):return (prediction.function(*values)[output],)
    def advance(time,qpos,velocity,acceleration,constraint_force,impulse,columns):
        state=template.replace(time=time,qpos=qpos,qvel=velocity,qacc=acceleration,qfrc_constraint=constraint_force)
        result=limited_advance(model,state,velocity,impulse,columns,dofs)
        return result.time,result.qpos,result.qvel,result.qacc,result.qfrc_constraint,result.qacc_warmstart
    programs.update(predict=predict,advance=advance)
    contract={'policy':POLICY,'dofs':dofs.tolist(),'limits_rad_s':limits.tolist(),
              'solver_source_sha256':hashlib.sha256((ROOT/'tt_isaac/jax_velocity_limits.py').read_bytes()).hexdigest(),
              'predict_inputs':live,'predict_outputs':[qvel_index],
              'advance_inputs':['time','qpos','qvel','qacc','qfrc_constraint'],
              'advance_outputs':['time','qpos','qvel','qacc','qfrc_constraint','qacc_warmstart'],
              'model_sha256':hashlib.sha256(model_path.read_bytes()).hexdigest(),
              'checked_at':now(),'task_success':False,'integrated':False,
              'scope':'Coupled mass-metric speed projection; simultaneous contact/drive PhysX equivalence unverified'}
    write_json(directory/'contract.json',contract)
    mass=np.zeros((m.nv,m.nv));mujoco.mj_fullM(m,mass,d.qM);mass=mass.astype('float32')
    sample_columns=np.linalg.solve(mass,np.eye(m.nv,dtype='float32')[dofs].T)
    values={'needed':[d.qvel.astype('float32')],'response':[mass],
            'sweep':[d.qvel.astype('float32'),np.zeros(len(dofs),dtype='float32'),sample_columns],
            'predict':[np.asarray(leaves[i]) for i in live],
            'advance':[np.asarray(d.time,dtype='float32'),d.qpos.astype('float32'),d.qvel.astype('float32'),
                       d.qacc.astype('float32'),d.qfrc_constraint.astype('float32'),
                       np.zeros(len(dofs),dtype='float32'),np.zeros((m.nv,len(dofs)),dtype='float32')]}
    if export:
        from tt_jax import codegen_py
        for name,function in programs.items():
            print('EXPORT_SPEED',name,flush=True)
            codegen_py(function,*[jax.device_put(x,jax.devices('tt')[0]) for x in values[name]],
                compiler_options={'optimization_level':0,'math_fidelity':'hifi4','fp32_dest_acc_en':'true'},
                export_path=str(directory/name/'codegen'))
        return
    from scipy.optimize import lsq_linear
    compiled={name:jax.jit(fn,backend='cpu') for name,fn in programs.items()}
    from mujoco.mjx._src import forward
    expected=forward.implicit(model,template)
    predicted=compiled['predict'](*values['predict'])[0]
    np.testing.assert_allclose(predicted,expected.qvel,rtol=1e-6,atol=1e-6)
    no_limit=list(values['advance']);no_limit[2]=np.asarray(predicted)
    actual=compiled['advance'](*no_limit)
    for a,e in zip(actual[:3],(expected.time,expected.qpos,expected.qvel)):
        np.testing.assert_allclose(a,e,rtol=1e-6,atol=1e-6)
    for name,inputs in [('predict',values['predict']),('advance',no_limit)]:
        result=compiled[name](*inputs)
        np.savez(directory/f'{name}-inputs.npz',**{str(i):np.asarray(x) for i,x in enumerate(inputs)})
        np.savez(directory/f'{name}-reference.npz',**{str(i):np.asarray(x) for i,x in enumerate(result)})
    cases=[];rng=np.random.default_rng(15)
    histories=root/'rollouts/policy-e510e9ac5bca4782/states.npz'
    arm=dofs[limits<3]
    poses=[('initial',initial['qpos'],initial['qvel'])]
    if histories.is_file():
        recorded=np.load(histories)
        index=np.unravel_index(np.abs(recorded['qvel'][:,arm]).argmax(),recorded['qvel'][:,arm].shape)[0]
        poses.append(('recorded-speed-excess',recorded['qpos'][index],recorded['qvel'][index]))
    else:
        velocity=np.array(initial['qvel']);velocity[arm[0]]=4.
        poses.append(('static-speed-excess-fixture',initial['qpos'],velocity))
    poses.append(('multiple-active',initial['qpos'],rng.normal(size=m.nv).astype('float32')*5))
    for number,(name,qpos,velocity) in enumerate(poses):
        d.qpos[:]=qpos;d.qvel[:]=velocity;mujoco.mj_forward(m,d)
        mass=np.zeros((m.nv,m.nv));mujoco.mj_fullM(m,mass,d.qM)
        columns=compiled['response'](mass.astype('float32'))[0]
        v=jnp.asarray(velocity,dtype=jnp.float32);impulse=jnp.zeros(len(dofs))
        for count in range(512):
            v,impulse,done,residual=compiled['sweep'](jnp.asarray(velocity,dtype=jnp.float32),impulse,columns)
            if int(done):break
        else:raise AssertionError(('Original-model speed projection did not converge',float(residual)))
        lower=np.full(m.nv,-np.inf);upper=-lower;lower[dofs]=-limits;upper[dofs]=limits
        chol=np.linalg.cholesky(mass).T
        oracle=lsq_linear(chol,chol@velocity,bounds=(lower,upper),method='bvls',tol=1e-13,max_iter=1000)
        if not oracle.success:raise AssertionError('Independent bounded least-squares failed')
        error=float(np.max(abs(np.asarray(v)-oracle.x)))
        np.testing.assert_allclose(v,oracle.x,rtol=2e-4,atol=2e-4)
        assert np.max(np.abs(np.asarray(v)[dofs])-limits)<3e-6
        np.savez(directory/f'case-{number}.npz',mass=mass.astype('float32'),velocity=np.asarray(velocity,dtype='float32'),
                 projected=np.asarray(v),impulse=np.asarray(impulse),columns=np.asarray(columns),oracle=oracle.x)
        advance_inputs=[np.asarray(0.,dtype='float32'),np.asarray(qpos,dtype='float32'),np.asarray(v),
                        d.qacc.astype('float32'),d.qfrc_constraint.astype('float32'),np.asarray(impulse),np.asarray(columns)]
        advanced=compiled['advance'](*advance_inputs)
        oracle_qpos=np.asarray(qpos,dtype='float64').copy()
        mujoco.mj_integratePos(m,oracle_qpos,np.asarray(v,dtype='float64'),m.opt.timestep)
        np.testing.assert_allclose(advanced[1],oracle_qpos,rtol=1e-6,atol=1e-6)
        np.testing.assert_array_equal(advanced[2],np.asarray(v))
        np.savez(directory/f'advance-case-{number}-inputs.npz',**{str(i):x for i,x in enumerate(advance_inputs)})
        np.savez(directory/f'advance-case-{number}-reference.npz',**{str(i):np.asarray(x) for i,x in enumerate(advanced)})
        cases.append({'case':number,'name':name,'sweeps':count+1,'max_oracle_velocity_error':error,
                      'input_max_arm_speed':float(np.max(np.abs(np.asarray(velocity)[arm]))),
                      'output_max_arm_speed':float(np.max(np.abs(np.asarray(v)[arm])))})
        print('CPU_SPEED_CASE',cases[-1],flush=True)
    write_json(directory/'reference.json',{**contract,'passed':True,'cases':cases,
               'original_implicit_without_active_limits_matches':True})


def run():
    os.environ['TT_VISIBLE_DEVICES']='0'
    import fcntl,sys,time
    import torch,ttnn
    from .storage import device_lock_path
    from .decplm_world import Program
    from .generated_runtime import device_only,RUNTIME_AUDIT_VERSION
    torch.set_num_threads(1)
    directory=DATA/'decplm/velocity-limits';reference=read_json(directory/'reference.json')
    if not reference or not reference['passed']:raise ValueError('Source speed references are not prepared')
    contract=read_json(directory/'contract.json')
    for key in ('model_sha256','solver_source_sha256','policy','dofs','limits_rad_s'):
        if contract.get(key)!=reference.get(key):raise ValueError('Joint-speed export/reference mismatch: '+key)
    graph=directory/'needed/codegen/graph_0';sys.path.insert(0,str(graph));import utils
    report={**reference,'passed':False,'state':'running','cases':[],'graphs_sha256':{},
            'runtime_audit_version':RUNTIME_AUDIT_VERSION,'physics_cpu_fallback':False}
    device=None;started=time.perf_counter()
    with device_lock_path().open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            device=utils.DeviceGetter.get_device((1,1),fabric_config=ttnn.FabricConfig.DISABLED)
            def upload(x):return ttnn.from_torch(torch.from_numpy(np.asarray(x).copy()),dtype=ttnn.float32,
                                                layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
            programs={name:Program(directory/name/'codegen/graph_0',utils) for name in ('needed','response','sweep','predict','advance')}
            report['graphs_sha256']={name:p.graph_sha256 for name,p in programs.items()}
            dofs=np.asarray(reference['dofs']);limits=np.asarray(reference['limits_rad_s'])
            for case in reference['cases']:
                number=case['case'];source=np.load(directory/f'case-{number}.npz')
                mass,raw=upload(source['mass']),upload(source['velocity'])
                with device_only(utils,allow_control_scalars=True):
                    needed=bool(utils.get_scalar_from_tensor(programs['needed']([raw])[0]))
                    columns=programs['response']([mass])[0]
                    velocity=raw;impulse=upload(np.zeros(len(dofs),dtype='float32'))
                    for count in range(512):
                        velocity,impulse,done,residual=programs['sweep']([raw,impulse,columns])
                        if utils.get_scalar_from_tensor(done):break
                    else:raise AssertionError('Native speed projection did not converge')
                actual=[ttnn.to_torch(x).numpy().copy() for x in (velocity,impulse,columns,residual)]
                np.savez(directory/f'case-{number}-actual.npz',velocity=actual[0],impulse=actual[1],columns=actual[2],residual=actual[3])
                v,p,r,_=actual
                np.testing.assert_allclose(v,source['oracle'],rtol=3e-4,atol=3e-4)
                assert np.max(np.abs(v[dofs])-limits)<5e-6
                desired=np.zeros(len(v));desired[dofs]=p
                force_error=float(np.linalg.norm(source['mass'].astype('float64')@(v-source['velocity'])-desired)/max(np.linalg.norm(desired),1))
                response_error=float(np.linalg.norm(source['mass'].astype('float64')@r-np.eye(len(v))[:,dofs])/np.sqrt(len(dofs)))
                assert force_error<3e-4 and response_error<3e-4,(force_error,response_error)
                assert needed==bool(np.any(np.abs(source['velocity'][dofs])>limits))
                entry={**case,'needed':needed,'native_sweeps':count+1,'force_balance_relative_error':force_error,
                       'inverse_response_relative_residual':response_error,
                       'max_independent_oracle_error':float(np.max(abs(v-source['oracle']))),
                       'max_speed_excess_rad_s':float(np.max(np.abs(v[dofs])-limits)),
                       'dynamic_cpu_readback_blocked':True}
                report['cases'].append(entry);print('NATIVE_SPEED_CASE',entry,flush=True)
            integration=[('predict','predict'),('advance','advance')]
            integration.extend(('advance',f'advance-case-{case["case"]}') for case in reference['cases'])
            for name,fixture in integration:
                source=np.load(directory/f'{fixture}-inputs.npz');expected=np.load(directory/f'{fixture}-reference.npz')
                inputs=[upload(source[str(i)]) for i in range(len(source.files))]
                with device_only(utils):outputs=programs[name](inputs)
                errors=[]
                for i,tensor in enumerate(outputs):
                    actual=ttnn.to_torch(tensor).numpy();errors.append(float(abs(actual-expected[str(i)]).max()))
                    np.testing.assert_allclose(actual,expected[str(i)],rtol=1e-4,atol=1e-4)
                report[fixture+'_errors']=errors;print('NATIVE_SPEED_INTEGRATION',fixture,errors,flush=True)
            report.update(passed=True,state='passed')
        except BaseException as error:
            report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
        finally:
            report.update(checked_at=now(),wall_seconds=time.perf_counter()-started)
            write_json(directory/'native.json',report)
            if device is not None:ttnn.close_mesh_device(device)


class VelocityLimitSystem:
    def __init__(self,world,program_class):
        self.world=world;self.directory=world.directory/'velocity-limits'
        self.contract=read_json(self.directory/'contract.json');validation=read_json(self.directory/'native.json',{})
        if not validation.get('passed'):raise RuntimeError('Joint-speed programs need native validation')
        if self.contract.get('solver_source_sha256')!=hashlib.sha256((ROOT/'tt_isaac/jax_velocity_limits.py').read_bytes()).hexdigest():
            raise RuntimeError('Joint-speed source changed after export')
        if validation.get('solver_source_sha256')!=self.contract.get('solver_source_sha256'):
            raise RuntimeError('Joint-speed source needs native revalidation')
        import mujoco
        from .jax_velocity_limits import source_limits
        source_model=mujoco.MjModel.from_binary_path(str(world.directory/'scene-mjx.mjb'))
        dofs,limits,_=source_limits(source_model)
        if dofs.tolist()!=self.contract['dofs'] or limits.tolist()!=self.contract['limits_rad_s']:
            raise RuntimeError('Original authored joint-speed settings changed after validation')
        if self.contract['model_sha256']!=hashlib.sha256((world.directory/'scene-mjx.mjb').read_bytes()).hexdigest():
            raise RuntimeError('Joint-speed model changed')
        self.programs={name:program_class(self.directory/name/'codegen/graph_0',world.utils)
                       for name in ('predict','needed','response','sweep','advance')}
        if any(validation['graphs_sha256'].get(name)!=p.graph_sha256 for name,p in self.programs.items()):
            raise RuntimeError('Joint-speed graphs changed after native validation')
        self.nv=world.schema['shapes'][str(world.names['qvel'])][0]
        count=len(self.contract['dofs']);selector=np.eye(self.nv,dtype='float32')[:,self.contract['dofs']]
        self.zero_impulse=world.upload(np.zeros(count,dtype='float32'))
        self.zero_columns=world.upload(np.zeros((self.nv,count),dtype='float32'))
        self.warm_mass=world.upload(np.eye(self.nv,dtype='float32'));self.warm_columns=world.upload(selector)
        self.active_steps=0;self.sweeps=0;self.maximum_sweeps=0

    def jobs(self):
        world=self.world
        inputs=[self.warm_mass if i==world.names['qM'] else world.state[i] for i in self.contract['predict_inputs']]
        return [(self.programs['predict'],inputs),(self.programs['needed'],[world.get('qvel')]),
                (self.programs['response'],[self.warm_mass]),
                (self.programs['sweep'],[world.get('qvel'),self.zero_impulse,self.warm_columns]),
                (self.programs['advance'],[*[world.get(name) for name in self.contract['advance_inputs']],
                                           self.zero_impulse,self.warm_columns])]

    def advance(self):
        world=self.world
        velocity=self.programs['predict']([world.state[i] for i in self.contract['predict_inputs']])[0]
        free_velocity=velocity
        needed=self.programs['needed']([velocity])[0];world.program_calls+=2
        impulse=self.zero_impulse;columns=self.zero_columns
        if world.utils.get_scalar_from_tensor(needed):
            columns=self.programs['response']([world.get('qM')])[0];world.program_calls+=1
            for count in range(512):
                velocity,impulse,done,_=self.programs['sweep']([free_velocity,impulse,columns]);world.program_calls+=1
                if world.utils.get_scalar_from_tensor(done):break
            else:raise RuntimeError('NPU joint-speed impulses did not converge in 512 sweeps')
            self.active_steps+=1;self.sweeps+=count+1;self.maximum_sweeps=max(self.maximum_sweeps,count+1)
        inputs=[world.get(name) if name!='qvel' else velocity for name in self.contract['advance_inputs']]
        outputs=self.programs['advance']([*inputs,impulse,columns]);world.program_calls+=1
        for name,value in zip(self.contract['advance_outputs'],outputs):world.assign(world.names[name],value)

    def metadata(self):
        return {'policy':self.contract['policy'],'active_steps':self.active_steps,'sweeps':self.sweeps,
                'maximum_sweeps':self.maximum_sweeps,'speed_tolerance_rad_s':5e-6,
                'all_actuated_joint_limits_rad_s':self.contract['limits_rad_s'],
                'post_implicit_impulse_projection':True,'simultaneous_physx_contact_drive_equivalence':False}


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['reference','export','run']);args=parser.parse_args()
    if args.mode=='run':run()
    else:prepare(args.mode=='export')
