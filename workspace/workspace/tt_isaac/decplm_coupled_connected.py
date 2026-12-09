"""Connected original-model evidence for the coupled implicit-drive backend.

Recording alone never passes the connected gate: independent preprocessing and
force/position reference comparison are required in a separate CPU phase.
"""
import argparse
import os
import time

import numpy as np

from .storage import DATA,now,write_json,read_json


def record(steps):
    if os.environ.get('TT_ISAAC_COUPLED_DRIVES')!='1':raise ValueError('Explicitly select the coupled backend')
    from .decplm_world import NpuWorld
    from .decplm_rsl import native_physics_only
    root=DATA/'decplm';directory=root/'coupled-drive/connected';directory.mkdir(exist_ok=True)
    path=directory/'native.json';world=None;started=time.perf_counter()
    report={'state':'running','pid':os.getpid(),'passed':False,'task_success':False,'steps':[],
            'physics_cpu_fallback':False,'scope':'Connected full original model; recorded native physics, independent CPU comparison still required'}
    write_json(path,report)
    try:
        world=NpuWorld();report['prepare_seconds']=time.perf_counter()-started
        spec=read_json(root/'coupled-drive/reference.json')['drive_specification']
        arm=np.asarray(spec['dofs']);maximum=np.asarray(spec['maximum'])
        dofs=np.asarray(world.coupled_solver.contract['dofs']);limits=np.asarray(world.coupled_solver.contract['limits_rad_s'])
        for index in range(steps):
            before=world.read(('time','qpos','qvel','ctrl'))
            with native_physics_only():info=world.step()
            after=world.read(('time','qpos','qvel','qacc','qacc_warmstart','qfrc_actuator','qfrc_constraint',
                              'qM','qfrc_smooth','contact.dist','contact.pos','contact.frame'))
            values={**{'before.'+k:v for k,v in before.items()},**after}
            values.update({'prepare.input.'+str(i):world.ttnn.to_torch(v).numpy().copy()
                           for i,v in enumerate(world.coupled_solver.programs['prepare'].input_slots)})
            values.update({'constraint.'+str(i):world.ttnn.to_torch(v).numpy().copy()
                           for i,v in enumerate(world.compact.programs['constraints'].output_slots)})
            values.update({'line.output.'+str(i):world.ttnn.to_torch(v).numpy().copy()
                           for i,v in enumerate(world.coupled_solver.programs['line'].output_slots)})
            filename=f'step-{index}.npz';np.savez(directory/filename,**values)
            torque=float(np.max(abs(after['qfrc_actuator'][arm])-maximum))
            speed=float(np.max(abs(after['qvel'][dofs])-limits))
            finite=all(np.isfinite(v).all() for v in values.values())
            entry={**info,'file':filename,'max_motor_torque_excess_Nm':torque,
                   'max_speed_excess_rad_s':speed,'finite':finite}
            report['steps'].append(entry);write_json(path,report);print('CONNECTED_COUPLED_NATIVE',entry,flush=True)
            if not finite or torque>1e-5 or speed>5e-6:raise AssertionError(entry)
        report.update(state='native_recorded',runtime=world.runtime_metadata(),independent_comparison_pending=True)
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
    finally:
        write_json(path,{**report,'checked_at':now(),'wall_seconds':time.perf_counter()-started})
        if world is not None:world.close()


def compare():
    os.environ['JAX_PLATFORMS']='cpu'
    import hashlib
    import jax
    import jax.numpy as jp
    import mujoco
    from mujoco import mjx
    from .decplm_broadphase import metadata
    from .decplm_compact import subset_state
    from .jax_implicit_drive import specification
    from .jax_velocity_limits import source_limits
    from .jax_box_projection import functions as box_functions
    from .jax_coupled_drive import functions,POLICY
    from .jax_manifold import POLICY as MANIFOLD_POLICY
    root=DATA/'decplm';directory=root/'coupled-drive/connected'
    native=read_json(directory/'native.json',{})
    if native.get('state')!='native_recorded':raise ValueError('Connected native recording did not finish')
    if len(native['steps'])<8:raise ValueError('Connected gate requires at least8 original physical steps')
    m=mujoco.MjModel.from_binary_path(str(root/'scene-mjx.mjb'));d=mujoco.MjData(m)
    model=mjx.put_model(m);full=mjx.make_data(m);contact,groups,_=metadata(model,full)
    identifiers=read_json(root/'compact/contract.json')['groups']
    selected_groups=[g for g in groups if g['id'] in identifiers]
    state,selected,_=subset_state(full.replace(contact=contact),selected_groups)
    spec=specification(m);dofs,limits,_=source_limits(m)
    programs={name:jax.jit(fn,backend='cpu') for name,fn in functions(model,state,spec,dofs,limits).items()}
    initialize,project=box_functions(m.nv,dofs,limits);initialize=jax.jit(initialize);project=jax.jit(project)
    schema=read_json(root/'runtime/schema.json');names=schema['names']
    with np.load(root/'runtime/initial.npz') as archive:
        materials={name:archive[str(names['contact.'+name])][selected].astype('float64')
                   for name in ('solref','solreffriction','solimp','includemargin','friction','geom')}
    nl=state.nl;pairs=materials['geom'].astype('int32');bodies=m.geom_bodyid[pairs]
    report={'state':'running','passed':False,'task_success':False,'steps':[],
            'contact_solver_policy':POLICY,'contact_manifold_policy':MANIFOLD_POLICY,
            'model_sha256':hashlib.sha256((root/'scene-mjx.mjb').read_bytes()).hexdigest(),
            'runtime':native['runtime'],
            'scope':'Connected native steps checked using independent C mass/smooth dynamics, C point Jacobians and signed distances, scalar reference impedance, CPU coupled solve and independent C position integration; not PhysX TGS equivalence'}
    path=directory/'validation.json';write_json(path,report)
    def kbi(solref,solimp,position):
        timeconst,ratio=solref
        if not (int(m.opt.disableflags)&int(mujoco.mjtDisableBit.mjDSBL_REFSAFE)):timeconst=max(timeconst,2*m.opt.timestep)
        minimum,maximum,width,mid,power=solimp
        minimum=np.clip(minimum,mujoco.mjMINIMP,mujoco.mjMAXIMP);maximum=np.clip(maximum,mujoco.mjMINIMP,mujoco.mjMAXIMP)
        x=abs(position)/max(width,mujoco.mjMINVAL)
        y=x**power/mid**(power-1) if x<mid else 1-(1-x)**power/(1-mid)**(power-1)
        impedance=maximum if x>1 else np.clip(minimum+y*(maximum-minimum),minimum,maximum)
        stiffness=1/(maximum*maximum*timeconst*timeconst*ratio*ratio) if solref[0]>0 else -solref[0]/(maximum*maximum)
        damping=2/(maximum*timeconst) if solref[1]>0 else -solref[1]/maximum
        return stiffness,damping,impedance
    try:
        for item in native['steps']:
            saved=np.load(directory/item['file'])
            d.qpos[:]=saved['before.qpos'];d.qvel[:]=saved['before.qvel'];d.ctrl[:]=saved['before.ctrl']
            mujoco.mj_forward(m,d)
            mass=np.empty((m.nv,m.nv));mujoco.mj_fullM(m,mass,d.qM)
            smooth=d.qfrc_smooth.copy()
            mass_error=float(np.linalg.norm(mass-saved['prepare.input.0'])/max(1.,np.linalg.norm(mass)))
            smooth_error=float(np.linalg.norm(smooth-saved['prepare.input.1'])/max(1.,np.linalg.norm(smooth)))
            jac_actual=saved['constraint.0'];weight_actual=saved['constraint.1'];target_actual=saved['constraint.2']
            jac=np.zeros_like(jac_actual,dtype='float64');target=np.zeros_like(target_actual,dtype='float64')
            weight=weight_actual.astype('float64').copy()
            distances=saved['contact.dist'][selected];positions=saved['contact.pos'][selected];frames=saved['contact.frame'][selected]
            active=np.flatnonzero(distances-materials['includemargin']<0)
            weight_error=0.;signed_error=0.
            for ci in active:
                first,second=bodies[ci];j1=np.zeros((3,m.nv));j2=j1.copy()
                mujoco.mj_jac(m,d,j1,None,positions[ci].astype('float64'),int(first))
                mujoco.mj_jac(m,d,j2,None,positions[ci].astype('float64'),int(second))
                rows=slice(nl+3*ci,nl+3*ci+3);jac[rows]=frames[ci].astype('float64')@(j2-j1)
                position=float(distances[ci]-materials['includemargin'][ci])
                inverse=float(m.body_invweight0[first,0]+m.body_invweight0[second,0])
                friction=materials['friction'][ci];inv=np.array([inverse,inverse/m.opt.impratio,inverse/m.opt.impratio*friction[0]**2/friction[1]**2])
                refs=[materials['solref'][ci],*(2*[materials['solreffriction'][ci] if np.any(materials['solreffriction'][ci]) else materials['solref'][ci]])]
                for axis,ref in enumerate(refs):
                    stiffness,damping,impedance=kbi(ref,materials['solimp'][ci],position)
                    address=nl+3*ci+axis
                    target[address]=-damping*(jac[address]@d.qvel)-stiffness*impedance*(position if axis==0 else 0.)
                    weight[address]=1/max(inv[axis]*(1-impedance)/impedance,mujoco.mjMINVAL)
                weight_error=max(weight_error,float(np.max(abs(weight[rows]-weight_actual[rows])/np.maximum(1,abs(weight[rows])))))
            # At this initial-state gate no source joint position limit is active.
            if np.any(jac_actual[:nl]) or np.any(target_actual[:nl]):raise ValueError('Add independent joint-position-limit reference for this connected case')
            for pair in np.unique(pairs[active],axis=0):
                mask=np.all(pairs==pair,axis=1);native_signed=float(np.min(distances[mask]))
                c_signed=float(mujoco.mj_geomDistance(m,d,int(pair[0]),int(pair[1]),1.,None))
                signed_error=max(signed_error,abs(c_signed-native_signed))
            for c in d.contact:
                mask=np.all(pairs==c.geom,axis=1)
                if c.dist<0 and (not np.any(mask) or not np.any(distances[mask]<0)):
                    raise AssertionError('Native geometry missed an independent C contact')
            jac_error=float(np.max(abs(jac-jac_actual)));target_error=float(np.max(abs(target-target_actual)))
            if mass_error>=1e-4 or smooth_error>=1e-4 or jac_error>=1e-4 or target_error>=1e-3 or weight_error>=1e-4 or signed_error>=1e-4:
                raise AssertionError({'mass':mass_error,'smooth':smooth_error,'jac':jac_error,'target':target_error,'weight':weight_error,'signed':signed_error})
            mass=mass.astype('float32');smooth=smooth.astype('float32')
            without,intercept,free=programs['prepare'](mass,smooth,d.qpos.astype('float32'),d.qvel.astype('float32'),d.ctrl.astype('float32'))
            common=[mass,without,free,intercept,materials['friction'].astype('float32'),jac.astype('float32'),weight.astype('float32'),target.astype('float32'),d.qvel.astype('float32')]
            acc=jp.zeros(m.nv,dtype=jp.float32)
            for count in range(50):
                proposed,metric=programs['proposal'](acc,*common);projected,signs=initialize(proposed)
                for inner in range(256):
                    projected,signs,done,_=project(proposed,metric,projected,signs)
                    if bool(done):break
                else:raise AssertionError('Connected CPU projection failed')
                outputs=programs['line'](acc,projected,*common);acc=outputs[0]
                if bool(outputs[4]):break
            else:raise AssertionError('Connected CPU coupled force balance failed')
            velocity=np.asarray(outputs[6],dtype='float64');qpos=d.qpos.copy()
            mujoco.mj_integratePos(m,qpos,velocity,m.opt.timestep)
            q_error=float(np.max(abs(qpos-saved['qpos'])));v_error=float(np.max(abs(velocity-saved['qvel'])))
            entry={'step':item['step'],'independent_mass_relative_error':mass_error,'independent_smooth_force_relative_error':smooth_error,
                   'independent_contact_jacobian_max_error':jac_error,'independent_target_max_error':target_error,
                   'independent_signed_distance_max_error':signed_error,'independent_weight_relative_error':weight_error,
                   'max_reference_position_error':q_error,'max_reference_velocity_error':v_error,
                   'passed':q_error<1e-4 and v_error<1e-3}
            report['steps'].append(entry);write_json(path,report);print('CONNECTED_COUPLED_REFERENCE',entry,flush=True)
            if not entry['passed']:raise AssertionError(entry)
        report.update(state='checked',passed=True,independent_dynamics_and_geometry_verified=True)
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
    finally:write_json(path,{**report,'checked_at':now()})
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['record','compare']);parser.add_argument('--steps',type=int,default=8)
    args=parser.parse_args()
    if not 1<=args.steps<=32:parser.error('Invalid connected check duration')
    record(args.steps) if args.mode=='record' else compare()
