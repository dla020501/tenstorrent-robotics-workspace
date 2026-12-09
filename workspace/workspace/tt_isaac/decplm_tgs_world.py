"""Continuous native TGS-style contact/motor runtime for the original scene.

Wraps the existing original-model core and native narrow phases. All dynamic
physics remains on device; the host dispatches binary broadphase/manager bits.
SDK recursive ordering, parameter binding and speculative witness completeness
remain explicit fidelity limits until independently established.
"""
from pathlib import Path

import numpy as np

from .storage import DATA,read_json
from .decplm_parameter_world import digest
from .decplm_world import Program,MissingCollisionProgram
from .generated_runtime import device_only


def checked_collision_adapters():
    result={};root=DATA/'decplm'
    for path in root.glob('component-contact-*-compact-metal.json'):
        value=read_json(path,{})
        if not value.get('passed') or not value.get('large_repeat_adapter_sha256'):continue
        group=value['group'];graph=root/f'contacts/{group}/codegen/graph_0/main.py'
        if (value['large_repeat_adapter_sha256']!=digest(Path(__file__).with_name('large_repeat_runtime.py'))
                or value.get('compact_edge_selection_sha256')!=digest(Path(__file__).with_name('jax_compact_edge_selection.py'))
                or value.get('graph_sha256')!=digest(graph)):
            raise ValueError('Original collision layout/compact-edge proof changed: '+group)
        result[group]=value
    return result


def create_core_world(model,leg_stiffness,leg_damping):
    """Prepare native fixed slots without capturing the unused legacy solver.

    The TGS wrapper executes these programs eagerly and releases legacy traces
    in all cases. Omitting capture avoids rebuilding scratch that is discarded.
    """
    from .decplm_parameter_world import ParameterizedNpuWorld
    adapters=checked_collision_adapters()
    class EagerCoreWorld(ParameterizedNpuWorld):
        def prepare_traces(self):
            if getattr(self,'properties_ready',False):
                from .large_repeat_runtime import install
                for group in adapters:
                    if group not in self.collisions:
                        self.collisions[group]=Program(self.directory/f'contacts/{group}/codegen/graph_0',self.utils)
                    install(self.collisions[group].module)
                if adapters:self.prepare_contact_assembly()
            return super().prepare_traces()
        def capture_programs(self):
            self.deferred_trace_captures=getattr(self,'deferred_trace_captures',0)+1
    return EagerCoreWorld(model,leg_stiffness,leg_damping)


def checked_native():
    checked_collision_adapters()
    from . import decplm_tgs_island_native as native
    directory,reference=native.checked()
    contract=read_json(directory/'native-programs/contract.json',{});result=read_json(directory/'native.json',{})
    if not (contract.get('state')=='exported' and contract.get('adapter_sha256')==digest(native.__file__)
            and contract.get('reference_sha256')==digest(directory/'reference.json')
            and result.get('passed') and result.get('native_coupled_original_scene_systems_verified')
            and result.get('reference_sha256')==contract['reference_sha256'] and len(result.get('scene_cases',[]))==8
            and len(contract.get('programs',{}))==15):
        raise ValueError('Continuous TGS runtime requires completed current native full-scene coupled gates')
    for name,info in contract['programs'].items():
        if digest(directory/f'native-programs/{name}/codegen/graph_0/main.py')!=info['graph_sha256']:
            raise ValueError('Coupled TGS runtime graph changed: '+name)
    for case in result['scene_cases']:
        if not case.get('passed') or digest(directory/'native-outputs'/case['file'])!=case['output_sha256']:
            raise ValueError('Coupled TGS native frame evidence changed')
    return directory,contract,reference


class TgsWorld:
    """Full 54-DoF physics with native contacts, materials and impulse solve."""
    def __init__(self,base,model,materials):
        directory,contract,_=checked_native()
        from .decplm_material_native import checked_reference as checked_materials
        _,material_dir,_=checked_materials()
        material_native=read_json(material_dir/'native.json',{})
        if not material_native.get('native_material_and_projection_operators_verified'):
            raise ValueError('Require actual native material combination')
        if (model.nbody,model.ngeom,model.nv,model.nu)!=(54,118,54,36):raise ValueError('Require complete original model')
        before=base.read(('time','qpos','qvel'))
        self.base=base;self.model=model;self.directory=directory;self.contract=contract
        self.owner=base.base if hasattr(base,'base') else base
        # Release captured scratch before new long-lived solver buffers exist.
        # Existing fixed input/output slots continue executing native eagerly.
        base.release_traces()
        self.programs={name:Program(directory/f'native-programs/{name}/codegen/graph_0',base.utils)
                       for name in contract['programs']}
        self.calls={name:0 for name in self.programs};self.position_substeps=0;self.manager_solves=0;self.prepared_managers=0
        self.last_prepared=[];self.cookies={};self.control_reads=0;self.material_state=materials.snapshot()
        self.material_program=Program(material_dir/'native-programs/combine/codegen/graph_0',base.utils)
        material_contract=read_json(material_dir/'native-programs/contract.json')
        selection=material_contract['programs']['combine']['input_selection']
        values=[base.upload(materials.properties),base.upload(materials.modes.astype(np.float32))]
        with device_only(base.utils):self.material_coefficients=self.material_program([values[i] for i in selection])[0]
        root=np.asarray(model.body_rootid);articulation=np.isin(root,[2,28])
        parameters=np.c_[np.where(articulation,.025,0.),np.where(articulation,1.,1e32),np.zeros(54)].astype(np.float32)
        self.parameters=base.upload(parameters);self.cfm_scale=base.upload(parameters[:,0])
        self.offset=np.full(118,.02,np.float32);self.offset[model.geom('payload_box').id]=1e-5
        self.zero54=base.upload(np.zeros(54,np.float32));self.zero36=base.upload(np.zeros(36,np.float32))
        self.zero_normal=base.upload(np.zeros((4,4),np.float32));self.zero_friction=base.upload(np.zeros((4,2,2),np.float32))
        self.zero_cookie=base.upload(np.zeros((32,28),np.float32));self.zero_cookie_valid=base.upload(np.zeros(32,np.float32))
        self.zero_body=base.upload(np.zeros((54,6),np.float32));self.zero_broken=base.upload(np.zeros(4,np.float32))
        self.flags=base.upload(np.array([4.],np.float32));self.total_dt=base.upload(np.array(.005,np.float32))
        self.elapsed=[base.upload(np.array(i*.00125,np.float32)) for i in range(4)]
        self.joint_settings=[base.upload(np.array([.00125,1.,i*.00125,0.],np.float32)) for i in range(4)]
        self.config=base.upload(np.array([.005,.00125,1.,-.5,.04,0.,.04,.025],np.float32))
        self.padding={name:base.upload(value) for name,value in (
            ('distance',np.ones(3,np.float32)),('position',np.zeros((3,3),np.float32)),('frame',np.tile(np.eye(3,dtype=np.float32),(3,1,1))))}
        self.valid={n:base.upload(np.r_[np.ones(n),np.zeros(4-n)].astype(np.float32)) for n in (1,4)}
        schema=base.schema
        with np.load(DATA/'decplm/runtime/initial.npz') as a:pairs=a[str(schema['names']['contact.geom'])].astype(np.int32)
        keys=np.unique(pairs,axis=0);self.managers=[];lookup={tuple(key):i for i,key in enumerate(keys)}
        for i,key in enumerate(keys):
            slots=np.flatnonzero(np.all(pairs==key,axis=1));n=len(slots)
            if n not in (1,4) or not np.array_equal(slots,np.arange(slots[0],slots[0]+n)):
                raise ValueError('Unsupported original contact-manager storage layout')
            body=model.geom_bodyid[key][::-1].astype(np.float32)
            config=np.array([.005,.00125,1.,-.5,sum(self.offset[key]),0.,.04,.025],np.float32)
            self.managers.append(dict(id=i,start=int(slots[0]),stop=int(slots[-1])+1,count=n,
                body_ids=base.upload(body),config=base.upload(config)))
        driver_pairs=np.concatenate([pairs[g['contact_start']:g['contact_stop']:g['slots_per_pair']] for g in schema['groups']])
        self.driver_to_manager=[lookup[tuple(pair)] for pair in driver_pairs]
        self.body_contact_force=base.upload(np.zeros((54,3),np.float32));self.last_broadphase=None
        after=base.read(('time','qpos','qvel'))
        if any(not np.array_equal(value,after[name]) for name,value in before.items()):
            raise RuntimeError('Attaching native TGS physics changed the physical state')

    def __getattr__(self,name):return getattr(self.base,name)

    def call(self,name,args):
        result=self.programs[name]([args[i] for i in self.contract['programs'][name]['input_selection']])
        self.calls[name]+=1;return result

    def contact_inputs(self,info):
        tt=self.base.ttnn;start,stop,n=info['start'],info['stop'],info['count']
        distance=tt.slice(self.base.get('contact.dist'),(start,),(stop,))
        position=tt.slice(self.base.get('contact.pos'),(start,0),(stop,3))
        frame=tt.slice(self.base.get('contact.frame'),(start,0,0),(stop,3,3))
        if n==1:
            distance=self.base.concatenate([distance,self.padding['distance']])
            position=self.base.concatenate([position,self.padding['position']])
            frame=self.base.concatenate([frame,self.padding['frame']])
        coefficients=tt.reshape(tt.slice(self.material_coefficients,(start,0),(start+1,3)),(3,))
        material=self.base.concatenate([coefficients,self.flags])
        contact=self.call('pack',[distance,position,frame,material,info['config']])[0]
        return contact,material

    def step(self):
        base=self.owner;tt=base.ttnn;prepared=[]
        bound=max(len(self.driver_to_manager),len(base.groups))
        with device_only(base.utils,allow_control_vector=bound) as reads:
            if base.actions is not None:
                base.assign(base.names['ctrl'],base.control([base.get('qpos'),base.get('qvel'),*base.actions])[0]);base.program_calls+=1
            old_unscaled=base.get('qvel')
            scaled=self.call('initial_velocity',[old_unscaled]);base.assign(base.names['qvel'],scaled[0]);self.last_scaling=scaled[1]
            initial_velocity=tt.clone(base.get('qvel'))
            for stage in ('kinematics','com_pos','crb','factor_m','transmission'):base.stage(stage)
            inertia=self.call('inertia',[base.get('qLD'),base.get('cdof'),base.get('subtree_com'),base.get('xipos'),base.get('xquat'),self.cfm_scale])
            broad=self.call('broadphase',[base.get('geom_xpos'),base.get('geom_xmat')]);self.last_broadphase=broad
            pair_flags=base.utils.get_control_flags(broad[0]);group_flags=base.utils.get_control_flags(broad[1])
            missing=[g['id'] for g,flag in zip(base.groups,group_flags) if flag and g['id'] not in base.collisions]
            if missing:raise MissingCollisionProgram(missing)
            active=base.assemble_contacts(group_flags)
            for stage in ('fwd_velocity','fwd_actuation','fwd_acceleration'):base.stage(stage)
            initial_smooth=tt.clone(base.get('qfrc_smooth'));initial_actuator=tt.clone(base.get('qfrc_actuator'))
            free=self.call('free',[inertia[0],initial_smooth,base.get('qpos'),initial_velocity,base.get('ctrl'),base.arm_stiffness,base.arm_damping,self.total_dt])
            velocity=free[0]
            ids=sorted({self.driver_to_manager[i] for i,flag in enumerate(pair_flags) if flag})
            for identifier in ids:
                info=self.managers[identifier];contact,material=self.contact_inputs(info)
                selected=self.call('select',[inertia[4],inertia[1],inertia[2],inertia[3],self.parameters,info['body_ids']])
                previous,valid=self.cookies.get(identifier,(self.zero_cookie,self.zero_cookie_valid))
                p=self.call('prepare',[contact,self.valid[info['count']],selected[0],selected[1],selected[2],tt.reshape(selected[3],(2,)),
                    velocity,previous,valid,material,selected[4],info['config']])
                control=base.utils.get_control_flags(p[12])
                if control[0]:raise RuntimeError('Source contact manager exceeded friction-patch capacity')
                if control[1]:prepared.append(dict(info=info,values=p,normal=self.zero_normal,friction=self.zero_friction,broken=self.zero_broken))
            joint=self.call('joint_prepare',[inertia[0],inertia[3],base.get('qpos'),base.get('ctrl'),base.arm_stiffness,base.arm_damping,self.config])
            qpos=base.get('qpos');clock=base.get('time');motion=self.zero54
            drive=self.zero36;low=self.zero36;high=self.zero36;contact_impulse=self.zero54;joint_impulse=self.zero54;body_impulse=self.zero_body
            for substep in range(4):
                for item in prepared:
                    p=item['values']
                    result=self.call('manager',[velocity,inertia[0],p[10],*p[:7],item['normal'],item['friction'],motion,p[11],self.elapsed[substep]])
                    velocity=result[0];item.update(normal=result[1],friction=result[2],broken=result[3])
                    contact_impulse=tt.add(contact_impulse,result[4])
                    body_impulse=self.call('accumulate_spatial',[body_impulse,result[5],item['info']['body_ids']])[0]
                    self.manager_solves+=1
                delta=self.call('joint_motion',[motion])[0]
                result=self.call('joint',[velocity,inertia[0],*joint[:6],delta,drive,low,high,self.joint_settings[substep]])
                velocity,drive,low,high=result[:4];joint_impulse=tt.add(joint_impulse,result[4])
                qpos,clock,motion=self.call('integrate',[qpos,velocity,clock,motion]);self.position_substeps+=1
            cookies={}
            for item in prepared:
                p=item['values'];cookie=self.call('writeback',[p[7],p[9],item['broken']])[0]
                cookies[item['info']['id']]=(cookie,p[8])
            self.cookies=cookies;self.last_prepared=prepared;self.prepared_managers+=len(prepared)
            qacc,constraint,motor,self.body_contact_force=self.call('finalize',[velocity,initial_velocity,contact_impulse,joint_impulse,drive,body_impulse,self.total_dt])
            actuator=tt.add(tt.subtract(initial_actuator,tt.subtract(initial_smooth,free[1])),motor)
            for name,value in [('qpos',qpos),('qvel',velocity),('time',clock),('qacc',qacc),('qacc_warmstart',qacc),
                               ('qfrc_constraint',constraint),('qfrc_actuator',actuator),('qfrc_smooth',tt.add(free[1],motor))]:
                base.assign(base.names[name],value)
        self.control_reads+=sum(len(value) for value in reads);base.steps+=1
        self.last_frame=dict(inverse_mass=inertia[0],initial_velocity=initial_velocity,without=free[1],
            contact_impulse=contact_impulse,joint_impulse=joint_impulse,drive=drive,body_impulse=body_impulse,generalized_motion=motion,
            initial_smooth=initial_smooth,initial_actuator=initial_actuator,jacobian=inertia[1],response=inertia[2],body_cfm=inertia[3],
            com_poses=inertia[4],initial_velocity_scaling=self.last_scaling)
        return dict(step=base.steps,active_groups=active,position_substeps=4,contact_managers=len(prepared),
            manager_solves=4*len(prepared),newton_iterations=0,solver_iteration_kind='TGS source-row generalized impulse sweeps',control_reads=len(reads))

    def reset(self,*args,**kwargs):
        self.cookies={};self.last_prepared=[];self.body_contact_force=self.base.upload(np.zeros((54,3),np.float32))
        return self.base.reset(*args,**kwargs)

    def read(self,names):
        special={'contact_body_force':self.body_contact_force}
        if self.last_broadphase is not None:special.update(tgs_pair_flags=self.last_broadphase[0],tgs_group_flags=self.last_broadphase[1])
        result=self.base.read(tuple(name for name in names if name not in special))
        for name in names:
            if name in special:result[name]=self.base.ttnn.to_torch(special[name]).numpy().copy()
        return result

    def runtime_metadata(self):
        data=self.base.runtime_metadata();data['contact_solver_policy']='source-tgs-rows-generalized-island-prototype'
        data['tgs_runtime']=dict(physical_steps=self.owner.steps,position_substeps=self.position_substeps,manager_solves=self.manager_solves,
            prepared_managers=self.prepared_managers,program_calls=dict(self.calls),binary_dispatch_words=self.control_reads,
            native_inverse_mass=True,native_persistent_patches=True,native_material_combination=True,native_coupled_impulses=True,
            native_contact_sensor_forces=True,solver_graph_trace=False,physics_cpu_fallback=False,
            strict_all_joint_speed_bounds_verified=False,source_velocity_limit_semantics='CFM-soft impulse limits plus source pre-frame articulation velocity scaling',
            original_isaac_parameter_binding_verified=False,speculative_contact_witness_completeness_verified=False,
            collision_adapters={group:dict(graph_sha256=value['graph_sha256'],
                large_repeat_adapter_sha256=value['large_repeat_adapter_sha256'],
                compact_edge_selection_sha256=value['compact_edge_selection_sha256'])
                for group,value in checked_collision_adapters().items()},
            complete_physx_tgs_verified=False,tgs_task_runtime_verified=False,runtime_adapter_sha256=digest(__file__))
        data['tgs_graphs_sha256']={name:program.graph_sha256 for name,program in self.programs.items()}
        return data

    def close(self):self.base.close()
