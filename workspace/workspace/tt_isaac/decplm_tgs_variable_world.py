"""Continuous native16/1 candidate for the full original two-robot scene.

Task entry must additionally require a new own-state continuous native proof.
This numeric batch deliberately does not claim actual SDK island batching,
inherited Kit settings, recursive articulation ordering or complete Isaac Sim.
"""
from pathlib import Path
import numpy as np

from .storage import DATA,read_json
from .decplm_parameter_world import digest
from .decplm_world import Program,MissingCollisionProgram
from .generated_runtime import device_only
from .decplm_tgs_world import TgsWorld


def checked_native():
    from .decplm_tgs_variable_native import checked_export
    directory,_,_,_,contract=checked_export()
    report=read_json(directory/'native.json',{})
    if not (report.get('passed') and report.get('native_iteration_runtime_verified')
            and report.get('adapter_sha256')==contract['adapter_sha256']
            and report.get('export_contract_sha256')==digest(directory/'native-programs/contract.json')
            and report.get('reference_sha256')==contract['reference_sha256']
            and len(report.get('phase_cases',[]))==5 and all(c.get('passed') for c in report.get('phase_cases',[]))
            and len(report.get('scene_cases',[]))==8
            and {c.get('case') for c in report.get('scene_cases',[])}==set(range(8))):
        raise ValueError('Variable continuous world requires actual complete native16/1 systems')
    graphs={**contract['reused_graphs_sha256'],**{name:p['graph_sha256'] for name,p in contract['programs'].items()}}
    graphs.pop('integrate',None)
    if report.get('graphs_sha256')!=graphs:raise ValueError('Variable native execution used different graphs')
    for case in report['scene_cases']:
        name=case.get('file','')
        if (not case.get('passed') or case.get('position_substeps')!=16 or case.get('velocity_sweeps')!=1
                or not case.get('final_velocity_phase_pose_motion_clock_drive_unchanged')
                or Path(name).name!=name or not (directory/'native-outputs'/name).is_file()
                or digest(directory/'native-outputs'/name)!=case.get('output_sha256')):
            raise ValueError('Variable native frame evidence changed')
    return directory,contract


class VariableTgsWorld(TgsWorld):
    def __init__(self,base,model,materials):
        directory,contract=checked_native()
        super().__init__(base,model,materials)
        self.variable_directory=directory;self.variable_contract=contract
        self.variable_programs={name:Program(directory/f'native-programs/{name}/codegen/graph_0',base.utils)
            for name in contract['programs']}
        self.variable_calls={name:0 for name in self.variable_programs}
        self.velocity_sweeps=0
        counts=base.upload(np.array([16,1],np.float32))
        with device_only(base.utils):
            self.phases=[self.variable_call('phase',[counts,self.total_dt,base.upload(np.array(i,np.float32))]) for i in range(17)]
        self.config=base.upload(np.array([.005,.005/16,.5,-.5,.04,0.,.04,.025],np.float32))
        schema=base.schema
        with np.load(DATA/'decplm/runtime/initial.npz') as a:pairs=a[str(schema['names']['contact.geom'])].astype(np.int32)
        keys=np.unique(pairs,axis=0)
        for info,key in zip(self.managers,keys):
            config=np.array([.005,.005/16,.5,-.5,sum(self.offset[key]),0.,.04,.025],np.float32)
            info['config']=base.upload(config)

    def variable_call(self,name,args):
        outputs=self.variable_programs[name]([args[i] for i in self.variable_contract['programs'][name]['input_selection']])
        self.variable_calls[name]+=1
        return outputs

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
                if control[1]:
                    settings=[self.variable_call('contact_settings',[p[11],self.phases[i][2]])[0] for i in (0,16)]
                    prepared.append(dict(info=info,values=p,settings=settings,normal=self.zero_normal,friction=self.zero_friction,broken=self.zero_broken))
            joint=self.call('joint_prepare',[inertia[0],inertia[3],base.get('qpos'),base.get('ctrl'),base.arm_stiffness,base.arm_damping,self.config])
            qpos=base.get('qpos');clock=base.get('time');motion=self.zero54
            drive=self.zero36;low=self.zero36;high=self.zero36;contact_impulse=self.zero54;joint_impulse=self.zero54;body_impulse=self.zero_body
            for substep in range(17):
                phase=self.phases[substep]
                for item in prepared:
                    p=item['values']
                    result=self.call('manager',[velocity,inertia[0],p[10],*p[:7],item['normal'],item['friction'],motion,item['settings'][int(substep>=16)],phase[1]])
                    velocity=result[0];item.update(normal=result[1],friction=result[2],broken=result[3])
                    contact_impulse=tt.add(contact_impulse,result[4])
                    body_impulse=self.call('accumulate_spatial',[body_impulse,result[5],item['info']['body_ids']])[0]
                    self.manager_solves+=1
                delta=self.call('joint_motion',[motion])[0]
                result=self.call('joint',[velocity,inertia[0],*joint[:6],delta,drive,low,high,phase[3]])
                velocity,drive,low,high=result[:4];joint_impulse=tt.add(joint_impulse,result[4])
                qpos,clock,motion=self.variable_call('advance',[qpos,velocity,clock,motion,phase[0]])
                if substep<16:self.position_substeps+=1
                else:self.velocity_sweeps+=1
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
        return dict(step=base.steps,active_groups=active,position_substeps=16,velocity_sweeps=1,contact_managers=len(prepared),
            manager_solves=17*len(prepared),newton_iterations=0,solver_iteration_kind='TGS source-row16/1 numeric batch',control_reads=len(reads))

    def runtime_metadata(self):
        result=super().runtime_metadata()
        result['contact_solver_policy']='source-tgs-variable16-1-numeric-batch'
        runtime=result['tgs_runtime']
        runtime.update(position_iterations=16,velocity_iterations=1,velocity_sweeps=self.velocity_sweeps,
            variable_program_calls=dict(self.variable_calls),minimum_component_scheduling_verified=False,
            native_variable_systems_verified=True,continuous_variable_runtime_verified=False,
            base_runtime_adapter_sha256=runtime['runtime_adapter_sha256'],runtime_adapter_sha256=digest(__file__))
        result['variable_tgs_graphs_sha256']={name:p.graph_sha256 for name,p in self.variable_programs.items()}
        return result
