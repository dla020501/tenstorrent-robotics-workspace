"""Original observations/rewards/events over the continuous native TGS world.

One complete two-robot scene. This profile has a different physical solver and
must not reuse the historical Newton/coupled-drive resume protocol.
"""
from pathlib import Path

import numpy as np

from .storage import DATA, read_json
from .decplm_parameter_world import digest
from .decplm_wrench_env import IntervalTrainingNpuEnv, IntervalRslVecEnv

PROFILE = 'source-tgs-materials-mass-gains-events'


def checked_connected():
    from .decplm_tgs_world import checked_native
    checked_native()
    directory=DATA/'decplm/tgs-island/connected'
    native=read_json(directory/'native.json',{})
    comparison=read_json(directory/'validation.json',{})
    if not (native.get('state')=='native_recorded' and len(native.get('steps',[]))==8
            and native.get('runtime_sha256')==digest(Path(__file__).with_name('decplm_tgs_world.py'))
            and native.get('recorder_sha256')==digest(Path(__file__).with_name('decplm_tgs_connected.py'))
            and comparison.get('passed') and comparison.get('continuous_native_original_scene_physics_verified')
            and len(comparison.get('steps',[]))==8
            and comparison.get('native_report_sha256')==digest(directory/'native.json')
            and comparison.get('audit_source_sha256')==digest(Path(__file__).with_name('decplm_tgs_connected_audit.py'))
            and comparison.get('original_template_source_sha256')==native['recorder_sha256']
            and comparison.get('same_input_source_frames_verified')
            and comparison.get('free_running_source_trajectory_verified')):
        raise ValueError('TGS task requires independently verified current continuous native original-scene physics')
    # The comparison seals all raw physical output files, not just a green flag.
    outputs=comparison.get('outputs_sha256',{})
    if set(outputs)!={s['file'] for s in native['steps']}:
        raise ValueError('TGS task requires sealed continuous native physical outputs')
    for name,sha in outputs.items():
        if Path(name).name!=name or digest(directory/name)!=sha:
            raise ValueError('Continuous TGS physical output changed: '+name)
    expected_inputs={str(directory/name) for name in ('same-state-validation.json','force-diagnostic.json')}
    expected_inputs.update(str(Path(__file__).with_name(name)) for name in (
        'decplm_tgs_connected.py','decplm_tgs_same_state_audit.py','decplm_tgs_force_diagnostic.py'))
    if set(comparison.get('audit_inputs_sha256',{}))!=expected_inputs:
        raise ValueError('TGS task requires both complete source-comparison input closures')
    for name,sha in comparison['audit_inputs_sha256'].items():
        if digest(name)!=sha:raise ValueError('Continuous TGS comparison input changed: '+name)
    return comparison


def pair_force_observations(world,contact_body):
    """Read solved native impulses and transform them into pair force sensors.

    This host observation reduction does not solve contacts or update physics.
    It retains body-pair filters; net force on a body cannot replace those.
    """
    result={};body_total=np.zeros((54,3),np.float64)
    read=lambda x:world.ttnn.to_torch(x).numpy().copy()
    for item in world.last_prepared:
        p=item['values']
        normal=read(item['normal']);friction=read(item['friction'])
        direction=read(p[1]);normal_valid=read(p[2]);friction_rows=read(p[3]);friction_valid=read(p[4])
        impulse=np.sum(direction*(normal*normal_valid)[:,:,None],axis=(0,1))
        impulse+=np.sum(friction_rows[:,:,:,:3]*friction[:,:,:,None]*friction_valid[:,:,None,None],axis=(0,1,2))
        force=impulse.astype(np.float64)/.005
        first,second=map(int,contact_body[item['info']['start']][::-1])
        body_total[first]+=force;body_total[second]-=force
        key=(min(first,second),max(first,second))
        result[key]=result.get(key,np.zeros(3,np.float64))+(force if first==key[0] else -force)
    actual=world.read(('contact_body_force',))['contact_body_force']
    np.testing.assert_allclose(body_total,actual,rtol=1e-3,atol=1e-3,
        err_msg='Filtered pair force observation disagrees with actual native body impulses')
    return result


class TgsTrainingNpuEnv(IntervalTrainingNpuEnv):
    def __init__(self,**kwargs):
        checked_connected()
        self.tgs_materials=None
        # Retain the existing original asset/randomization setup while selecting
        # this profile's eager native core factory in its isolated worker.
        from unittest.mock import patch
        from . import decplm_parameter_env as parameter_env
        from .decplm_tgs_world import create_core_world
        with patch.object(parameter_env,'ParameterizedNpuWorld',create_core_world):
            super().__init__(**kwargs)
        try:
            from .decplm_materials import MaterialBuckets
            from .decplm_tgs_world import TgsWorld
            self.tgs_materials=MaterialBuckets(self.model,seed=np.random.SeedSequence([kwargs.get('seed',42),531]))
            self.world=TgsWorld(self.world,self.model,self.tgs_materials)
            self.physics_profile=PROFILE
            self.physics_config.update(contact_solver='source TGS rows with generalized impulse coupling',
                material_randomization_integrated=True,
                contact_sensor='Native solved impulses, original body-pair filters, CPU observation reduction',
                complete_physx_tgs_verified=False,original_isaac_parameter_binding_verified=False,
                strict_all_joint_speed_bounds_verified=False,original_domain_randomization_verified=False,
                checkpoint_resume_supported=False,batched_physics_supported=False)
        except BaseException:
            self.close()
            raise

    def _contacts(self,e):
        if not hasattr(self.world,'last_prepared'):
            return super()._contacts(e)
        pairs=pair_force_observations(self.world,self.contact_body)
        forces=np.zeros(2);self_contact=np.zeros(2,dtype=bool)
        sensor_names={'ContactPad','Link4','Link5'}
        target_names={'base','Head_upper','Head_lower','RR_thigh','RL_thigh','FR_thigh','FL_thigh'}
        for agent,pad in enumerate(self.pad_ids):
            forces[agent]=np.linalg.norm(pairs.get(tuple(sorted((int(pad),int(self.box_id)))),np.zeros(3)))
            prefix=f'robot{agent}/'
            for (first,second),force in pairs.items():
                names=[self.body_names[first],self.body_names[second]]
                if all(name.startswith(prefix) for name in names):
                    a,b=[name[len(prefix):] for name in names]
                    if ((a in sensor_names and b in target_names) or (b in sensor_names and a in target_names)) and np.linalg.norm(force)>=.1:
                        self_contact[agent]=True
        self.contact_history[e].append(forces)
        self.self_collision_history[e].append(self_contact)
        self.contact_forces[e]=forces

    def property_metadata(self):
        data=super().property_metadata()
        if self.tgs_materials is not None:
            data['materials']=self.tgs_materials.snapshot()
            data['tgs_runtime']=self.world.runtime_metadata()['tgs_runtime']
        return data


class TgsRslVecEnv(IntervalRslVecEnv):
    """The existing original runner protocol, including interval reset ordering."""
    def __init__(self,env=None,**kwargs):
        super().__init__(env=env if env is not None else TgsTrainingNpuEnv(**kwargs))


class LearnedTgsNpuEnv(TgsTrainingNpuEnv):
    """Selected actual learned upper checkpoint, executed eagerly on the NPU."""
    def __init__(self,policy_training_run,**kwargs):
        from .decplm_dynamic_policy import resolve_policy
        from .decplm_world import Program
        descriptor,model,parameters,training=resolve_policy(DATA/'decplm',policy_training_run)
        self.policy_override=descriptor;self.policy_training=training;self.learned_calls=0;self.learned_program=None
        super().__init__(**kwargs)
        try:
            before=self.world.read(('time','qpos','qvel'))
            program=Program(DATA/'decplm/dynamic-policy/codegen/graph_0',self.world.utils)
            observations=self.observations()[0].reshape(2,52).astype(np.float32)
            from .generated_runtime import device_only
            with device_only(self.world.utils):
                program.prepare_trace([self.world.upload(observations),self.world.upload(parameters)],self.world.device)
            self.learned_program=program
            actual=self.world.ttnn.to_torch(self.learned_action(observations)).numpy().copy()
            import torch
            with torch.no_grad():expected=model.actor(torch.from_numpy(observations)).numpy().copy()
            np.testing.assert_allclose(actual,expected,atol=1e-4,rtol=1e-4)
            self.loaded_inference=dict(passed=True,max_error=float(abs(actual-expected).max()),
                scope='Selected learned checkpoint checked once at initialization; runtime upper and lower inference native TTNN')
            after=self.world.read(('time','qpos','qvel'))
            if any(not np.array_equal(before[k],after[k]) for k in before):
                raise RuntimeError('Learned TGS policy attachment changed the physical state')
            self.world.owner.policy_override=dict(descriptor)
        except BaseException:
            self.close()
            raise

    def learned_action(self,observations):
        from .generated_runtime import device_only
        program=self.learned_program
        value=program.host_input(0,np.asarray(observations,dtype=np.float32),self.world.torch)
        with device_only(self.world.utils):output=program([value,program.input_slots[1]])[0]
        self.learned_calls+=1
        return output

    def policy_step(self):
        actor,_=self.observations()
        return self.step(self.learned_action(actor.reshape(2,52)))

    def policy_metadata(self):
        return dict(policy_override=dict(self.policy_override),policy_backend='native-ttnn',
            upper_forward_calls=self.learned_calls,loaded_checkpoint_inference=self.loaded_inference,
            graph_sha256=self.learned_program.graph_sha256,trace_replays=self.learned_program.replays,
            training_physics_configuration=self.policy_training.get('physics_configuration'),
            physics_state_unchanged_during_attachment=True)
