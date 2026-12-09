"""Full native scene candidate with resolved source200Hz SDK body/shape settings.

Only construction after complete actual native profile evidence is allowed.
Mass/gains/materials remain the original sampled runtime inputs. Full original
Kit equivalence, recursive articulation dynamics and adaptive task success are
not inferred from the installed SDK parameter query or numeric systems.
"""
from pathlib import Path
import numpy as np

from .storage import DATA,ROOT,read_json
from .decplm_parameter_world import digest
from .decplm_world import Program
from .generated_runtime import device_only
from .decplm_tgs_variable_world import VariableTgsWorld
from . import decplm_sdk_parameters as settings


def checked_native(model):
    sdk_dir,sdk,parameters=settings.checked(model)
    directory=DATA/'decplm/tgs-sdk-profile'
    cpu=read_json(directory/'reference.json',{})
    contract=read_json(directory/'native-programs/contract.json',{})
    native=read_json(directory/'native.json',{})
    if not (cpu.get('passed') and cpu.get('cpu_full_sdk_parameter_systems_verified')
            and len(cpu.get('scene_cases',[]))==8 and all(c.get('passed') for c in cpu.get('scene_cases',[]))
            and contract.get('state')=='exported' and contract.get('world_sha256')==digest(__file__)
            and contract.get('reference_sha256')==digest(directory/'reference.json')
            and contract.get('sdk_report_sha256')==digest(sdk_dir/'reference.json')
            and native.get('passed') and native.get('native_parameter_integration_verified')
            and native.get('export_contract_sha256')==digest(directory/'native-programs/contract.json')
            and native.get('reference_sha256')==contract.get('reference_sha256')
            and len(native.get('scene_cases',[]))==8
            and {c.get('case') for c in native.get('scene_cases',[])}==set(range(8))):
        raise ValueError('SDK-settings world requires complete current actual native full-scene profile evidence')
    from .decplm_sdk_tgs_native import checked_export
    *_,verified_contract=checked_export()
    if contract!=verified_contract or native.get('adapter_sha256')!=contract.get('adapter_sha256'):
        raise ValueError('SDK-profile execution adapter changed')
    graphs={**contract['reused_graphs_sha256'],**contract['variable_graphs_sha256'],
        **{name:p['graph_sha256'] for name,p in contract['programs'].items()}}
    graphs.pop('integrate',None)
    if native.get('graphs_sha256')!=graphs:
        raise ValueError('SDK-profile native execution used different graphs')
    if len(native.get('phase_cases',[]))!=5 or not all(c.get('passed') for c in native['phase_cases']):
        raise ValueError('SDK-profile native phase evidence incomplete')
    branches=native.get('payload_branches',{});name=branches.get('file','')
    if (len(native.get('payload_cases',[]))!=64
            or {c.get('case') for c in native['payload_cases']}!=set(range(64))
            or not all(c.get('passed') for c in native['payload_cases'])
            or branches.get('count')!=64 or Path(name).name!=name
            or not (directory/'native-outputs'/name).is_file()
            or digest(directory/'native-outputs'/name)!=branches.get('output_sha256')):
        raise ValueError('SDK-profile native payload boundary evidence incomplete or changed')
    for path,sha in cpu.get('inputs_sha256',{}).items():
        if not Path(path).is_file() or digest(path)!=sha:raise ValueError('SDK-profile numeric inputs changed: '+path)
    if not cpu.get('fixtures_sha256'):raise ValueError('SDK profile numeric outputs are not sealed')
    for name,sha in cpu['fixtures_sha256'].items():
        file=directory/name
        if Path(name).name!=name or not file.is_file() or digest(file)!=sha:
            raise ValueError('SDK profile numeric output changed')
    rigid_source=ROOT/'third_party/PhysX-5.4.2/physx/source/lowleveldynamics/src/DyBodyCoreIntegrator.h'
    if digest(rigid_source)!=cpu.get('rigid_oracle',{}).get('source_sha256'):
        raise ValueError('Pinned rigid damping/cap source changed')
    dependencies={**cpu['rigid_oracle']['foundation_headers_sha256'],
        **cpu['cpp_oracle']['source_rows']['source_sha256'],**cpu['cpp_oracle']['joint_source_sha256']}
    for file,sha in dependencies.items():
        if not Path(file).is_file() or digest(file)!=sha:raise ValueError('SDK-profile original helper/header changed: '+file)
    if set(contract.get('programs',{}))!={'broadphase','rigid_payload'}:
        raise ValueError('SDK profile needs both actual native body and broadphase programs')
    for name,record in contract['programs'].items():
        graph=directory/f'native-programs/{name}/codegen/graph_0/main.py'
        if not graph.is_file() or digest(graph)!=record['graph_sha256']:raise ValueError('SDK profile graph changed: '+name)
    for case in native['scene_cases']:
        name=case.get('file','')
        if (not case.get('passed') or case.get('full_scene_dofs')!=54
                or case.get('position_substeps')!=16 or case.get('velocity_sweeps')!=1
                or not case.get('body_settings_verified') or not case.get('payload_preintegration_verified')
                or not case.get('final_velocity_phase_pose_motion_clock_drive_unchanged')
                or case.get('broadphase_pairs_checked')!=2402 or case.get('broadphase_groups_checked')!=185
                or Path(name).name!=name or not (directory/'native-outputs'/name).is_file()
                or digest(directory/'native-outputs'/name)!=case.get('output_sha256')):
            raise ValueError('SDK-profile actual native output changed')
    return directory,contract,sdk,parameters


class SdkTgsWorld(VariableTgsWorld):
    """New immutable profile; old physical checkpoints cannot use this world."""
    def __init__(self,base,model,materials):
        directory,contract,sdk,parameters=checked_native(model)
        robot=[entry['body'] for entry in sdk['native_model_mapping']['body_mapping'] if entry['body_name']!='payload']
        if np.any(parameters['linear_damping'][robot]) or np.any(parameters['angular_damping'][robot]):
            raise ValueError('Nonzero articulation damping requires source recursive implementation')
        super().__init__(base,model,materials)
        self.sdk_directory=directory;self.sdk_contract=contract;self.sdk_settings=sdk
        self.sdk_programs={name:Program(directory/f'native-programs/{name}/codegen/graph_0',base.utils) for name in contract['programs']}
        self.sdk_calls={name:0 for name in self.sdk_programs}
        self.parameters=base.upload(settings.body_parameters(parameters));self.cfm_scale=base.upload(parameters['cfm_scale'])
        self.sdk_rigid_settings=base.upload(settings.payload_settings(model,parameters))
        self.offset=parameters['contact_offset'].copy();self.sdk_rigid_impulse=None
        self.sdk_current_jacobian=None;self.sdk_current_factor=None
        scene=sdk['resolved_scene']
        config=np.array([.005,.005/16,.5,-scene['bounce_threshold'],0.,0.,scene['friction_offset'],scene['friction_correlation']],np.float32)
        self.config=base.upload(config)
        with np.load(DATA/'decplm/runtime/initial.npz') as a:pairs=a[str(base.schema['names']['contact.geom'])].astype(np.int32)
        for info,pair in zip(self.managers,np.unique(pairs,axis=0)):
            values=config.copy();values[4]=sum(self.offset[pair]);values[5]=sum(parameters['rest_offset'][pair])
            info['config']=base.upload(values)

    def sdk_call(self,name,args):
        outputs=self.sdk_programs[name]([args[i] for i in self.sdk_contract['programs'][name]['input_selection']])
        self.sdk_calls[name]+=1
        return outputs

    def call(self,name,args):
        if name=='broadphase':
            self.calls[name]+=1
            return self.sdk_call(name,args)
        outputs=super().call(name,args)
        if name=='inertia':
            self.sdk_current_factor=args[0];self.sdk_current_jacobian=outputs[1]
        elif name=='free':
            if self.sdk_current_factor is None or self.sdk_current_jacobian is None:
                raise RuntimeError('Payload preintegration requires this actual native frame inertia/Jacobian')
            result=self.sdk_call('rigid_payload',[outputs[0],self.sdk_current_jacobian,self.sdk_current_factor,self.sdk_rigid_settings])
            self.sdk_rigid_impulse=result[2];self.sdk_rigid_before=result[3];self.sdk_rigid_after=result[4]
            return [result[0],outputs[1]]
        return outputs

    def step(self):
        self.sdk_rigid_impulse=None;self.sdk_current_factor=None;self.sdk_current_jacobian=None
        info=super().step()
        if self.sdk_rigid_impulse is None:raise RuntimeError('Native payload damping/cap stage was not executed')
        base=self.owner
        # The damping/cap adjustment is separate from contact/drive impulses;
        # expose its equivalent smooth force without mislabelling it as motor
        # actuation or contact-sensor force.
        with device_only(base.utils):
            force=base.ttnn.multiply(self.sdk_rigid_impulse,200.)
            base.assign(base.names['qfrc_smooth'],base.ttnn.add(base.get('qfrc_smooth'),force))
        self.last_frame.update(rigid_preintegration_impulse=self.sdk_rigid_impulse,
            payload_velocity_before=self.sdk_rigid_before,payload_velocity_after=self.sdk_rigid_after)
        return {**info,'resolved_sdk_settings':True,'solver_iteration_kind':'SDK-settings candidate/source-row16/1 numeric batch'}

    def runtime_metadata(self):
        result=super().runtime_metadata();runtime=result['tgs_runtime']
        runtime.update(resolved_sdk_parameters=True,sdk_program_calls=dict(self.sdk_calls),
            sdk_parameter_report_sha256=digest(DATA/'decplm/tgs-sdk-bindings/reference.json'),
            sdk_profile_reference_sha256=self.sdk_contract['reference_sha256'],
            variable_world_adapter_sha256=runtime['runtime_adapter_sha256'],runtime_adapter_sha256=digest(__file__),
            sampled_mass_gains_materials_preserved=True,continuous_sdk_profile_verified=False,
            original_isaac_parameter_binding_verified=False,articulation_root_caps_verified=False,
            rigid_preintegration_scope='Payload world COM damping/norm caps after free forces; native Jacobian maps to generalized velocity; source recursive/gyroscopic equivalence unverified')
        result['contact_solver_policy']='sdk0.6.3-settings/source-tgs16-1-candidate'
        result['sdk_tgs_graphs_sha256']={name:program.graph_sha256 for name,program in self.sdk_programs.items()}
        result['tgs_graphs_sha256']['broadphase']=self.sdk_programs['broadphase'].graph_sha256
        return result
