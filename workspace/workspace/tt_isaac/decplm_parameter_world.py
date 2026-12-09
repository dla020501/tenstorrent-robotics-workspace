"""Mutable full-scene physics, using independently validated native kernels.

Mass-derived arrays are supplied by asset setup, before the first step. Reset
gains update persistent input buffers. This adapter does not claim the original
material law, interval events, batched training or PhysX equivalence.
"""
import hashlib
from pathlib import Path

import numpy as np

from .decplm_world import NpuWorld, Program
from .storage import DATA, read_json


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validated_contracts():
    # These checks run before opening hardware and seal the actual input ABI,
    # source, model and fixtures used by the completed native tests.
    from .decplm_parameter_native import checked_reference
    from .decplm_parameter_operators import checked
    root, directory, reference = checked_reference()
    core = read_json(directory/'batch1/contract.json', {})
    native = read_json(directory/'batch1/native.json', {})
    if not (core.get('state') == 'exported' and core.get('batch_size') == 1
            and core.get('reference_sha256') == digest(directory/'reference.json')
            and core.get('native_adapter_sha256') == digest(Path(__file__).with_name('decplm_parameter_native.py'))
            and native.get('passed') and native.get('npu_parameter_core_verified')
            and native.get('reference_sha256') == core['reference_sha256']
            and native.get('model_sha256') == reference['model_sha256']
            and len(native.get('cases', [])) == 4
            and native.get('checked_at', '') >= core.get('updated_at', '~')):
        raise ValueError('Parameterized runtime requires current completed native core gates')
    for stage in core['stages']:
        if digest(directory/'batch1'/stage['name']/'codegen/graph_0/main.py') != stage['graph_sha256']:
            raise ValueError('Parameterized runtime core graph changed: '+stage['name'])
    operators = {}
    for component in ('contacts', 'mechanics'):
        _, directory, reference, _ = checked(component)
        contract = read_json(directory/'native-programs/contract.json', {})
        native = read_json(directory/'native.json', {})
        if not (contract.get('state') == 'exported'
                and contract.get('reference_sha256') == digest(directory/'reference.json')
                and contract.get('adapter_sha256') == digest(Path(__file__).with_name('decplm_parameter_operators.py'))
                and native.get('passed') and native.get('npu_operator_execution_verified')
                and len(native.get('cases', [])) == 16
                and (component != 'mechanics' or len(native.get('controller_cases', [])) == 16)
                and native.get('checked_at', '') >= contract.get('checked_at', '~')):
            raise ValueError('Parameterized runtime requires completed native '+component+' gates')
        for name, info in contract['programs'].items():
            if digest(directory/'native-programs'/name/'codegen/graph_0/main.py') != info['graph_sha256']:
                raise ValueError('Parameterized runtime operator graph changed: '+name)
        operators[component] = (contract, reference)
    return core, operators


class BoundProgram(Program):
    """Supply persistent gain inputs at the native ABI boundary, including trace warmup."""
    def __init__(self, graph, utils, prefix=(), suffix=()):
        super().__init__(graph, utils)
        self.prefix = list(prefix)
        self.suffix = list(suffix)

    def arguments(self, values):
        return [*self.prefix, *values, *self.suffix]

    def __call__(self, values):
        return super().__call__(self.arguments(values))

    def prepare_trace(self, values, device):
        return super().prepare_trace(self.arguments(values), device)


class ParameterizedNpuWorld(NpuWorld):
    def __init__(self, model, leg_stiffness=None, leg_damping=None):
        from .decplm_parameter_core import FIELDS
        core, operators = validated_contracts()
        if (model.nbody, model.ngeom, model.nq, model.nv, model.nu) != (54,118,57,54,36):
            raise ValueError('Require the complete original scene')
        self.parameter_host = {name:np.array(getattr(model,name),dtype='float32') for name in FIELDS}
        self.properties_ready = False
        self.gain_updates = 0
        super().__init__()
        try:
            if not (self.tracing and self.compact is not None and self.coupled_solver is not None):
                raise ValueError('Mutable full-scene execution requires compact coupled traced physics')
            self.release_traces()
            self.trace_programs = []
            self.parameter_indices = {field:max(self.state)+1+i for i,field in enumerate(FIELDS)}
            for field, index in self.parameter_indices.items():
                self.state[index] = self.upload(self.parameter_host[field])
            self.arm_actuators = np.asarray(read_json(self.directory/'parameterized-core/reference.json')['selection']['arm_actuator_ids'])
            self.arm_stiffness = self.upload(self.parameter_host['actuator_gainprm'][self.arm_actuators,0])
            self.arm_damping = self.upload(-self.parameter_host['actuator_biasprm'][self.arm_actuators,2])
            self.leg_stiffness_host = np.full((2,12),25.,dtype='float32') if leg_stiffness is None else self.checked_gain(leg_stiffness,(2,12),'leg stiffness')
            self.leg_damping_host = np.full((2,12),.5,dtype='float32') if leg_damping is None else self.checked_gain(leg_damping,(2,12),'leg damping')
            self.leg_stiffness = self.upload(self.leg_stiffness_host)
            self.leg_damping = self.upload(self.leg_damping_host)
            for info in core['stages']:
                mapped = {**info,'input_leaves':self.indices(info['inputs'])}
                self.stages[info['name']] = (Program(self.directory/'parameterized-core/batch1'/info['name']/'codegen/graph_0',self.utils),mapped)
            contacts, contact_reference = operators['contacts']
            contact_info = contact_reference['contract']
            selection = contacts['programs']['constraints']['input_selection']
            self.compact.contract = {**self.compact.contract,
                'input_leaves':self.indices([contact_info['inputs'][i] for i in selection])}
            self.compact.programs['constraints'] = Program(self.directory/'parameterized-contacts/native-programs/constraints/codegen/graph_0',self.utils)
            mechanics, _ = operators['mechanics']
            target = self.directory/'parameterized-mechanics/native-programs'
            if mechanics['programs']['controller']['input_selection'] != list(range(6)):
                raise ValueError('Mutable controller ABI changed')
            self.control = BoundProgram(target/'controller/codegen/graph_0',self.utils,
                suffix=[self.leg_stiffness,self.leg_damping])
            for name in ('prepare','proposal','line','project_initial','project_step'):
                expected = (list(range(7)) if name=='prepare' else
                    [0,1]+[i+2 for i in self.coupled_solver.contract['input_selection']['proposal']] if name=='proposal' else
                    list(range(13)) if name=='line' else list(range(1 if name=='project_initial' else 4)))
                if mechanics['programs'][name]['input_selection'] != expected:
                    raise ValueError('Mutable coupled ABI changed: '+name)
                prefix = [self.arm_stiffness,self.arm_damping] if name in ('prepare','proposal','line') else []
                self.coupled_solver.programs[name] = BoundProgram(target/name/'codegen/graph_0',self.utils,prefix=prefix)
            self.properties_ready = True
            self.prepare_traces()
        except BaseException:
            self.close()
            raise

    def indices(self, entries):
        return [self.parameter_indices[item['parameter']] if 'parameter' in item else item['data_leaf'] for item in entries]

    @staticmethod
    def checked_gain(value, shape, name):
        value = np.asarray(value,dtype='float32')
        if value.shape != shape or not np.isfinite(value).all() or np.any(value < 0):
            raise ValueError('Invalid '+name)
        return value.copy()

    def set_gains(self, arm_stiffness, arm_damping, leg_stiffness, leg_damping):
        """Reset-event inputs only; no rebuild, CPU dynamics, or trace recapture."""
        kp = self.checked_gain(arm_stiffness,(12,),'arm stiffness')
        kd = self.checked_gain(arm_damping,(12,),'arm damping')
        leg_kp = self.checked_gain(leg_stiffness,(2,12),'leg stiffness')
        leg_kd = self.checked_gain(leg_damping,(2,12),'leg damping')
        self.ttnn.synchronize_device(self.device)
        for value, target in ((kp,self.arm_stiffness),(kd,self.arm_damping),
                              (leg_kp,self.leg_stiffness),(leg_kd,self.leg_damping)):
            Program.copy_into(self.control,self.upload(value),target)
        ids = self.arm_actuators
        self.parameter_host['actuator_gainprm'][ids,0] = kp
        self.parameter_host['actuator_biasprm'][ids,1] = -kp
        self.parameter_host['actuator_biasprm'][ids,2] = -kd
        for field in ('actuator_gainprm','actuator_biasprm'):
            self.assign(self.parameter_indices[field],self.upload(self.parameter_host[field]))
        self.leg_stiffness_host = leg_kp
        self.leg_damping_host = leg_kd
        self.gain_updates += 1

    def runtime_metadata(self):
        metadata = super().runtime_metadata()
        metadata['mutable_physics'] = {
            'asset_model_sha256':digest(self.directory/'scene-mjx.mjb'),
            'runtime_adapter_sha256':digest(__file__),
            'parameter_sha256':{name:hashlib.sha256(value.tobytes()).hexdigest() for name,value in self.parameter_host.items()},
            'mass_inertia_contact_weights_runtime_inputs':True,
            'reset_gain_updates':self.gain_updates,
            'gain_updates_require_recapture':False,
            'mass_derived_properties':'CPU asset setup before stepping',
            'original_domain_randomization_verified':False,
            'material_randomization_integrated':False,'interval_wrenches_integrated':False,
            'complete_batched_training':False}
        return metadata
