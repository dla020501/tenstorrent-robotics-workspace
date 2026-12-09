"""Original-C device kinematics from private FP64 state; original full dynamics."""
import numpy as np
from types import SimpleNamespace
from .storage import DATA, ROOT, read_json
from .decplm_parameter_world import digest
from .decplm_world import Program
from .mujoco_cbox_world import BoxProgram
from .mujoco_cad_world_v4 import MujocoCADWorld as PreviousWorld, require as require_previous
from .mujoco_precision_kinematics import directory, OUTPUTS
from .mujoco_precision_kinematics_runtime import DeviceKinematics


def require():
    require_previous()
    from .mujoco_precision_kinematics_device import checked
    from .mujoco_precision_kinematics_status import status
    checked()
    if not status(directory())['native_verified']:
        raise ValueError('Complete actual C kinematic device and independent audit proof required')


class KinematicsProgram(BoxProgram):
    copy_into=Program.copy_into

    def __init__(self,world):
        c=read_json(directory()/'contract.json')
        with np.load(directory()/'metadata.npz') as a:
            real,integer=a['real'].copy(),a['integer'].copy()
        self.detector=DeviceKinematics(world.device,world.utils,real,integer,world.precision_advance.detector.state,c['layout']['padded_doubles'])
        self.ttnn=world.ttnn;self.trace=None;self.replays=self.captures=0;self.retain_activations=True
        self.module=SimpleNamespace();self.fixed_slots_ready=False
        self.graph_sha256=digest(ROOT/'tt_isaac/kernels/mujoco_precision_kinematics_reader.cpp')

    def prepare_trace(self,values,device):
        self.input_slots=[self.ttnn.clone(value) for value in values]
        super().prepare_trace(values,device)
        for value,target in zip(values,self.input_slots,strict=True):
            self.copy_into(value,target)


class MujocoCADWorld(PreviousWorld):
    def __init__(self):
        require();self.precision_kinematics_installed=False
        super().__init__()

    def prepare_contact_assembly(self):
        super().prepare_contact_assembly()
        if not self.precision_kinematics_installed:
            old,info=self.stages['kinematics']
            if info['input_leaves']!=[self.names['qpos']] or info['output_leaves']!=[self.names[name] for name,_ in OUTPUTS]:
                raise ValueError('Original complete kinematic ABI required')
            self.stages['kinematics']=(KinematicsProgram(self),info)
            self.precision_kinematics_installed=True

    def runtime_metadata(self):
        result=super().runtime_metadata()
        result['device_kinematics_precision']=dict(internal='Original C FP64 on device RISC',visible_outputs='FP32',
            authoritative_pose='private device FP64 state',bodies=54,joints=39,geometries=118,sites=2,
            all_12_original_output_fields=True,physics_cpu_fallback=False,
            native_component_sha256=digest(directory()/'native.json'),independent_c_audit_sha256=digest(directory()/'audit.json'))
        return result
