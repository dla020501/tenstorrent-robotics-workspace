"""Full original CAD scene with FP64 device implicit-fast linear solve."""
from types import SimpleNamespace
import numpy as np
from .storage import ROOT,read_json
from .decplm_parameter_world import digest
from .decplm_world import Program
from .mujoco_cbox_world import BoxProgram
from .mujoco_cad_reset_world import MujocoCADResetWorld as PreviousWorld
from .mujoco_precision_implicit import directory,FIELDS
from .mujoco_precision_implicit_runtime import DeviceImplicit


def require():
    from .mujoco_cad_world_v5 import require as previous
    from .mujoco_precision_implicit_device import checked
    from .mujoco_precision_implicit_status import status
    previous();checked()
    if not status(directory())['native_verified']:raise ValueError('Independent original-C native implicit proof required')


class ImplicitProgram(BoxProgram):
    copy_into=Program.copy_into

    def __init__(self,world):
        with np.load(directory()/'metadata.npz') as a:metadata=a['real'].copy()
        self.detector=DeviceImplicit(world.device,world.utils,metadata)
        self.ttnn=world.ttnn;self.trace=None;self.replays=self.captures=0;self.retain_activations=True
        self.module=SimpleNamespace();self.fixed_slots_ready=False
        self.graph_sha256=digest(ROOT/'tt_isaac/kernels/mujoco_precision_implicit_reader.cpp')

    def prepare_trace(self,values,device):
        self.input_slots=[self.ttnn.clone(value) for value in values]
        super().prepare_trace(values,device)
        for value,target in zip(values,self.input_slots,strict=True):self.copy_into(value,target)


class MujocoCADWorld(PreviousWorld):
    def __init__(self):
        require();self.precision_implicit_installed=False
        super().__init__()

    def prepare_contact_assembly(self):
        super().prepare_contact_assembly()
        if not self.precision_implicit_installed:
            _,info=self.stages['implicit']
            self.stages['implicit']=(ImplicitProgram(self),{**info,'input_leaves':[self.names[k] for k in FIELDS]})
            self.precision_implicit_installed=True

    def runtime_metadata(self):
        result=super().runtime_metadata()
        result['device_implicit_precision']=dict(internal='Original effective-mass equations; FP64 Cholesky on device RISC',
            dofs=54,actuators=36,actuator_velocity_derivative_preserved=True,forces_unchanged=True,
            physics_cpu_fallback=False,native_sha256=digest(directory()/'native.json'),audit_sha256=digest(directory()/'audit.json'))
        return result
