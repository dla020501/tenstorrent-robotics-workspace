"""Complete split-Newton world with a traced scalar device broadphase."""
from types import SimpleNamespace
import numpy as np
from .storage import ROOT,DATA
from .decplm_parameter_world import digest
from .decplm_world import Program
from .mujoco_newton_split_world import MujocoPreconstraintWorld as PreviousWorld,require as previous_require
from .mujoco_broadphase_fused_runtime import DeviceBroadphase


def require():
    previous_require()
    from .mujoco_broadphase_fused_status import status
    if not status(DATA/'decplm/mujoco-broadphase/fused-v1')['native_verified']:
        raise ValueError('Independent complete chip broadphase audit required')


class BroadphaseProgram(Program):
    def __init__(self,world):
        with np.load(DATA/'decplm/mujoco-broadphase/fused-v1/metadata.npz') as metadata:
            self.detector=DeviceBroadphase(world.device,world.utils,metadata)
        self.ttnn=world.ttnn;self.utils=world.utils
        self.module=SimpleNamespace();self.retain_activations=True
        self.trace=None;self.replays=self.captures=0;self.fixed_slots_ready=False
        self.check_status=False
        self.graph_sha256=digest(ROOT/'tt_isaac/kernels/mujoco_broadphase_fused_reader.cpp')
        self.flag=world.ttnn.from_torch(world.torch.zeros((),dtype=world.torch.uint32),dtype=world.ttnn.uint32,
            layout=world.ttnn.ROW_MAJOR_LAYOUT,device=world.device)

    def prepare_trace(self,values,device):
        if len(values)!=2:raise ValueError('Complete position and rotation required')
        self.device=device
        self.input_slots=[self.ttnn.clone(self.ttnn.to_layout(v,self.ttnn.ROW_MAJOR_LAYOUT)) for v in values]
        self.output_slots=[self.detector.pairs,self.detector.groups]
        self._run_into_slots();self.fixed_slots_ready=True

    def _run_into_slots(self):
        self.detector(*self.input_slots)
        value=self.ttnn.reshape(self.ttnn.slice(self.detector.status,[0,0],[1,1],[1,1]),())
        self.copy_into(value,self.flag)

    def __call__(self,values):
        if len(values)!=2:raise ValueError('Complete position and rotation required')
        if not self.fixed_slots_ready:raise RuntimeError('Broadphase persistent slots must be prepared')
        result=super().__call__(values)
        if self.check_status and self.utils.get_scalar_from_tensor(self.flag):
            raise FloatingPointError('Nonfinite or invalid complete broadphase geometry')
        return result


class MujocoBroadphaseWorld(PreviousWorld):
    def __init__(self):
        require();self.fused_broadphase_installed=False
        super().__init__()
        self.broadphase.check_status=True

    def prepare_contact_assembly(self):
        super().prepare_contact_assembly()
        if not self.fused_broadphase_installed:
            self.broadphase=BroadphaseProgram(self)
            self.trace_broadphase=True;self.fused_broadphase_installed=True

    def runtime_metadata(self):
        result=super().runtime_metadata()
        result['fused_broadphase']=dict(pairs=2402,groups=185,geometries=118,
            arithmetic='software FP64 on device RISC',trace_replays=self.broadphase.replays,
            physics_cpu_fallback=False,invalid_geometry_rejected=True)
        return result
