"""Original full scene with C GJK/EPA replacing the three divergent SAT groups."""
from types import SimpleNamespace
import numpy as np

from .storage import ROOT,read_json
from .decplm_parameter_world import digest
from .decplm_world import NpuWorld
from .mujoco_mesh_world import MujocoMeshWorld,require as require_mesh
from .mujoco_cbox_world import BoxProgram
from .mujoco_nativeccd_scene import checked_native,directory
from .mujoco_nativeccd_runtime import DeviceConvexContacts


def require():
    require_mesh();return checked_native()


class NativeConvexProgram(BoxProgram):
    def __init__(self,world,group):
        specs={'g29':(0,36,4),'g30':(36,72,4),'g31':(72,144,1)};start,stop,slots=specs[group]
        with np.load(directory()/'metadata.npz') as a:metadata=a['packed'][start:stop].copy()
        self.detector=DeviceConvexContacts(world.device,world.utils,metadata,slots)
        self.ttnn=world.ttnn;self.trace=None;self.replays=0;self.captures=0;self.retain_activations=True
        self.module=SimpleNamespace();self.fixed_slots_ready=False
        self.graph_sha256=digest(ROOT/'tt_isaac/kernels/mujoco_nativeccd_geometry_reader.cpp')


class MujocoNativeCCDWorld(MujocoMeshWorld):
    def __init__(self):
        require();super().__init__()

    def prepare_contact_assembly(self):
        super().prepare_contact_assembly()
        for group in ('g29','g30','g31'):self.collisions[group]=NativeConvexProgram(self,group)
        return NpuWorld.prepare_contact_assembly(self)

    def runtime_metadata(self):
        result=super().runtime_metadata()
        result['mesh_groups'].update(narrowphase='Original MuJoCo C3.3.2 GJK/EPA, max_contacts=1 as in original mode',
            native_geometry_audit_sha256=digest(directory()/'audit.json'),native_geometry_pair_cases=3312,
            original_hillclimb_graph=True,explicit_l1_workspace=True,internal_precision='device RISC software FP64',physics_cpu_fallback=False)
        result['contact_manifold_policy']='Original C box/plane manifolds and single-contact mesh/sphere native CCD'
        return result
