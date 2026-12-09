"""Full original scene with C native CCD for the divergent box/mesh groups."""
from types import SimpleNamespace
import numpy as np
from .storage import ROOT
from .decplm_parameter_world import digest
from .decplm_world import NpuWorld
from .mujoco_cbox_world import BoxProgram
from .mujoco_nativeccd_world import MujocoNativeCCDWorld,require as require_previous
from .mujoco_nativeccd_box_scene import checked_native,directory
from .mujoco_nativeccd_box_runtime import DeviceConvexContacts


def require():
    require_previous();return checked_native()


class NativeBoxMeshProgram(BoxProgram):
    def __init__(self,world,group):
        start,stop={'g15':(0,104),'g21':(104,132)}[group]
        with np.load(directory()/'metadata.npz') as a:metadata=a['packed'][start:stop].copy()
        self.detector=DeviceConvexContacts(world.device,world.utils,metadata,4)
        self.ttnn=world.ttnn;self.trace=None;self.replays=0;self.captures=0;self.retain_activations=True
        self.module=SimpleNamespace();self.fixed_slots_ready=False
        self.graph_sha256=digest(ROOT/'tt_isaac/kernels/mujoco_nativeccd_box_geometry_reader.cpp')


class MujocoNativeCCDBoxWorld(MujocoNativeCCDWorld):
    def __init__(self):
        require();super().__init__()

    def prepare_contact_assembly(self):
        super().prepare_contact_assembly()
        for group in ('g15','g21'):self.collisions[group]=NativeBoxMeshProgram(self,group)
        return NpuWorld.prepare_contact_assembly(self)

    def runtime_metadata(self):
        result=super().runtime_metadata()
        result['box_mesh_native_ccd']=dict(groups=['g15','g21'],pairs=132,original_vertices_and_graph=True,
            geometry_pair_cases=2904,geometry_audit_sha256=digest(directory()/'audit.json'),
            internal_precision='device RISC software FP64',max_contacts=1,physics_cpu_fallback=False)
        return result
