"""Expanded C box world with the pinned C ground/box corner selection."""
from types import SimpleNamespace

import numpy as np

from .storage import DATA,ROOT
from .decplm_parameter_world import digest
from .decplm_world import NpuWorld
from .mujoco_cbox_world import MujocoCBoxWorld,BoxProgram,require as require_box
from .mujoco_cbox_scene import DeviceBoxContacts,directory as box_directory
from .mujoco_cplane_device import DevicePlaneContacts
from .mujoco_cplane import checked_native,directory


def require():
    require_box();return checked_native()


def native_model_metadata(metadata):
    """Match the uniform FP32 model representation used by Tensix physics.

    C equations still execute in device software FP64. Mixing FP32 kinematics
    with unrounded FP64 extents creates a false negative gap at a touching face.
    No margin/pose/tolerance offset is added.
    """
    result=metadata.copy();values=result[:,2:].copy().view('float64')
    result[:,2:]=values.astype('float32').astype('float64').view('uint32')
    return result


class NativeModelBoxProgram(BoxProgram):
    def __init__(self,world):
        with np.load(box_directory()/'layout.npz') as a:metadata=native_model_metadata(a['metadata'])
        self.detector=DeviceBoxContacts(world.device,world.utils,metadata)
        self.ttnn=world.ttnn;self.trace=None;self.replays=0;self.captures=0;self.retain_activations=True
        self.module=SimpleNamespace();self.fixed_slots_ready=False
        self.graph_sha256=digest(ROOT/'tt_isaac/kernels/mujoco_cbox_geometry_reader.cpp')


class PlaneProgram(BoxProgram):
    def __init__(self,world):
        with np.load(directory()/'case-0.npz') as a:metadata=native_model_metadata(a['metadata'])
        self.detector=DevicePlaneContacts(world.device,world.utils,metadata)
        self.ttnn=world.ttnn;self.trace=None;self.replays=0;self.captures=0;self.retain_activations=True
        self.module=SimpleNamespace();self.fixed_slots_ready=False
        self.graph_sha256=digest(ROOT/'tt_isaac/kernels/mujoco_cplane_geometry_reader.cpp')


class MujocoCBoxPlaneWorld(MujocoCBoxWorld):
    def __init__(self):
        require();super().__init__()

    def prepare_contact_assembly(self):
        super().prepare_contact_assembly()
        self.collisions['g14']=NativeModelBoxProgram(self)
        self.collisions['g0']=PlaneProgram(self)
        # Replace before base prepare_traces; rebuild fixed segment references.
        return NpuWorld.prepare_contact_assembly(self)

    def runtime_metadata(self):
        result=super().runtime_metadata()
        result['contact_manifold_policy']='MuJoCo C3.3.2 complete box-box and plane-box, device scalar software FP64'
        result['cplane_exact']=dict(pairs=15,slots_per_pair=4,native_report_sha256=digest(directory()/'native.json'),
            support_skin_reduction=False,physics_cpu_fallback=False)
        result['collision_precision']=dict(model_parameters='uniform FP32 as in native articulated physics',
            geometry='native FP32',collision_internal='device RISC software FP64',added_margin=0)
        return result
