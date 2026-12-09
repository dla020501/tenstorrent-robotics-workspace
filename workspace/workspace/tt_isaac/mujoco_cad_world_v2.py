"""Install proven CAD providers over legacy graph registrations explicitly.

The base loader can register historical graphs beyond the 22 groups in its
verified solver. Only those 22 proven providers and the 24 newly audited ones
enter this candidate. All 185 broadphase groups remain and missing active
providers fail before contact assembly.
"""
import numpy as np
from .storage import DATA, read_json
from .decplm_world import NpuWorld
from .mujoco_nativeccd_runtime_world import MujocoNativeCCDRuntimeWorld
from .mujoco_cad_world import MujocoCADWorld as PreviousCADWorld, CADProgram, AllRowsSystem, require
from .mujoco_cad_runtime import DeviceContacts, KERNELS
from .mujoco_nativeccd_noc_runtime import DeviceConvexContacts
from .mujoco_nativeccd_noc_scene import GROUPS, directory as noc_directory
from .mujoco_cad_scene import profile, directory as scene_directory


class MujocoCADWorld(PreviousCADWorld):
    def prepare_contact_assembly(self):
        MujocoNativeCCDRuntimeWorld.prepare_contact_assembly(self)
        if not self.cad_installed:
            import torch
            previous = set(read_json(DATA / 'decplm/mujoco-adaptive/g293031-solver-v1/contract.json')['groups'])
            if len(previous) != 22 or previous - self.collisions.keys():
                raise ValueError('All 22 previously proven collision providers required')
            self.collisions = {key: value for key, value in self.collisions.items() if key in previous}
            with np.load(profile('plane') / 'geometry.npz') as a:
                vertices = a['vertices'].copy()
            self.cad_vertices = self.ttnn.from_torch(torch.from_numpy(vertices.view('uint32').copy()),
                dtype=self.ttnn.uint32, layout=self.ttnn.ROW_MAJOR_LAYOUT, device=self.device)
            with np.load(noc_directory() / 'metadata.npz') as a:
                metadata = a['packed'].copy()
            for group, start, stop, slots in GROUPS:
                detector = DeviceConvexContacts(self.device, self.utils, metadata[start:stop], vertices, slots, self.cad_vertices)
                self.collisions[group] = CADProgram(self, detector, 'mujoco_nativeccd_noc_geometry_reader.cpp')
            c = read_json(scene_directory() / 'contract.json')
            for family in ('plane', 'additional'):
                with np.load(scene_directory() / (family + '-metadata.npz')) as a:
                    metadata = a['packed'].copy()
                for spec in (g for g in c['groups'] if g['family'] == family):
                    if spec['group'] in previous:
                        raise ValueError('New CAD group must be disjoint from the 22 previous providers')
                    detector = DeviceContacts(self.device, self.utils, metadata[spec['start']:spec['stop']],
                        vertices, spec['slots'], family, self.cad_vertices)
                    self.collisions[spec['group']] = CADProgram(self, detector, KERNELS[family])
            if len(self.collisions) != 46:
                raise ValueError('Exactly all 46 independently proven providers required')
            self.compact = AllRowsSystem(self)
            self.newton = self.compact.programs['newton']
            self.cad_installed = True
        return NpuWorld.prepare_contact_assembly(self)
