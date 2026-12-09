"""Full CAD world with exact C CCD replacing every remaining SAT mesh provider."""
import numpy as np
from .storage import DATA
from .decplm_parameter_world import digest
from .decplm_world import NpuWorld
from .mujoco_cad_world import CADProgram, require as require_previous
from .mujoco_cad_world_v2 import MujocoCADWorld as PreviousWorld
from .mujoco_cad_legacy_scene import directory, GROUPS
from .mujoco_cad_legacy_status import require as require_geometry
from .mujoco_nativeccd_noc_runtime import DeviceConvexContacts


def require():
    require_previous()
    require_geometry(directory())


class MujocoCADWorld(PreviousWorld):
    def __init__(self):
        require()
        self.legacy_installed = False
        super().__init__()

    def prepare_contact_assembly(self):
        super().prepare_contact_assembly()
        if not self.legacy_installed:
            with np.load(DATA / 'decplm/mujoco-adaptive/nativeccd-noc-v1/geometry.npz') as a:
                vertices = a['vertices'].copy()
            with np.load(directory() / 'metadata.npz') as a:
                metadata = a['packed'].copy()
            for group, start, stop, slots in GROUPS:
                if group not in self.collisions:
                    raise ValueError('Exact C provider must replace an existing original group')
                detector = DeviceConvexContacts(self.device, self.utils, metadata[start:stop], vertices, slots, self.cad_vertices)
                self.collisions[group] = CADProgram(self, detector, 'mujoco_nativeccd_noc_geometry_reader.cpp')
            self.legacy_installed = True
        return NpuWorld.prepare_contact_assembly(self)

    def runtime_metadata(self):
        result = super().runtime_metadata()
        result['cad_full_scene']['legacy_exact_ccd'] = dict(groups=[g[0] for g in GROUPS], pairs=458,
            geometry_pair_cases=20610, audit_sha256=digest(directory() / 'audit.json'), all_original_slots_preserved=True)
        return result
