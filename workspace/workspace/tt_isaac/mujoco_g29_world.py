"""Full original NPU scene, including all36 g29 mesh pairs and their forces."""
import numpy as np

from .storage import read_json
from .decplm_parameter_world import digest
from .decplm_world import NpuWorld,Program
from .mujoco_cplane_world import MujocoCBoxPlaneWorld,require as require_plane
from .mujoco_cbox_world import ExpandedCompact
from .mujoco_g29_runtime import G29Program,checked_native as checked_collision,directory as collision_directory
from .mujoco_g29_solver_device import checked_export,checked_reference,directory as solver_directory,sources


def require():
    require_plane();checked_collision();export=checked_export();folder=solver_directory();native=read_json(folder/'native.json',{})
    if not native.get('passed') or native.get('sources_sha256')!=sources() or native.get('export_sha256')!=digest(folder/'export.json') \
            or native.get('graphs_sha256')!=export['graphs_sha256'] or not native.get('all_rows_force_expansion_exact') \
            or len(native.get('cases',[]))!=4 or {r.get('case') for r in native['cases']}!={0,1,2,3} \
            or not all(r.get('passed') for r in native['cases']) or not native.get('outputs_sha256'):
        raise ValueError('Require actual complete g29-aware native constraint/Newton/force proof')
    for name,sha in native['outputs_sha256'].items():
        if (folder/name).name!=name or not (folder/name).is_file() or digest(folder/name)!=sha:
            raise ValueError('g29 native solver output changed')
    return folder,native


class G29Compact(ExpandedCompact):
    def __init__(self,world):
        self.directory,_=require();self.reference_directory,_=checked_reference()
        self.contract=read_json(self.reference_directory/'contract.json')
        self.programs={name:Program(self.directory/name/'codegen/graph_0',world.utils) for name in ('constraints','newton','expand')}
        with np.load(self.reference_directory/'metadata.npz') as a:self.friction=world.upload(a['friction'])


class MujocoG29World(MujocoCBoxPlaneWorld):
    def __init__(self):
        require();super().__init__()

    def prepare_contact_assembly(self):
        super().prepare_contact_assembly()
        self.collisions['g29']=G29Program(self.utils)
        self.compact=G29Compact(self);self.newton=self.compact.programs['newton']
        return NpuWorld.prepare_contact_assembly(self)

    def runtime_metadata(self):
        result=super().runtime_metadata()
        result['cbox_expanded'].update(solver_contact_slots=8100,solver_rows=24336,
            native_solver_sha256=digest(solver_directory()/'native.json'))
        result['g29']=dict(pairs=36,slots=144,all_original_vertices_preserved=True,eager_narrowphase=True,
            native_sha256=digest(collision_directory()/'native.json'),physics_cpu_fallback=False)
        return result
