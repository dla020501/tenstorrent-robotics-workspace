"""Full original NPU scene with all144 g29/g30/g31 pairs and their forces."""
import numpy as np

from .storage import DATA,read_json
from .decplm_parameter_world import digest
from .decplm_world import NpuWorld,Program
from .mujoco_cplane_world import MujocoCBoxPlaneWorld,require as require_plane
from .mujoco_cbox_world import ExpandedCompact
from .mujoco_g29_runtime import G29Program,checked_native as checked_collision,directory as collision_directory
from .mujoco_g293031_solver_device import checked_export,checked_reference,directory as solver_directory,sources


def require():
    require_plane();checked_collision();
    from .mujoco_g30_runtime import checked_native as checked_g30
    from .mujoco_g31_runtime import checked_native as checked_g31
    checked_g30();checked_g31();export=checked_export();folder=solver_directory();native=read_json(folder/'native.json',{})
    if not native.get('passed') or native.get('sources_sha256')!=sources() or native.get('export_sha256')!=digest(folder/'export.json') \
            or native.get('graphs_sha256')!=export['graphs_sha256'] or not native.get('all_rows_force_expansion_exact') \
            or len(native.get('cases',[]))!=6 or {r.get('case') for r in native['cases']}!=set(range(6)) \
            or not all(r.get('passed') for r in native['cases']) or not native.get('outputs_sha256'):
        raise ValueError('Require actual complete g29-aware native constraint/Newton/force proof')
    for name,sha in native['outputs_sha256'].items():
        if (folder/name).name!=name or not (folder/name).is_file() or digest(folder/name)!=sha:
            raise ValueError('g29 native solver output changed')
    return folder,native


class MeshCompact(ExpandedCompact):
    def __init__(self,world):
        self.directory,_=require();self.reference_directory,_=checked_reference()
        self.contract=read_json(self.reference_directory/'contract.json')
        self.programs={name:Program(self.directory/name/'codegen/graph_0',world.utils) for name in ('constraints','newton','expand')}
        with np.load(self.reference_directory/'metadata.npz') as a:self.friction=world.upload(a['friction'])


class MujocoMeshWorld(MujocoCBoxPlaneWorld):
    def __init__(self):
        require();super().__init__()

    def prepare_contact_assembly(self):
        super().prepare_contact_assembly()
        self.collisions['g29']=G29Program(self.utils)
        from .mujoco_g30_runtime import G30Program
        from .mujoco_g31_runtime import G31Program
        self.collisions['g30']=G30Program(self.utils);self.collisions['g31']=G31Program(self.utils)
        self.compact=MeshCompact(self);self.newton=self.compact.programs['newton']
        return NpuWorld.prepare_contact_assembly(self)

    def runtime_metadata(self):
        result=super().runtime_metadata()
        result['cbox_expanded'].update(solver_contact_slots=8316,solver_rows=24984,
            native_solver_sha256=digest(solver_directory()/'native.json'))
        result['mesh_groups']=dict(groups=['g29','g30','g31'],pairs=144,slots=360,all_original_vertices_preserved=True,eager_narrowphase=True,
            native_reports_sha256={g:digest(DATA/('decplm/mujoco-adaptive/'+g+'-rowmajor-v1/native.json')) for g in ('g29','g30','g31')},physics_cpu_fallback=False)
        return result
