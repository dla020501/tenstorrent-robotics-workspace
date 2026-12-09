"""Isolated full-scene CAD world with all original constraint/observer rows.

Additional collision providers require their completed direct-device geometry
audits. This constructor does not confer continuous-physics or speed credit.
"""
from types import SimpleNamespace
import numpy as np

from .storage import ROOT, DATA, read_json
from .decplm_parameter_world import digest
from .decplm_world import NpuWorld, Program
from .decplm_compact import CompactSystem
from .mujoco_cbox_world import BoxProgram
from .mujoco_nativeccd_runtime_world import MujocoNativeCCDRuntimeWorld
from .mujoco_cad_scene import directory as scene_directory, checked as checked_scene
from .mujoco_cad_scene_status import status as scene_status
from .mujoco_cad_runtime import DeviceContacts, KERNELS
from .mujoco_nativeccd_noc_runtime import DeviceConvexContacts


def require():
    from .mujoco_reference_status import cad_transport
    from .mujoco_cad_extended_status import allrows
    checked_scene()
    if not scene_status(scene_directory())['native_geometry_verified']:
        raise ValueError('All 24 additional groups require current direct-device geometry evidence')
    if not cad_transport(DATA.parent)['geometry']['verified']:
        raise ValueError('All three raw-vertex CAD groups require current geometry evidence')
    if not allrows(DATA / 'decplm/mujoco-adaptive')['native_verified']:
        raise ValueError('All 37,521 solver and force rows require current physical evidence')


class IdentityForceProgram(BoxProgram):
    """Native full-size copy, with persistent outputs warmed before capture."""
    def __init__(self, world):
        self.ttnn = world.ttnn
        self.trace = None
        self.replays = self.captures = 0
        self.retain_activations = True
        self.module = SimpleNamespace()
        self.fixed_slots_ready = False
        self.graph_sha256 = digest(__file__)

    def __call__(self, values):
        if len(values) != 1 or tuple(values[0].shape) != (37521,):
            raise ValueError('Identity force adapter requires every original row')
        if not self.fixed_slots_ready:
            return [self.ttnn.clone(values[0])]
        Program.copy_into(self, values[0], self.output_slots[0])
        return self.output_slots

    def prepare_trace(self, values, device):
        self.output_slots = self(values)
        self.fixed_slots_ready = True
        self(values)


class AllRowsSystem(CompactSystem):
    def __init__(self, world):
        self.directory = DATA / 'decplm/mujoco-adaptive/allrows-solver-device-v1'
        self.reference_directory = DATA / 'decplm/mujoco-adaptive/allrows-solver-v2'
        self.contract = read_json(self.reference_directory / 'contract.json')
        if (self.contract['contact_slots'], self.contract['constraint_rows'],
            self.contract['limit_rows'], len(self.contract['groups'])) != (12495, 37521, 36, 185):
            raise ValueError('Full original constraint address space required')
        self.programs = {name: Program(self.directory / name / 'codegen/graph_0', world.utils)
                         for name in ('constraints', 'newton')}
        self.programs['expand'] = IdentityForceProgram(world)
        with np.load(self.reference_directory / 'metadata.npz') as a:
            self.friction = world.upload(a['friction'])

    def jobs(self, world):
        with np.load(self.reference_directory / 'case-0-newton-inputs.npz') as a:
            values = [world.upload(a[str(i)]) for i in range(8)]
        return [(self.programs['constraints'], [world.state[i] for i in self.contract['input_leaves']]),
                (self.programs['newton'], values),
                (self.programs['expand'], [world.upload(np.zeros(37521, dtype='float32'))])]


class CADProgram(BoxProgram):
    def __init__(self, world, detector, kernel):
        self.detector = detector
        self.ttnn = world.ttnn
        self.trace = None
        self.replays = self.captures = 0
        self.retain_activations = True
        self.module = SimpleNamespace()
        self.fixed_slots_ready = False
        self.graph_sha256 = digest(ROOT / 'tt_isaac/kernels' / kernel)


class MujocoCADWorld(MujocoNativeCCDRuntimeWorld):
    def __init__(self):
        require()  # Reject stale components before acquiring/initializing chip0.
        self.cad_installed = False
        super().__init__()

    def prepare_contact_assembly(self):
        super().prepare_contact_assembly()
        if not self.cad_installed:
            import torch
            from .mujoco_nativeccd_noc_scene import GROUPS, directory as noc_directory
            from .mujoco_cad_scene import profile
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
                    detector = DeviceContacts(self.device, self.utils, metadata[spec['start']:spec['stop']],
                        vertices, spec['slots'], family, self.cad_vertices)
                    if spec['group'] in self.collisions:
                        raise ValueError('Additional CAD group must extend the proven original providers')
                    self.collisions[spec['group']] = CADProgram(self, detector, KERNELS[family])
            if len(self.collisions) != 46:
                raise ValueError('Expected all 22 previous and 24 additional collision groups')
            self.compact = AllRowsSystem(self)
            self.newton = self.compact.programs['newton']
            self.cad_installed = True
        return NpuWorld.prepare_contact_assembly(self)

    def runtime_metadata(self):
        result = super().runtime_metadata()
        result['expanded_ground_storage']['full_rows'] = 37521
        for key in ('cbox_expanded', 'mesh_groups'):
            if key in result:
                result[key].update(solver_contact_slots=12495, solver_rows=37521)
        result['cad_full_scene'] = dict(supported_groups=sorted(self.collisions), total_groups=185,
            supported_group_count=46, contact_slots=12495, constraint_rows=37521, limit_rows=36,
            shared_complete_raw_vertex_table=True, all_original_pairs_preserved=True,
            physics_cpu_fallback=False, geometry_audit_sha256=digest(scene_directory() / 'audit.json'),
            solver_native_sha256=digest(DATA / 'decplm/mujoco-adaptive/allrows-solver-device-v1/native.json'))
        return result
