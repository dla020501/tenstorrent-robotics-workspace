"""Original complete scene with the C box detector and all50 contact slots.

Uses the complete expanded native solver on every step for bring-up. Older
four-slot graph/timing/task evidence remains immutable and separate.
"""
from types import SimpleNamespace

import numpy as np

from .storage import DATA,read_json
from .decplm_parameter_world import digest
from .decplm_world import Program
from .decplm_compact import CompactSystem
from .mujoco_phase_world import MujocoPhaseWorld
from .mujoco_cbox_scene import DeviceBoxContacts,directory as scene_directory,checked as checked_scene
from .mujoco_cbox_solver_device import checked_export,checked_reference,directory as solver_directory,sources


def require():
    checked_scene();e=checked_export();folder=solver_directory();n=read_json(folder/'native.json',{})
    if not n.get('passed') or n.get('sources_sha256')!=sources() or n.get('export_sha256')!=digest(folder/'export.json') \
            or n.get('graphs_sha256')!=e['graphs_sha256'] or not n.get('all_rows_force_expansion_exact') \
            or len(n.get('cases',[]))!=3 or {r.get('case') for r in n['cases']}!={0,1,2} \
            or not all(r.get('passed') for r in n['cases']) or not n.get('outputs_sha256'):
        raise ValueError('Full expanded world requires actual complete native constraint/Newton/force proof')
    for name,sha in n['outputs_sha256'].items():
        if (folder/name).name!=name or not (folder/name).is_file() or digest(folder/name)!=sha:
            raise ValueError('Expanded native solver output changed')
    return folder,n


class BoxProgram:
    """Program interface with uncaptured scalar device code and fixed outputs."""
    def __init__(self,world):
        with np.load(scene_directory()/'layout.npz') as a:metadata=a['metadata'].copy()
        self.detector=DeviceBoxContacts(world.device,world.utils,metadata)
        self.ttnn=world.ttnn;self.trace=None;self.replays=0;self.captures=0;self.retain_activations=True
        self.module=SimpleNamespace()
        from .storage import ROOT
        self.graph_sha256=digest(ROOT/'tt_isaac/kernels/mujoco_cbox_geometry_reader.cpp')
        self.fixed_slots_ready=False

    def __call__(self,values):
        output=self.detector(*values)
        if not self.fixed_slots_ready:return output
        for source,target in zip(output,self.output_slots):Program.copy_into(self,source,target)
        return self.output_slots

    def prepare_trace(self,values,device):
        self.output_slots=[self.ttnn.clone(x) for x in self.detector(*values)]
        self.fixed_slots_ready=True
        # TTNN copy owns persistent program-cache metadata too. Warm these
        # exact output-to-slot copies before any downstream trace is captured.
        self(values)

    def capture(self):
        # Dataflow output buffers remain persistent; no scalar-kernel scratch
        # is captured or silently assigned old tensor-program trace semantics.
        return None


class ExpandedCompact(CompactSystem):
    def __init__(self,world):
        self.directory,_=require();reference,r=checked_reference();self.reference_directory=reference
        self.contract=read_json(reference/'contract.json')
        self.programs={name:Program(self.directory/name/'codegen/graph_0',world.utils) for name in ('constraints','newton','expand')}
        with np.load(reference/'metadata.npz') as a:self.friction=world.upload(a['friction'])

    def jobs(self,world):
        with np.load(self.reference_directory/'case-0-newton-inputs.npz') as a:values=[world.upload(a[str(i)]) for i in range(8)]
        return [(self.programs['constraints'],[world.state[i] for i in self.contract['input_leaves']]),
            (self.programs['newton'],values),
            (self.programs['expand'],[world.upload(np.zeros(self.contract['constraint_rows'],dtype='float32'))])]


class MujocoCBoxWorld(MujocoPhaseWorld):
    def __init__(self):
        require()  # Validate source/proof closure before the physical constructor.
        from .mujoco_dense_world import checked_native
        checked_native()
        self.expanded_installed=False
        super().__init__('program-traces')

    def prepare_contact_assembly(self):
        if not self.expanded_installed:
            schema=read_json(scene_directory()/'schema-expanded.json')
            # Base constructor has allocated old metadata, but has not prepared
            # any persistent program slots or trace scratch at this boundary.
            with np.load(scene_directory()/'initial-expanded.npz') as a:
                for key in a.files:
                    leaf=int(key);old=self.state.get(leaf);self.state[leaf]=self.upload(a[key])
                    if old is not None:self.ttnn.deallocate(old)
            self.schema=schema;self.names=schema['names'];self.groups=schema['groups']
            for x in self.default_full:self.ttnn.deallocate(x)
            count=schema['shapes'][str(self.names['contact.dist'])][0]
            self.default_full=[self.ttnn.to_layout(self.upload(x),self.ttnn.TILE_LAYOUT) for x in
                (np.ones(count,dtype='float32'),np.zeros((count,3),dtype='float32'),
                 np.broadcast_to(np.eye(3,dtype='float32'),(count,3,3)).copy())]
            self.collisions['g14']=BoxProgram(self)
            self.compact=ExpandedCompact(self);self.newton=self.compact.programs['newton'];self.expanded_installed=True
        return super().prepare_contact_assembly()

    def prepare_traces(self):
        from .mujoco_dense_world import checked_native
        folder,_=checked_native();self.broadphase=Program(folder/'codegen/graph_0',self.utils,retain_activations=True)
        return super().prepare_traces()

    def reset(self,qpos,qvel,ctrl):
        # Reset must use the expanded address space, including sensor forces.
        with np.load(scene_directory()/'initial-expanded.npz') as a:
            for key in a.files:self.assign(int(key),self.upload(a[key]))
        for name,value in (('qpos',qpos),('qvel',qvel),('ctrl',ctrl)):
            self.assign(self.names[name],self.upload(np.asarray(value,dtype='float32')))
        self.actions=None;self.steps=0;self.synchronize_observations()

    def runtime_metadata(self):
        result=super().runtime_metadata()
        result.update(contact_manifold_policy='MuJoCo C3.3.2 complete box-box face/edge, device scalar software FP64',
            cbox_expanded=dict(capacity=50,box_pairs=103,contact_slots=12495,constraint_rows=37521,
                solver_contact_slots=7956,solver_rows=23904,all_original_pairs_preserved=True,
                all_original_joint_rows_preserved=True,scalar_collision_trace=False,physics_cpu_fallback=False,
                native_solver_sha256=digest(solver_directory()/'native.json')))
        return result
