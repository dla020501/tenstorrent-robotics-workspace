"""Select contact storage from the full native broadphase, keeping all physics.

The60-contact-slot g0 variant retains all36 joint-limit rows. If any other group
is active, use the original complete compiled contact set on the same NPU.
No host contact positions, distances, forces or solver values choose a branch.
"""
import numpy as np

from .storage import read_json
from .decplm_world import Program,MissingCollisionProgram
from .decplm_compact import CompactSystem
from .generated_runtime import device_only
from .mujoco_phase_world import MujocoPhaseWorld,POSITION,VELOCITY
from .decplm_parameter_world import digest


def select_storage(active,small_groups):
    return 'g0' if set(active)<=set(small_groups) else 'full'


def require_variant():
    from .mujoco_contact_variant import checked_native,checked_reference
    directory,native=checked_native();reference=checked_reference()
    contract=read_json(directory/'contract.json')
    if any(reference.get(key)!=value for key,value in contract.items() if key!='checked_at'):
        raise ValueError('Adaptive runtime contract differs from the sealed CPU contract')
    if ({c.get('case') for c in native['cases']}!=set(range(3))
            or not all(c.get('force_expansion_exact') for c in native['cases'])):
        raise ValueError('Adaptive native force-row evidence incomplete')
    return directory,native


class VariantCompact(CompactSystem):
    def __init__(self,world):
        self.directory,_=require_variant()
        self.contract=read_json(self.directory/'contract.json')
        self.programs={name:Program(self.directory/name/'codegen/graph_0',world.utils)
            for name in ('constraints','newton','expand')}
        self.friction=world.upload(np.load(self.directory/'metadata.npz')['friction'])


class MujocoAdaptiveWorld(MujocoPhaseWorld):
    def __init__(self):
        # Fail before the base physical device constructor on stale/unverified
        # variant graphs, source, fixtures or actual native execution evidence.
        require_variant()
        self.small_compact=None;self.full_compact=None;self.small_prepared=False
        self.force_full=False;self.selection_counts={'g0':0,'full':0}
        super().__init__('program-traces')

    def prepare_traces(self):
        if self.full_compact is None:self.full_compact=self.compact
        if self.small_compact is None:self.small_compact=VariantCompact(self)
        return super().prepare_traces()

    def capture_programs(self):
        if not self.small_prepared:
            jobs=self.small_compact.jobs(self)
            with device_only(self.utils):
                for program,values in jobs:program.prepare_trace(values,self.device)
            self.trace_programs.extend(program for program,_ in jobs)
            del jobs,values
            self.small_prepared=True
        # Every persistent full/small input/output buffer exists before any
        # trace capture; keep allocator tracking and the original safety rules.
        return super().capture_programs()

    def step(self):
        with device_only(self.utils,allow_control_vector=len(self.groups)) as pre_reads:
            if self.actions is not None:
                output=self.control([self.get('qpos'),self.get('qvel'),*self.actions])[0]
                self.assign(self.names['ctrl'],output);self.program_calls+=1
            self.phase('position',POSITION)
            broad=self.broadphase([self.get('geom_xpos'),self.get('geom_xmat')]);self.program_calls+=1
            self.last_broadphase=broad;flags=self.utils.get_control_flags(broad[1])
        active=[g['id'] for g,flag in zip(self.groups,flags) if flag]
        missing=[name for name in active if name not in self.collisions]
        if missing:raise MissingCollisionProgram(missing)
        selected='full' if self.force_full else select_storage(active,self.small_compact.contract['groups'])
        self.compact=self.small_compact if selected=='g0' else self.full_compact
        self.newton=self.compact.programs['newton']
        self.selection_counts[selected]+=1
        with device_only(self.utils,allow_control_scalars=True,allow_control_vector=len(self.groups)) as reads:
            active=self.assemble_contacts(flags)
            jac,weight,target=self.compact.constraints(self,active)
            self.program_calls+=1
            self.phase('velocity',VELOCITY)
            iterations=self.solve_standard(self.compact.friction,jac,weight,target)
        self.steps+=1;self.control_flag_words+=sum(len(x) if isinstance(x,list) else 1 for x in pre_reads+reads)
        return dict(step=self.steps,active_groups=active,contact_storage=selected,
            constraint_rows=self.compact.contract['constraint_rows'],newton_iterations=iterations,
            control_reads=len(pre_reads)+len(reads))

    def close(self):
        if getattr(self,'device',None) is not None:self.release_traces()
        return super().close()

    def runtime_metadata(self):
        data=super().runtime_metadata()
        data['adaptive_contact_storage']=dict(selection_counts=dict(self.selection_counts),
            full_contact_slots=self.full_compact.contract['contact_slots'],small_contact_slots=self.small_compact.contract['contact_slots'],
            full_constraint_rows=self.full_compact.contract['constraint_rows'],small_constraint_rows=self.small_compact.contract['constraint_rows'],
            preserved_joint_limit_rows=self.small_compact.contract['limit_rows'],
            full_graphs_sha256={name:p.graph_sha256 for name,p in self.full_compact.programs.items()},
            small_graphs_sha256={name:p.graph_sha256 for name,p in self.small_compact.programs.items()},
            variant_native_sha256=digest(self.small_compact.directory/'native.json'),
            physics_cpu_fallback=False,all_original_broadphase_groups_preserved=True)
        return data
