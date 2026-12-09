"""Candidate adaptive ground storage with exact C contacts and full observers.

Never installed in an existing episode. Requires separate physical component,
connected-switching and timing evidence before any original-policy use.
"""
import numpy as np

from .storage import read_json
from .decplm_parameter_world import digest
from .generated_runtime import device_only
from .decplm_world import MissingCollisionProgram
from .decplm_compact import CompactSystem
from .mujoco_phase_world import POSITION,VELOCITY
from .mujoco_nativeccd_box_world import MujocoNativeCCDBoxWorld as MujocoNativeCCDWorld
from .mujoco_nativeccd_ground_bridge import select
from .mujoco_nativeccd_ground_tiled_device import checked_native,programs,directory


class GroundBridgeCompact(CompactSystem):
    def __init__(self,world):
        checked_native();self.directory=directory();self.contract=read_json(self.directory/'contract.json');self.programs=programs(world)
        with np.load(self.directory/'metadata.npz') as a:self.friction=world.upload(a['friction'])

    def jobs(self,world):
        with np.load(self.directory/'case-0-newton-inputs.npz') as a:values=[world.upload(a[str(n)]) for n in range(8)]
        return [(self.programs['constraints'],[world.state[n] for n in self.contract['input_leaves']]),
            (self.programs['newton'],values),(self.programs['expand'],[world.upload(np.zeros(246,dtype='float32'))])]


class MujocoNativeCCDGroundWorld(MujocoNativeCCDWorld):
    def __init__(self):
        checked_native();self.ground_compact=None;self.full_compact=None;self.ground_prepared=False;self.force_full=False
        self.selection_counts={'ground':0,'full':0};super().__init__()

    def prepare_traces(self):
        if self.full_compact is None:self.full_compact=self.compact
        if self.ground_compact is None:self.ground_compact=GroundBridgeCompact(self)
        return super().prepare_traces()

    def capture_programs(self):
        if not self.ground_prepared:
            jobs=self.ground_compact.jobs(self)
            with device_only(self.utils):
                for program,values in jobs:program.prepare_trace(values,self.device)
            self.trace_programs.extend(p for p,_ in jobs);del jobs,values;self.ground_prepared=True
        return super().capture_programs()

    def step(self):
        with device_only(self.utils,allow_control_vector=len(self.groups)) as pre_reads:
            if self.actions is not None:
                output=self.control([self.get('qpos'),self.get('qvel'),*self.actions])[0]
                self.assign(self.names['ctrl'],output);self.program_calls+=1
            self.phase('position',POSITION)
            broad=self.broadphase([self.get('geom_xpos'),self.get('geom_xmat')]);self.program_calls+=1
            self.last_broadphase=broad;flags=self.utils.get_control_flags(broad[1])
        active=[g['id'] for g,flag in zip(self.groups,flags) if flag];missing=[g for g in active if g not in self.collisions]
        if missing:raise MissingCollisionProgram(missing)
        selected=select(active,self.force_full);self.compact=self.ground_compact if selected=='ground' else self.full_compact
        self.newton=self.compact.programs['newton'];self.selection_counts[selected]+=1
        with device_only(self.utils,allow_control_scalars=True,allow_control_vector=len(self.groups)) as reads:
            active=self.assemble_contacts(flags)
            jac,weight,target=self.compact.constraints(self,active);self.program_calls+=1
            self.phase('velocity',VELOCITY);iterations=self.solve_standard(self.compact.friction,jac,weight,target)
        self.steps+=1;self.control_flag_words+=sum(len(x) if isinstance(x,list) else 1 for x in pre_reads+reads)
        return dict(step=self.steps,active_groups=active,contact_storage=selected,constraint_rows=self.compact.contract['constraint_rows'],
            newton_iterations=iterations,control_reads=len(pre_reads)+len(reads))

    def reset(self,qpos,qvel,ctrl):
        self.compact=self.full_compact;self.newton=self.compact.programs['newton'];super().reset(qpos,qvel,ctrl)

    def runtime_metadata(self):
        result=super().runtime_metadata()
        result['expanded_ground_storage']=dict(selection_counts=dict(self.selection_counts),ground_rows=246,full_rows=24984,
            observer_rows=37521,preserved_joint_limit_rows=36,all_original_pairs_preserved=True,physics_cpu_fallback=False,
            native_bridge_sha256=digest(directory()/'native.json'))
        return result
