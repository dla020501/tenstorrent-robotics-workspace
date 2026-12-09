"""Three contact-storage sizes in the unchanged complete MuJoCo NPU scene."""
import numpy as np

from .storage import read_json
from .decplm_world import Program,MissingCollisionProgram
from .decplm_compact import CompactSystem
from .generated_runtime import device_only
from .mujoco_phase_world import POSITION,VELOCITY
from .mujoco_dense_world import MujocoDenseWorld
from .decplm_parameter_world import digest


def select_storage(active,force_full=False,force_ground=False,ground_enabled=True):
    if force_full:return 'full'
    active=set(active)
    if not force_ground and active<={'g0'}:return 'g0'
    return 'g0-g5' if ground_enabled and active<={'g0','g5'} else 'full'


def require_ground():
    from .mujoco_ground_variant import checked_native,checked_reference
    d,native=checked_native();reference=checked_reference();contract=read_json(d/'contract.json')
    if any(reference.get(k)!=v for k,v in contract.items() if k!='checked_at'):
        raise ValueError('Ground runtime contract differs from sealed CPU proof')
    if not all(v.get('force_expansion_exact') for v in native['cases']):
        raise ValueError('Every ground-case force expansion must be exact')
    return d,native


class GroundCompact(CompactSystem):
    def __init__(self,world):
        self.directory,_=require_ground();self.contract=read_json(self.directory/'contract.json')
        self.programs={name:Program(self.directory/name/'codegen/graph_0',world.utils)
            for name in ('constraints','newton','expand')}
        self.friction=world.upload(np.load(self.directory/'metadata.npz')['friction'])


class MujocoGroundWorld(MujocoDenseWorld):
    def __init__(self):
        require_ground()  # Incomplete/stale CPU/native proofs never open hardware.
        self.ground_compact=None;self.ground_prepared=False;self.force_ground=False;self.ground_enabled=True
        super().__init__()
        self.selection_counts['g0-g5']=0

    def prepare_traces(self):
        if self.ground_compact is None:self.ground_compact=GroundCompact(self)
        return super().prepare_traces()

    def capture_programs(self):
        if not self.ground_prepared:
            jobs=self.ground_compact.jobs(self)
            with device_only(self.utils):
                for program,values in jobs:program.prepare_trace(values,self.device)
            self.trace_programs.extend(p for p,_ in jobs);del jobs,values
            self.ground_prepared=True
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
        selected=select_storage(active,self.force_full,self.force_ground,self.ground_enabled)
        self.compact={'g0':self.small_compact,'g0-g5':self.ground_compact,'full':self.full_compact}[selected]
        self.newton=self.compact.programs['newton'];self.selection_counts[selected]+=1
        with device_only(self.utils,allow_control_scalars=True,allow_control_vector=len(self.groups)) as reads:
            active=self.assemble_contacts(flags)
            jac,weight,target=self.compact.constraints(self,active);self.program_calls+=1
            self.phase('velocity',VELOCITY)
            iterations=self.solve_standard(self.compact.friction,jac,weight,target)
        self.steps+=1;self.control_flag_words+=sum(len(x) if isinstance(x,list) else 1 for x in pre_reads+reads)
        return dict(step=self.steps,active_groups=active,contact_storage=selected,
            constraint_rows=self.compact.contract['constraint_rows'],newton_iterations=iterations,
            control_reads=len(pre_reads)+len(reads))

    def runtime_metadata(self):
        metadata=super().runtime_metadata()
        metadata['ground_contact_storage']=dict(selection_counts=dict(self.selection_counts),
            contact_slots=self.ground_compact.contract['contact_slots'],constraint_rows=self.ground_compact.contract['constraint_rows'],
            preserved_joint_limit_rows=36,groups=['g0','g5'],full_npu_fallback_preserved=True,
            graphs_sha256={name:p.graph_sha256 for name,p in self.ground_compact.programs.items()},
            native_report_sha256=digest(self.ground_compact.directory/'native.json'),physics_cpu_fallback=False)
        return metadata
