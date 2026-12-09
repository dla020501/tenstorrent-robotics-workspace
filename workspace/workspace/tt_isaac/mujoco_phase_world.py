"""Full original MuJoCo scene with fewer native trace submission boundaries.

Reuses the validated MJX-derived graphs and Newton/implicit solver. It changes
submission grouping only: no PhysX rows, collision filtering, model reduction,
or CPU physics replacement. Missing active narrowphases remain hard errors.
"""
import os

from .decplm_world import NpuWorld,MissingCollisionProgram
from .generated_runtime import device_only

POSITION=('kinematics','com_pos','crb','factor_m','transmission')
VELOCITY=('fwd_velocity','fwd_actuation','fwd_acceleration')


def configure():
    os.environ.update(TT_VISIBLE_DEVICES='0',TT_ISAAC_GRAPH_TRACE='1',TT_ISAAC_COMPACT_CONTACTS='1',
        TT_ISAAC_BROADPHASE_VARIANT='flat2d',TT_ISAAC_DYNAMICS_VARIANT='flat2d',
        TT_ISAAC_COUPLED_DRIVES='0',TT_ISAAC_JOINT_SPEED_LIMITS='0',TT_ISAAC_AUDIT_BROADPHASE='0',
        TT_ISAAC_TRACE_BROADPHASE='0',TT_ISAAC_FIXED_CONTACT_ASSEMBLY='1',TT_METAL_TRACE_ALLOC_TRACKING='1')


class MujocoPhaseWorld(NpuWorld):
    def __init__(self,method='program-traces'):
        if method not in ('program-traces','phase-traces'):raise ValueError('Unknown MuJoCo trace submission method')
        self.method=method;self.phase_traces={};self.phase_replays={};self.phase_captures={}
        configure()
        super().__init__()
        if self.coupled_solver is not None or self.velocity_limiter is not None:
            raise ValueError('MuJoCo performance path requires the unchanged Newton/implicit force law')

    def capture_programs(self):
        if self.method=='program-traces':return super().capture_programs()
        stages=set(POSITION+VELOCITY)
        grouped={id(p) for name,(p,_) in self.stages.items() if name in stages}
        with device_only(self.utils):
            # Warm the complete copy/stage sequences before any scratch region
            # is captured. All program/state buffers already exist here.
            for names in (POSITION,VELOCITY):
                for name in names:self.stage(name)
            for program in self.trace_programs:
                if id(program) in grouped or (program is self.broadphase and not self.trace_broadphase):continue
                program.capture()
            for key,names in (('position',POSITION),('velocity',VELOCITY)):
                self.ttnn.synchronize_device(self.device)
                trace=self.ttnn.begin_trace_capture(self.device,cq_id=0)
                try:
                    for name in names:self.stage(name)
                finally:self.ttnn.end_trace_capture(self.device,trace,cq_id=0)
                self.phase_traces[key]=trace;self.phase_replays[key]=0
                self.phase_captures[key]=self.phase_captures.get(key,0)+1
                print('MUJOCO_PHASE_CAPTURED',key,flush=True)

    def phase(self,key,names):
        if self.method=='program-traces':
            for name in names:self.stage(name)
        else:
            # Keep the existing allocation tracker and blocking ownership
            # boundary; only five/three per-program submissions become one.
            self.ttnn.synchronize_device(self.device)
            self.ttnn.execute_trace(self.device,self.phase_traces[key],cq_id=0,blocking=True)
            self.phase_replays[key]+=1;self.program_calls+=len(names)

    def step(self):
        with device_only(self.utils,allow_control_vector=len(self.groups)) as pre_reads:
            if self.actions is not None:
                control=self.control([self.get('qpos'),self.get('qvel'),*self.actions])[0]
                self.assign(self.names['ctrl'],control);self.program_calls+=1
            self.phase('position',POSITION)
            broad=self.broadphase([self.get('geom_xpos'),self.get('geom_xmat')]);self.program_calls+=1
            self.last_broadphase=broad;flags=self.utils.get_control_flags(broad[1])
        missing=[g['id'] for g,flag in zip(self.groups,flags) if flag and g['id'] not in self.collisions]
        if missing:raise MissingCollisionProgram(missing)
        with device_only(self.utils,allow_control_scalars=True,allow_control_vector=len(self.groups)) as reads:
            active=self.assemble_contacts(flags)
            jac,weight,target=self.compact.constraints(self,active)
            friction=self.compact.friction;self.program_calls+=1
            self.phase('velocity',VELOCITY)
            iterations=self.solve_standard(friction,jac,weight,target)
        self.steps+=1;self.control_flag_words+=sum(len(x) if isinstance(x,list) else 1 for x in pre_reads+reads)
        return dict(step=self.steps,active_groups=active,newton_iterations=iterations,
            control_reads=len(pre_reads)+len(reads))

    def release_traces(self):
        if self.device is not None:
            self.ttnn.synchronize_device(self.device)
            for trace in self.phase_traces.values():self.ttnn.release_trace(self.device,trace)
        self.phase_traces={}
        super().release_traces()

    def close(self):
        if self.device is not None:
            self.ttnn.synchronize_device(self.device)
            for trace in self.phase_traces.values():self.ttnn.release_trace(self.device,trace)
            self.phase_traces={}
        super().close()

    def runtime_metadata(self):
        return {**super().runtime_metadata(),'mujoco_submission':dict(method=self.method,
            grouped_stages=dict(position=list(POSITION),velocity=list(VELOCITY)),
            phase_replays=dict(self.phase_replays),phase_captures=dict(self.phase_captures),
            mathematical_graphs_changed=False,physics_cpu_fallback=False)}
