"""Complete verified gather world with split original smooth acceleration."""
from .storage import DATA,read_json
from .mujoco_g29_status import closed
from .decplm_world import Program
from .mujoco_preconstraint_gather_world import MujocoGatherWorld,require as previous_require
from .mujoco_acceleration_split_runtime_v3 import AccelerationProgram


def require():
    previous_require()
    a=read_json(DATA/'decplm/mujoco-adaptive/acceleration-split-v1/audit.json',{})
    if not a.get('passed') or len(a.get('cases',[]))!=12 or a.get('trace_replays')!=12 or not closed(a.get('sources_sha256')):raise ValueError('Current independent split acceleration component proof required')


class WorldAcceleration(AccelerationProgram):
    copy_into=Program.copy_into
    def __getattr__(self,name):return getattr(self.force,name)
    @property
    def trace(self):return self.force.trace
    @trace.setter
    def trace(self,value):self.force.trace=value
    def prepare_trace(self,values,device):
        super().prepare_trace(values,device)
        self.input_slots=[*self.force.input_slots,self.ttnn.clone(values[-1])]


class MujocoAccelerationWorld(MujocoGatherWorld):
    def __init__(self):
        require();self.acceleration_installed=False;super().__init__();self.acceleration_program.check_status=True
    def prepare_contact_assembly(self):
        super().prepare_contact_assembly()
        if not self.acceleration_installed:
            self.acceleration_program=WorldAcceleration(self.device,self.utils)
            self.stages['fwd_acceleration']=(self.acceleration_program,self.acceleration_program.info)
            self.acceleration_installed=True
    def runtime_metadata(self):
        result=super().runtime_metadata()
        result['split_acceleration']=dict(trace_replays=self.acceleration_program.replays,original_force_inputs=True,applied_joint_and_body_forces_preserved=True,solver='FP64 triangular substitution on device RISC',physics_cpu_fallback=False)
        return result
