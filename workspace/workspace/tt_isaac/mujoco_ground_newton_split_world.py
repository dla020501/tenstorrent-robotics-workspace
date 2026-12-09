"""Original ground 246 rows and CAD 228 selected rows use split Newton."""
from .storage import DATA
from .mujoco_broadphase_fused_world import MujocoBroadphaseWorld as PreviousWorld,require as previous_require
from .mujoco_ground_newton_split_runtime import GroundSplitProgram


def require():
    previous_require()
    from .mujoco_ground_newton_split_status import status
    if not status(DATA/'decplm/mujoco-adaptive/ground-newton-split-v1')['native_verified']:
        raise ValueError('Independent ground split Newton component audit required')


class MujocoGroundSplitWorld(PreviousWorld):
    def __init__(self):
        require();self.ground_split_installed=False
        super().__init__()

    def capture_programs(self):
        if not self.ground_split_installed:
            self.ground_split=GroundSplitProgram(self.device,self.utils)
            self.ground_compact.programs['newton']=self.ground_split
            self.trace_programs.extend(self.ground_split.programs)
            self.ground_split_installed=True
        return super().capture_programs()

    def runtime_metadata(self):
        result=super().runtime_metadata()
        result.pop('dense_broadphase',None)
        result['ground_split_newton']=dict(constraint_rows=246,contact_slots=70,joint_limit_rows=36,
            linear_replays=self.ground_split.linear.replays,search_replays=self.ground_split.search.replays,
            direction_arithmetic='software FP64 on device RISC',physics_cpu_fallback=False)
        return result
