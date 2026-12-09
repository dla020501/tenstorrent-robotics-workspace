"""Ground Program ABI backed by two tracked graphs and a device direction solve."""
import hashlib
from types import SimpleNamespace
from .storage import DATA
from .decplm_world import Program
from .mujoco_newton_direction_runtime import DeviceNewtonDirection
from .mujoco_newton_split_runtime import SplitNewtonProgram


class GroundSplitProgram(SplitNewtonProgram):
    def __init__(self,device,utils):
        folder=DATA/'decplm/mujoco-adaptive/ground-newton-split-v1'
        self.linear=Program(folder/'linear/codegen/graph_0',utils)
        self.search=Program(folder/'search/codegen/graph_0',utils)
        self.direction=DeviceNewtonDirection(device,utils)
        self.ttnn=self.linear.ttnn;self.programs=[self.linear,self.search]
        self.trace=None;self.retain_activations=True;self.module=SimpleNamespace()
        self.graph_sha256=hashlib.sha256((self.linear.graph_sha256+self.search.graph_sha256).encode()).hexdigest()

    @property
    def replays(self):return min(p.replays for p in self.programs)

    @property
    def captures(self):return min(p.captures for p in self.programs)

    def capture(self):
        # The owner lists both real programs in trace_programs, so captures,
        # recaptures and release use the existing allocation-tracked lifecycle.
        return None
