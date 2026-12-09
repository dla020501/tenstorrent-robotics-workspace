"""Program-compatible split Newton with persistent direction storage."""
from .storage import DATA
from .decplm_world import Program
from .mujoco_newton_direction_runtime import DeviceNewtonDirection


class SplitNewtonProgram:
    def __init__(self,device,utils):
        folder=DATA/'decplm/mujoco-adaptive/newton-split-v1'
        self.linear=Program(folder/'linear/codegen/graph_0',utils)
        self.search=Program(folder/'search/codegen/graph_0',utils)
        self.direction=DeviceNewtonDirection(device,utils)
        self.ttnn=self.linear.ttnn;self.programs=[self.linear,self.search]

    def prepare_trace(self,values,device):
        self.linear.prepare_trace([values[n] for n in (0,1,2,4,5,6,7)],device)
        direction=self.direction(*self.linear.output_slots)
        self.search.prepare_trace([direction,*values],device)
        self.output_slots=self.search.output_slots

    def __call__(self,values):
        if len(values)!=8:raise ValueError('All original Newton inputs required')
        matrix,gradient=self.linear([values[n] for n in (0,1,2,4,5,6,7)])
        direction=self.direction(matrix,gradient)
        return self.search([direction,*values])
