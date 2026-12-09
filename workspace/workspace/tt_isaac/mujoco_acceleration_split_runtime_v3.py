"""Tracked original force graph with a separate device triangular solve."""
from .storage import DATA,read_json
from .decplm_world import Program
from .mujoco_mass_solve_runtime import DeviceMassSolve


class AccelerationProgram:
    def __init__(self,device,utils):
        import torch
        folder=DATA/'decplm/mujoco-adaptive/acceleration-split-v1'
        self.force=Program(folder/'force/codegen/graph_0',utils)
        self.solver=DeviceMassSolve(device,utils);self.device=device;self.utils=utils;self.ttnn=self.force.ttnn
        self.flag=self.ttnn.from_torch(torch.zeros((),dtype=torch.uint32),dtype=self.ttnn.uint32,layout=self.ttnn.ROW_MAJOR_LAYOUT,device=device)
        r=read_json(folder/'reference.json');self.info=dict(input_leaves=[*r['stage']['input_leaves'],r['qLD_leaf']],output_leaves=[*r['stage']['output_leaves'],r['qacc_leaf']]);self.check_status=False
    @property
    def trace(self):return self.force.trace
    @property
    def replays(self):return self.force.replays
    def prepare_trace(self,values,device):
        if len(values)!=9:raise ValueError('Complete original force inputs and factor required')
        self.force.prepare_trace(values[:-1],device)
        self.output_slots=[self.force.output_slots[0],self.solver(values[-1],self.force.output_slots[0])]
        tt=self.ttnn
        tt.copy(tt.reshape(tt.slice(self.solver.raw,[0,109],[1,110],[1,1]),()),self.flag)
    def capture(self):self.force.capture()
    def __call__(self,values):
        if len(values)!=9:raise ValueError('Complete original force inputs and factor required')
        force=self.force(values[:-1])[0];acc=self.solver(values[-1],force);tt=self.ttnn
        tt.copy(tt.reshape(tt.slice(self.solver.raw,[0,109],[1,110],[1,1]),()),self.flag)
        if self.check_status and self.utils.get_scalar_from_tensor(self.flag):raise FloatingPointError('Invalid mass factor or generalized force')
        return [force,acc]
