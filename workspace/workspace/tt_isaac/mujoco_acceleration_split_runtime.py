"""One tracked force-assembly plus device triangular-solve program."""
from .storage import DATA,read_json
from .decplm_world import Program
from .mujoco_mass_solve_runtime import DeviceMassSolve


class AccelerationProgram(Program):
    def __init__(self,device,utils):
        import torch
        folder=DATA/'decplm/mujoco-adaptive/acceleration-split-v1'
        super().__init__(folder/'force/codegen/graph_0',utils)
        self.solver=DeviceMassSolve(device,utils);self.device=device;self.utils=utils
        self.flag=self.ttnn.from_torch(torch.zeros((),dtype=torch.uint32),dtype=self.ttnn.uint32,layout=self.ttnn.ROW_MAJOR_LAYOUT,device=device)
        reference=read_json(folder/'reference.json');self.info=dict(input_leaves=[*reference['stage']['input_leaves'],reference['qLD_leaf']],output_leaves=[*reference['stage']['output_leaves'],reference['qacc_leaf']])
        self.check_status=False

    def prepare_trace(self,values,device):
        if len(values)!=9:raise ValueError('Complete original force inputs and factor required')
        self.device=device;tt=self.ttnn
        self.input_slots=[tt.clone(tt.to_layout(v,tt.ROW_MAJOR_LAYOUT)) for v in values]
        force=self.module._main([tt.clone(v) for v in self.input_slots[:-1]])[0]
        acc=self.solver(self.input_slots[-1],force)
        self.output_slots=[tt.clone(tt.to_layout(v,tt.ROW_MAJOR_LAYOUT)) for v in (force,acc)]
        self._run_into_slots();self.fixed_slots_ready=True

    def _run_into_slots(self):
        tt=self.ttnn;force=self.module._main([tt.clone(v) for v in self.input_slots[:-1]])[0]
        acc=self.solver(self.input_slots[-1],force)
        for source,target in zip((force,acc),self.output_slots,strict=True):self.copy_into(source,target)
        # High word of the FP64 status: exactly zero for success, 0x3ff00000 for failure.
        tt.copy(tt.reshape(tt.slice(self.solver.raw,[0,109],[1,110],[1,1]),()),self.flag)

    def __call__(self,values):
        if len(values)!=9:raise ValueError('Complete original force inputs and factor required')
        result=super().__call__(values)
        if self.check_status and self.utils.get_scalar_from_tensor(self.flag):raise FloatingPointError('Invalid mass factor or generalized force')
        return result
