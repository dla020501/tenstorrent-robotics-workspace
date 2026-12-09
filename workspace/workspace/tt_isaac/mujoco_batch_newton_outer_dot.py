"""Fuse exact FP32 Hessian products and reductions, retaining constraint checks."""
from .storage import DATA,read_json
from .mujoco_g29_status import closed
from .decplm_world import Program
from .mujoco_batch_newton_fused import FusedIteration
from .mujoco_batch_newton_constraint_exact import BatchContactSolver as PreviousSolver,MixedBatchSolver as PreviousMixed

class BatchContactSolver(PreviousSolver):
    def __init__(self,device,utils,metadata):
        super().__init__(device,utils,metadata)
        folder=DATA/'decplm/mujoco-adaptive/batch-newton-outer-dot-v1';proof=read_json(folder/'export.json')
        assert proof['passed'] and closed(proof['sources_sha256']) and closed(proof['outputs_sha256'])
        self.linear=Program(folder/'linear/codegen/graph_0',utils)
        self.iteration=FusedIteration(self.linear,self.direction,self.search,device)
        self.programs=[self.constraints,self.iteration]

class MixedBatchSolver(PreviousMixed):
    def __init__(self,device,utils,metadata):
        super().__init__(device,utils,metadata)
        self.compact=BatchContactSolver(device,utils,metadata)
        self.programs=[*self.compact.programs,self.full_constraints,self.full_newton]
