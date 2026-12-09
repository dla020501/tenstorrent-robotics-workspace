"""Exact-order reduction in constraint assembly, retaining parallel direction."""
from .storage import DATA,read_json
from .mujoco_g29_status import closed
from .decplm_world import Program
from .mujoco_batch_newton_parallel_direction import BatchContactSolver as PreviousSolver,MixedBatchSolver as PreviousMixed

class BatchContactSolver(PreviousSolver):
    def __init__(self,device,utils,metadata):
        super().__init__(device,utils,metadata)
        folder=DATA/'decplm/mujoco-adaptive/constraint-exact-v1';proof=read_json(folder/'export.json')
        assert proof['passed'] and closed(proof['sources_sha256']) and closed(proof['outputs_sha256'])
        self.constraints=Program(folder/'codegen/graph_0',utils)
        self.programs=[self.constraints,self.iteration]

class MixedBatchSolver(PreviousMixed):
    def __init__(self,device,utils,metadata):
        super().__init__(device,utils,metadata)
        self.compact=BatchContactSolver(device,utils,metadata)
        self.programs=[*self.compact.programs,self.full_constraints,self.full_newton]
