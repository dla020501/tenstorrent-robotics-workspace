"""Keep original Newton equations, parallelizing exact FP64 row calculations."""
from .mujoco_batch_newton_exact_linear_runtime import BatchContactSolver as PreviousSolver,MixedBatchSolver as PreviousMixed
from .mujoco_batch_newton_fused import FusedIteration
from .mujoco_parallel_newton_direction_runtime import DeviceBatchNewtonDirection

class BatchContactSolver(PreviousSolver):
    def __init__(self,device,utils,metadata):
        super().__init__(device,utils,metadata)
        self.direction=DeviceBatchNewtonDirection(device,utils,4)
        self.iteration=FusedIteration(self.linear,self.direction,self.search,device)
        self.programs=[self.constraints,self.iteration]

class MixedBatchSolver(PreviousMixed):
    def __init__(self,device,utils,metadata):
        super().__init__(device,utils,metadata)
        self.compact=BatchContactSolver(device,utils,metadata)
        self.programs=[*self.compact.programs,self.full_constraints,self.full_newton]
