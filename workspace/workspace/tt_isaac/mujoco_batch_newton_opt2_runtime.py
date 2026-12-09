"""Original fused iteration using separately exported optimization-level-2 graphs."""
from .storage import DATA,read_json
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed
from .decplm_world import Program
from .mujoco_batch_newton_fused import BatchContactSolver as PreviousSolver,FusedIteration
from .mujoco_batch_fallback_runtime_v3 import MixedBatchSolver as PreviousMixed


class BatchContactSolver(PreviousSolver):
    def __init__(self,device,utils,metadata):
        folder=DATA/'decplm/mujoco-adaptive/batch-newton-opt2-v1';proof=read_json(folder/'export.json')
        assert proof['passed'] and proof['compiler_options']=={'optimization_level':2,'math_fidelity':'hifi4','fp32_dest_acc_en':'true'} and closed(proof['sources_sha256'])
        super().__init__(device,utils,metadata)
        for name in ('linear','search'):
            graph=folder/name/'codegen/graph_0';assert digest(graph/'main.py')==proof['graphs_sha256'][name];setattr(self,name,Program(graph,utils))
        self.iteration=FusedIteration(self.linear,self.direction,self.search,device)
        self.programs=[self.constraints,self.iteration]


class MixedBatchSolver(PreviousMixed):
    def __init__(self,device,utils,metadata):
        super().__init__(device,utils,metadata)
        self.compact=BatchContactSolver(device,utils,metadata)
        self.programs=[*self.compact.programs,self.full_constraints,self.full_newton]
