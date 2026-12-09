"""Preserve original FP32 halving order in every Newton search reduction."""
from .storage import DATA,read_json
from .decplm_parameter_world import digest
from .decplm_world import Program
from .mujoco_g29_status import closed
from .mujoco_batch_newton_fused import FusedIteration
from .mujoco_batch16_world_v2 import BatchWorld as PreviousWorld

class BatchWorld(PreviousWorld):
    def __init__(self,device,utils,initial,parameters):
        super().__init__(device,utils,initial,parameters)
        folder=DATA/'decplm/mujoco-adaptive/batch16-newton-v1';proof=read_json(folder/'export.json');assert proof['passed'] and closed(proof['sources_sha256'])
        graph=folder/'search/codegen/graph_0';assert digest(graph/'main.py')==proof['graphs_sha256']['search']
        compact=self.solver.compact;compact.search=Program(graph,utils);compact.iteration=FusedIteration(compact.linear,compact.direction,compact.search,device)
        compact.programs=[compact.constraints,compact.iteration];self.solver.programs=[*compact.programs,self.solver.full_constraints,self.solver.full_newton]
        self.traced_programs=[*self.dynamics.programs.values(),*self.solver.programs]
