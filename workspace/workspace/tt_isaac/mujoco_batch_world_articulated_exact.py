"""Exact-order SFPU reductions in COM, CRB and velocity articulated graphs."""
from .storage import DATA,read_json
from .mujoco_g29_status import closed
from .decplm_world import Program
from .mujoco_batch_world_exact_linear import BatchWorld as PreviousWorld

class BatchWorld(PreviousWorld):
    def __init__(self,device,utils,initial,parameters):
        super().__init__(device,utils,initial,parameters)
        folder=DATA/'decplm/mujoco-adaptive/articulated-exact-v1';proof=read_json(folder/'export.json')
        assert proof['passed'] and closed(proof['sources_sha256']) and closed(proof['outputs_sha256'])
        for name in ('com_pos','crb','fwd_velocity'):self.dynamics.programs[name]=Program(folder/name/'codegen/graph_0',utils)
        self.traced_programs=[p for name,p in self.dynamics.programs.items() if name!='fwd_actuation']+self.solver.programs
