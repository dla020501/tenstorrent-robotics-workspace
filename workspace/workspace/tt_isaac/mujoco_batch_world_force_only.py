"""Keep smooth forces and remove the overwritten inverse-acceleration graph."""
from .storage import DATA,read_json
from .mujoco_g29_status import closed
from .decplm_world import Program
from .mujoco_batch_world_sfpu_search import BatchWorld as PreviousWorld


class BatchWorld(PreviousWorld):
    def __init__(self,device,utils,initial,parameters):
        super().__init__(device,utils,initial,parameters)
        folder=DATA/'decplm/mujoco-adaptive/batch-force-only-v1';proof=read_json(folder/'export.json')
        assert proof['passed'] and closed(proof['sources_sha256']) and closed(proof['outputs_sha256'])
        self.dynamics.contract=read_json(folder/'contract.json')
        self.dynamics.programs['fwd_acceleration']=Program(folder/'codegen/graph_0',utils)
        self.traced_programs=[p for name,p in self.dynamics.programs.items() if name!='fwd_actuation']+self.solver.programs
