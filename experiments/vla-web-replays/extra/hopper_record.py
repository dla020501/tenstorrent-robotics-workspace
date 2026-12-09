import json
from pathlib import Path
import os
from ttrl.engine.device import scope
# The source checkout keeps the board descriptor beside its Python package.
descriptor = Path(os.environ['TT_METAL_HOME']) / 'tt_metal/fabric/mesh_graph_descriptors/p100_mesh_graph_descriptor.textproto'
assert descriptor.is_file()
scope.mesh_graph_descriptor_path = lambda: str(descriptor)
from ttrl.train.record import record_video
base=Path(__file__).resolve().parent
checkpoint='/workspace/workspace/outputs/tt_research_readiness/hopper_sfpi/checkpoint-best.npz'
result=record_video(checkpoint,str(base/'hopper.mp4'),episodes=1,seed=10001,chip=12)
(base/'hopper.json').write_text(json.dumps(result,indent=2))
