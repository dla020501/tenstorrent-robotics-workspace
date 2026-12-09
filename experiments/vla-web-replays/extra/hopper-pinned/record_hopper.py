"""Record the deterministic trained 320-frame SAC checkpoint in Hopper-v5."""
import json
from pathlib import Path
from ttrl.train.record import record_video
folder=Path(__file__).resolve().parent
checkpoint='/workspace/workspace/outputs/tt_research_readiness/hopper_sfpi/checkpoint-best.npz'
result=record_video(checkpoint,str(folder/'hopper-npu.mp4'),episodes=1,seed=10001,chip=17)
(folder/'result.json').write_text(json.dumps(result,indent=2))
