from pathlib import Path
import time,json
import torch
from vector_backend import TTBackend
R=Path(__file__).resolve().parent
b=torch.load(R/'generated/smol_expert_layer_inputs.pt',weights_only=True);device=TTBackend()
result=dict(scope='Isolated gate_proj in expert block 0, actual held-out LIBERO demonstration features and upstream flow-loss gradient. No full-expert update or rollout.',sample_flow_loss=b['loss'])
try:
    def stage(name,x,y,ref):
        start=time.monotonic()
        out=device.mm(x,y);seconds=time.monotonic()-start
        err=(out.float()-ref.float()).abs()
        return dict(shape=[*x.shape,y.shape[1]],mae=float(err.mean(dtype=torch.float32)),max=float(err.max()),finite=bool(out.isfinite().all()),seconds=seconds)
    x=b['x'];dy=b['dy'];w=b['w']
    result['forward']=stage('forward',x,w.T,b['y'])
    result['backward_input']=stage('dx',dy,w,dy@w)
    result['backward_weight']=stage('dw',dy.T,x,b['gold_weight_grad'])
    (R/'results'/'smol_expert_layer.json').write_text(json.dumps(result,indent=2)+'\n')
finally:device.close()
