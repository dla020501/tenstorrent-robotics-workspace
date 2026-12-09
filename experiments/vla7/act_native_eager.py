from pathlib import Path
import json,os,time,torch,torch_xla,torch_xla.debug.metrics as metrics
r=Path(__file__).resolve().parent
out=Path('/workspace/workspace/outputs/vla7/act_eager_native.json')
torch.set_num_threads(2)

import sys,pydantic
r=Path(__file__).resolve().parent
sys.path[:0]=[str(r/'src/lerobot033/src'),str(r/'smolvision'),str(r/'robotpy'),str(r/'py')]
sys.path.extend(['/workspace/workspace/.venv/lib/python3.12/site-packages','/data/s2/minseok/vla-jepa/bundle-runtime/opt/tt-venv/lib/python3.12/site-packages'])
from safetensors.torch import load_file
from lerobot.policies.act.modeling_act import ACTPolicy,ACTConfig
from lerobot.configs.types import PolicyFeature,FeatureType,NormalizationMode
ck=r/'downloads/act_aloha_sim_transfer_cube_human'
cfg=json.loads((ck/'config.json').read_text())
cfg.pop('type');cfg.update(device='cpu',pretrained_backbone_weights=None)
for k in ['input_features','output_features']:
    cfg[k]={j:PolicyFeature(FeatureType(v['type']),tuple(v['shape'])) for j,v in cfg[k].items()}
cfg['normalization_mapping']={k:NormalizationMode(v) for k,v in cfg['normalization_mapping'].items()}
m=ACTPolicy(ACTConfig(**cfg));m.load_state_dict(load_file(ck/'model.safetensors'));m.eval()

inp,y=torch.load(r/'generated/act_io.pt',weights_only=True)
res=dict(input=[list(t.shape) for t in inp],reference_shape=list(y.shape),reference_nonfinite=int((~y.isfinite()).sum()),torch=torch.__version__,torch_xla=torch_xla.__version__,parameters=sum(p.numel() for p in m.parameters()),stage='device_setup')
def save():out.write_text(json.dumps(res,indent=2))
save()
try:
    d=torch_xla.device()
    torch_xla.set_custom_compile_options({'optimization_level':'0','math_fidelity':'hifi4','fp32_dest_acc_en':'true'})
    metrics.clear_all()
    res['stage']='move_to_xla';save()
    m.to(d)
    res['stage']='model_forward';save()
    with torch.no_grad(): pred=m.predict_action_chunk({'observation.images.top':inp[0].to(d),'observation.state':inp[1].to(d)})
    res['stage']='sync';save()
    torch_xla.sync(wait=True)
    p=pred.cpu()
    res.update(stage='completed',nonfinite=int((~p.isfinite()).sum()),mae=float((p-y).abs().mean()),maxabs=float((p-y).abs().max()),aten_fallbacks={k:metrics.counter_value(k) for k in metrics.counter_names() if k.startswith('aten::')})
except Exception as e:
    res['error']=repr(e)[:4000];raise
finally:save()
