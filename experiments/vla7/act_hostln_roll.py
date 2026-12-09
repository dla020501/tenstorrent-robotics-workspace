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


import subprocess,tempfile
from multiprocessing.connection import Listener
import numpy as np
which=sys.argv[1] if len(sys.argv)>1 else 'pretrained'
res=dict(recipe=which,rollouts=[])
out=Path('/workspace/workspace/outputs/vla7')/('act_native_hostln_'+which+'.json')
torch.set_num_threads(4)
d=torch_xla.device()
torch_xla.set_custom_compile_options({'optimization_level':'0','math_fidelity':'hifi4','fp32_dest_acc_en':'true'})
if which!='pretrained':
    m.load_state_dict(torch.load(r/'generated'/('act_weights_'+which+'.pt'),weights_only=True))
import copy
cpu_model=copy.deepcopy(m).eval()
m.to(d)

class HostLayerNorm(torch.nn.Module):
    def __init__(self,source):
        super().__init__()
        self.normalized_shape=source.normalized_shape;self.eps=source.eps
        self.weight=source.weight.detach().cpu() if source.weight is not None else None
        self.bias=source.bias.detach().cpu() if source.bias is not None else None
    def forward(self,x):
        return torch.nn.functional.layer_norm(x.cpu(),self.normalized_shape,self.weight,self.bias,self.eps).to(x.device)
count=0
for name,parent in list(m.model.named_modules()):
    for child,mod in list(parent.named_children()):
        if isinstance(mod,torch.nn.LayerNorm):
            setattr(parent,child,HostLayerNorm(mod));count+=1
res['host_layer_norm_count']=count
with tempfile.TemporaryDirectory() as td:
    sock=td+'/s'
    with Listener(sock) as l:
        child=subprocess.Popen(['bash','-c','source base_env.sh; export PYTHONPATH="$PWD/aloha_deps:$PYTHONPATH"; exec /workspace/workspace/.venv/bin/python -u aloha_rpc.py "$1"','aloha',sock],cwd=r)
        with l.accept() as conn:
            for seed in [0,1,2,42]:
                conn.send(seed)
                health=[];aborted=False
                while True:
                    item=conn.recv()
                    if item[0]=='done':break
                    rgb=torch.from_numpy(item[1].copy()).permute(2,0,1)[None].float()/255
                    st=torch.tensor(item[2],dtype=torch.float32)[None]
                    with torch.no_grad():a=m.predict_action_chunk({'observation.images.top':rgb.to(d),'observation.state':st.to(d)})
                    torch_xla.sync(wait=True)
                    a=a.cpu()
                    with torch.no_grad(): ref=cpu_model.predict_action_chunk({'observation.images.top':rgb,'observation.state':st})
                    finite=torch.isfinite(a)&torch.isfinite(ref)
                    health.append(dict(tt_nonfinite=int((~a.isfinite()).sum()),cpu_nonfinite=int((~ref.isfinite()).sum()),finite_mae=float((a[finite].double()-ref[finite].double()).abs().mean()) if finite.any() else None))
                    if not finite.all():
                        aborted=True;conn.send(None);item=conn.recv();break
                    conn.send(a[0].numpy())
                res['rollouts'].append(dict(seed=seed,aborted_on_invalid_action=aborted,chunk_health=health,**item[1]));out.write_text(json.dumps(res,indent=2));print(res['rollouts'][-1],flush=True)
            conn.send(None)
        child.wait()
