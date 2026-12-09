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


import copy
inp,y=torch.load(r/'generated/act_io.pt',weights_only=True)
out=Path('/workspace/workspace/outputs/vla7/act_encoder_diagnostics.json')
report={'protocol':'same archived ALOHA input on all iterations, no optimizer. Capture selected layer outputs; exposed intermediate tensors can change fusion.', 'iterations':[]}
torch.set_num_threads(4)
names=['normalize_inputs','model.backbone.conv1','model.backbone.layer1','model.backbone.layer2','model.backbone.layer3','model.backbone.layer4','model.encoder','model.decoder','model.action_head','unnormalize_outputs']
def register(net,store):
    def extract(o):
        if isinstance(o,dict):return next((o[k] for k in ('action','observation.images.top','feature_map') if k in o),next(iter(o.values())))
        if isinstance(o,(list,tuple)):return o[0]
        return o
    handles=[]
    for n,mod in net.named_modules():
        if n in ('model.encoder_latent_input_proj','model.encoder_robot_state_input_proj','model.encoder_cam_feat_pos_embed','model.encoder_img_feat_input_proj','model.encoder','model.decoder','model.action_head') or n.startswith('model.encoder.layers.0.') and n.rsplit('.',1)[-1] in ('self_attn','linear1','linear2','norm1','norm2') or n in ('model.encoder.layers.0','model.encoder.layers.1','model.encoder.layers.2','model.encoder.layers.3'):
            def hook(layer,args,o,n=n):store[n]=extract(o).detach()
            handles.append(mod.register_forward_hook(hook))
    return handles
def run(net,dev):
    return net.predict_action_chunk({'observation.images.top':inp[0].to(dev),'observation.state':inp[1].to(dev)})
cpu={};register(m,cpu)
with torch.no_grad():cpu['action']=run(m,'cpu')
net=ACTPolicy(ACTConfig(**cfg));net.load_state_dict(m.state_dict());net.eval()
device=torch_xla.device()
torch_xla.set_custom_compile_options({'optimization_level':'0','math_fidelity':'hifi4','fp32_dest_acc_en':'true'})
net.to(device);values={};register(net,values)
for i in range(3):
    with torch.no_grad():values['action']=run(net,device)
    torch_xla.sync(wait=True);measure={}
    for k in cpu:
        ref=cpu[k].double();y=values[k].cpu().double();sel=y.isfinite()&ref.isfinite()
        measure[k]=dict(elements=ref.numel(),nonfinite=int((~y.isfinite()).sum()),mae=float((y[sel]-ref[sel]).abs().mean()) if sel.any() else None,maxabs=float((y[sel]-ref[sel]).abs().max()) if sel.any() else None)
    report['iterations'].append(measure);out.write_text(json.dumps(report,indent=2,allow_nan=False));print(i,measure['action'],flush=True)
