from pathlib import Path
import json,os,time,torch,torch_xla,torch_xla.debug.metrics as metrics
r=Path('/data/s2/minseok/vla7')
out=Path('/workspace/workspace/outputs/vla7/act_eager_native.json')
torch.set_num_threads(2)

import sys,pydantic
r=Path('/data/s2/minseok/vla7')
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


from unittest.mock import patch
import traceback
root=r
cpu_state={k:v.clone() for k,v in m.state_dict().items()}
batches=torch.load(r/'generated/act_train_inputs.pt',weights_only=True)
report=dict(steps=2,scope='full ACT model, official CVAE and L1 losses, dropout off, identical explicit posterior noise, two SGD updates lr1e-5; CPU and whole TT-XLA eager graph',parameters=sum(v.numel() for v in m.parameters() if v.requires_grad),results={})
out=Path(__file__).parent/'act-full/result.json'
def save():out.write_text(json.dumps(report,indent=2))
torch.set_num_threads(4)
from act_norm import patch as install_vector_norm
from act_conv import patch as install_conv
torch.autograd.set_multithreading_enabled(False)
for mode in ['cpu','tt']:
    res=dict(train=[],heldout=[]);report['results'][mode]=res
    model=ACTPolicy(ACTConfig(**cfg));model.load_state_dict(cpu_state)
    res['vector_layer_norms']=install_vector_norm(model)
    res['rewritten_conv_backward']=install_conv(model)
    model.train()
    for layer in model.modules():
        if isinstance(layer,torch.nn.Dropout):layer.eval()
        if isinstance(layer,torch.nn.MultiheadAttention):layer.dropout=0.
        if isinstance(layer,torch.nn.modules.batchnorm._BatchNorm):layer.eval()
    dev=torch.device('cpu') if mode=='cpu' else torch_xla.device()
    if mode=='tt':torch_xla.set_custom_compile_options({'optimization_level':'0','math_fidelity':'hifi4','fp32_dest_acc_en':'true'})
    model.to(dev)
    inputs=[{k:v.to(dev) for k,v in b.items()} for b in batches]
    opt=torch.optim.SGD([v for v in model.parameters() if v.requires_grad],lr=1e-5,foreach=False)
    def loss(i):
        def matched_noise(x,*args,**kwargs):
            shape=tuple(x.shape)
            return torch.randn(shape,dtype=x.dtype,generator=torch.Generator().manual_seed(310+i)).to(x.device)
        with patch('torch.randn_like',side_effect=matched_noise):
            return model(dict(inputs[i]))[0]
    def sync():
        if mode=='tt':torch_xla.sync(wait=True)
    try:
        res['stage']='validation before';res['inference_compute']='ordinary FP32 tensor native graph, HiFi4/FP32 accumulator; matrix-engine dot is TF32-capable';res['all_parameters_f32']=all(p.dtype==torch.float32 for p in model.parameters());save()
        with torch.no_grad():res['heldout'].append(float(loss(2).detach().cpu()))
        for i in range(2):
            opt.zero_grad(set_to_none=True);res['stage']='forward '+str(i);save()
            l=loss(i);res['train'].append(float(l.detach().cpu()));res['stage']='backward '+str(i);save();l.backward()
            opt.step();sync()
            res['stage']='validate '+str(i);save()
            with torch.no_grad():res['heldout'].append(float(loss(2).detach().cpu()))
            weights={k:v.detach().cpu() for k,v in model.named_parameters() if v.requires_grad}
            grads=[v.grad.detach().cpu() for v in model.parameters() if v.grad is not None]
            res.setdefault('nonfinite_weights',[]).append(sum(int((~w.isfinite()).sum()) for w in weights.values()))
            res.setdefault('nonfinite_grads',[]).append(sum(int((~g.isfinite()).sum()) for g in grads))
            save();print(mode,i,res,flush=True)
            if res['nonfinite_weights'][-1] or res['nonfinite_grads'][-1]:break
        if res.get('nonfinite_weights')==[0,0]:
            state={k:v.detach().cpu() for k,v in model.state_dict().items()}
            torch.save(state,out.parent/(mode+'.pt'))
            res['executed_fallbacks']=metrics.executed_fallback_ops() if mode=='tt' else []
            res['all_parameters_f32']=all(p.dtype==torch.float32 for p in model.parameters());save()
        res['stage']='finished';save()
    except Exception as e:
        res['executed_fallbacks']=metrics.executed_fallback_ops() if mode=='tt' else []
        res['error']=repr(e)[:4500];save();traceback.print_exc()

from act_full_roll import eval_all
def maker():
    policy=ACTPolicy(ACTConfig(**cfg))
    install_vector_norm(policy);install_conv(policy)
    return policy
if all(report['results'][k]['stage']=='finished' for k in ('cpu','tt')):
    eval_all(out.parent.parent,root,('cpu','tt'),batches,maker,metrics)
