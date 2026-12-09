import os,sys,json,ast,h5py,torch,numpy as np,types
from pathlib import Path
from PIL import Image
from torch import nn
from tt_smolvla.tt_backend import TTBackend,TTLinear
from transformers import AutoProcessor,Qwen2VLForConditionalGeneration
root=Path(__file__).parent.resolve();src=root/'src/DexVLA';sys.path[:0]=[str(src),str(src/'policy_heads')]
from qwen2_vla.utils.fusion_modules import ActionProjector,FiLM
from models.unet_diffusion.modeling_unet_diffusion import ConditionalUnet1D,UnetDiffusionPolicyConfig
from models.transformer_diffusion.modeling_scaledp import ScaleDP,ScaleDPPolicyConfig
torch.set_num_threads(4);torch.manual_seed(51)
qp=root/'downloads/Qwen2-VL-2B-Instruct'
q=Qwen2VLForConditionalGeneration.from_pretrained(qp,torch_dtype=torch.bfloat16,attn_implementation='eager').eval()
processor=AutoProcessor.from_pretrained(qp)
fusion=nn.Module()
fusion.input_action_proj=ActionProjector(1536,1536);fusion.reasoning_action_proj=ActionProjector(1536,1536);fusion.reasoning_film=FiLM(feature_dim=1536,condition_dim=1536)
fusion.eval();py=src/'qwen2_vla/models/modeling_qwen2_vla.py'
f=next(n for n in ast.walk(ast.parse(py.read_text())) if isinstance(n,ast.FunctionDef) and n.name=='film_forward')
scope={'torch':torch};exec(compile(ast.Module([f],[]),str(py),'exec'),scope)
with h5py.File(root/'demos/dex/episode_47.hdf5') as h:
    aa=h['action'][:];ss=h['observations/qpos'][:]
def norm(z,ref):return (z-ref.mean(0))/np.maximum(ref.std(0),.01)
samples=[]
for ep,t in [(47,24),(47,68),(48,42)]:
    with h5py.File(root/f'demos/dex/episode_{ep}.hdf5') as h:
        imgs=[Image.fromarray(h['observations/images/'+c][t]).resize((320,240)) for c in ('cam_high','cam_left_wrist','cam_right_wrist')]
        instruction=h['language_raw'][0].decode();reason=h['substep_reasonings'][t].decode()
        user=[{'role':'user','content':[{'type':'image'}]*3+[{'type':'text','text':instruction}]}]
        prompt=processor.apply_chat_template(user,tokenize=False,add_generation_prompt=True)
        inp=processor(text=[prompt+reason],images=imgs,return_tensors='pt')
        inputs={k:(v.bfloat16() if v.is_floating_point() else v) for k,v in inp.items()}
        tail=len(processor.tokenizer(reason,add_special_tokens=False).input_ids);labels=inputs['input_ids'].clone();labels[:,:-max(1,tail)]=-100
        with torch.no_grad():
            hs=q(**inputs,output_hidden_states=True,use_cache=False).hidden_states[-1].float()
            feat=scope['film_forward'](fusion,labels,inputs['input_ids'],hs)
        samples.append((torch.tensor(norm(h['action'][t:t+50],aa),dtype=torch.float32)[None],torch.tensor(norm(h['observations/qpos'][t],ss),dtype=torch.float32)[None],feat.clone()))
del q
be=TTBackend(device_ids=[0])
for n in sys.argv[1:] or ('divla','dexvla'):
    torch.manual_seed(51)
    if n=='divla':
        net=ConditionalUnet1D(UnetDiffusionPolicyConfig(action_dim=14,state_dim=14,global_cond_dim=1536,prediction_horizon=16));loaded=0
        net.diffusion_step_encoder[0].dtype=torch.float32
        # The conditioning projection is used in both training and sampling.
        layer='combine'
    else:
        net=ScaleDP(ScaleDPPolicyConfig(action_dim=14,state_dim=14,cond_dim=1536,prediction_horizon=50,model_size='ScaleDP_L'))
        pre=torch.load(root/'downloads/scale_dp_l/open_scale_dp_l_backbone.ckpt',weights_only=True,mmap=True,map_location='cpu')['nets']['nets']
        dd={k.removeprefix('policy.noise_pred_net.'):v for k,v in pre.items() if k.startswith('policy.noise_pred_net.') and 'cond_obs_emb' not in k}
        loaded=len(dd);print(net.load_state_dict(dd,strict=False),flush=True);layer='linear'
        net.t_embedder.mlp.register_forward_pre_hook(lambda module,args:(args[0].float(),))
    net.eval().requires_grad_(False)
    parent=net if n=='divla' else net.final_layer
    head=TTLinear(getattr(parent,layer),be);setattr(parent,layer,head);head.requires_grad_(True)
    init={k:v.clone() for k,v in head.state_dict().items()}
    H=16 if n=='divla' else 50
    def loss(i):
        torch.manual_seed(210+i);a,state,hs=samples[i]
        return net(actions=a[:,:H],hidden_states=hs,states=state,is_pad=torch.zeros(1,H,dtype=torch.bool))['loss']
    def predict(i):
        torch.manual_seed(410+i);a,state,hs=samples[i]
        xt=torch.randn(1,H,14)
        net.noise_scheduler.set_timesteps(net.num_inference_timesteps)
        for t in net.noise_scheduler.timesteps:
            eps=net.model_forward(xt,t,global_cond=hs,states=state)
            xt=net.noise_scheduler.step(eps,t,xt).prev_sample
        return xt.detach().clone()
    res={'scope':'official action expert; Qwen2-VL 2B backbone frozen; original film_forward with seeded untrained fusion projections; two real robot HDF5 episodes','pretrained_expert_tensors_loaded':loaded,'refined_layer':layer,'parameters':sum(v.numel() for v in head.parameters()),'training':{},'rollouts':[]}
    before={};after={}
    for mode in ['cpu','tt']:
        be.enabled=mode=='tt';head.load_state_dict(init)
        with torch.no_grad(): v0=[float(loss(i)) for i in range(3)];before[mode]=predict(2)
        opt=torch.optim.SGD(head.parameters(),lr=.0001)
        for i in range(2):
            opt.zero_grad();loss(i).backward();opt.step()
        with torch.no_grad():vf=[float(loss(i)) for i in range(3)];after[mode]=predict(2)
        res['training'][mode]={'before':v0,'after':vf};print(n,mode,v0,vf,flush=True)
    d=before['cpu']-before['tt'];res.update(mae=float(abs(d).mean()),maxabs=float(abs(d).max()),trained_action_mae=float(abs(after['cpu']-after['tt']).mean()),values=d.numel(),counts=dict(be.counts))
    Path('/workspace/workspace/outputs/vla7',n+'.json').write_text(json.dumps(res,indent=2))
    for _,v in be.cache.values():be.tt.deallocate(v)
    be.cache.clear();be.counts.clear();del net
be.close()
