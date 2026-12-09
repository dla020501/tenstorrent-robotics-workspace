import os,sys,json,ast,h5py,torch,numpy as np,types
from pathlib import Path
from PIL import Image
from torch import nn
from common import *
from transformers import AutoProcessor,Qwen2VLForConditionalGeneration
root=OLD;src=root/'src/DexVLA';sys.path[:0]=[str(src),str(src/'policy_heads')]
from qwen2_vla.utils.fusion_modules import ActionProjector,FiLM
from models.unet_diffusion.modeling_unet_diffusion import ConditionalUnet1D,UnetDiffusionPolicyConfig
from models.transformer_diffusion.modeling_scaledp import ScaleDP,ScaleDPPolicyConfig
torch.set_num_threads(4);torch.manual_seed(51)
qp=root/'downloads/Qwen2-VL-2B-Instruct'
q=Qwen2VLForConditionalGeneration.from_pretrained(qp,torch_dtype=torch.float32,attn_implementation='eager').eval()
processor=AutoProcessor.from_pretrained(qp)
fusion=nn.Module()
fusion.input_action_proj=ActionProjector(1536,1536);fusion.reasoning_action_proj=ActionProjector(1536,1536);fusion.reasoning_film=FiLM(feature_dim=1536,condition_dim=1536)
fusion.eval();py=src/'qwen2_vla/models/modeling_qwen2_vla.py'
f=next(n for n in ast.walk(ast.parse(py.read_text())) if isinstance(n,ast.FunctionDef) and n.name=='film_forward')
scope={'torch':torch};exec(compile(ast.Module([f],[]),str(py),'exec'),scope)
with h5py.File(root/'demos/dex/episode_47.hdf5') as h:
    aa=h['action'][:];ss=h['observations/qpos'][:]
def norm(z,ref):
    z=np.asarray(z,dtype=np.float32);ref=np.asarray(ref,dtype=np.float32)
    return (z-ref.mean(0,dtype=np.float32))/np.maximum(ref.std(0,dtype=np.float32),np.float32(.01))
samples=[]
for ep,t in [(47,24),(47,68),(48,42)]+[(48,t) for t in (0,64,128,192,256,320)]:
    with h5py.File(root/f'demos/dex/episode_{ep}.hdf5') as h:
        imgs=[Image.fromarray(h['observations/images/'+c][t]).resize((320,240)) for c in ('cam_high','cam_left_wrist','cam_right_wrist')]
        instruction=h['language_raw'][0].decode();reason=h['substep_reasonings'][t].decode()
        user=[{'role':'user','content':[{'type':'image'}]*3+[{'type':'text','text':instruction}]}]
        prompt=processor.apply_chat_template(user,tokenize=False,add_generation_prompt=True)
        inp=processor(text=[prompt+reason],images=imgs,return_tensors='pt')
        inputs={k:(v.float() if v.is_floating_point() else v) for k,v in inp.items()}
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
        net=ConditionalUnet1D(UnetDiffusionPolicyConfig(action_dim=14,state_dim=14,global_cond_dim=1536,prediction_horizon=16));loaded=0;missing=[];unexpected=[];pre_keys=[];selected=[]
        net.diffusion_step_encoder[0].dtype=torch.float32
        # The conditioning projection is used in both training and sampling.
        layer='combine'
    else:
        net=ScaleDP(ScaleDPPolicyConfig(action_dim=14,state_dim=14,cond_dim=1536,prediction_horizon=50,model_size='ScaleDP_L'))
        pre=torch.load(root/'downloads/scale_dp_l/open_scale_dp_l_backbone.ckpt',weights_only=True,mmap=True,map_location='cpu')['nets']['nets']
        dd={k.removeprefix('policy.noise_pred_net.'):v for k,v in pre.items() if k.startswith('policy.noise_pred_net.') and 'cond_obs_emb' not in k}
        pre_keys=list(pre);selected=list(dd)
        missing,unexpected=net.load_state_dict(dd,strict=False);loaded=len(dd)-len(unexpected);layer='linear'
        # The author explicitly returns BF16 here; implement the same sine/cosine formula in FP32.
        def f32_timestep(t,dim,max_period=10000):
            import math
            half=dim//2
            freqs=torch.exp(-math.log(max_period)*torch.arange(half,dtype=torch.float32,device=t.device)/half)
            args=t[:,None].float()*freqs[None]
            result=torch.cat([torch.cos(args),torch.sin(args)],dim=-1)
            if dim%2:result=torch.cat([result,torch.zeros_like(result[:,:1])],dim=-1)
            return fp(result)
        net.t_embedder.timestep_embedding=f32_timestep
        print('load',loaded,'missing',missing,'unexpected',unexpected,flush=True)
        net.t_embedder.mlp.register_forward_pre_hook(lambda module,args:(args[0].float(),))
    net.eval().requires_grad_(False)
    parent=net if n=='divla' else net.final_layer
    head=TTLinear(getattr(parent,layer),be);setattr(parent,layer,head);head.requires_grad_(True)
    init=snap(head)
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
    assert all(p.dtype==torch.float32 for p in net.parameters())
    before={};after={};grads={};weights={};history={}
    for mode in ('cpu','tt'):
        head.load_state_dict(init);be.enabled=mode=='tt'
        with torch.no_grad(): v0=[fp(loss(i)).item() for i in range(3)];before[mode]=fp(predict(2))
        for i in range(2):
            head.zero_grad();fp(loss(i)).backward();gs=gradient(head)
            if i==0:grads[mode]=gs
            update(head,be,mode,.0001,gs)
        with torch.no_grad():vf=[fp(loss(i)).item() for i in range(3)];after[mode]=fp(predict(2))
        weights[mode]=snap(head)
        torch.save(weights[mode],ROOT/'weights'/(n+'-'+mode+'.pt'))
        history[mode]=dict(before=v0,after=vf,changed=metric(flatten(init),flatten(weights[mode])))
        print(n,mode,history[mode],flush=True)
    # Evaluate every checkpoint with identical CPU arithmetic and noise. The six
    # action windows from episode 48 do not overlap one another.
    heldout={}
    for label,checkpoint in [('initial',init),('cpu',weights['cpu']),('tt',weights['tt'])]:
        head.load_state_dict(checkpoint);be.enabled=False
        heldout[label]=[]
        with torch.no_grad():
            for i,t in enumerate((0,64,128,192,256,320),3):
                estimate=predict(i);reference=samples[i][0][:,:H]
                heldout[label].append(dict(episode=48,start=t,noise_loss=loss(i).item(),
                                           normalized_action_mae=metric(estimate,reference)['mae']))
    save(n+'-independent',dict(heldout=heldout,initial_sha256=digest(init),
         steps=2,learning_rate=.0001,train_episode=47,train_frames=[24,68],
         changed=history,device_calls=dict(be.counts)))
    cross={}
    for t in ('cpu','tt'):
        head.load_state_dict(weights[t]);be.enabled=False
        with torch.no_grad():a=predict(2);be.enabled=True;b=predict(2)
        cross[t]=metric(a,b)
    report=dict(scope='Released DexVLA repository action expert and real public HDF5 demos 47 (2 training windows) and 48 (holdout). Qwen2-VL-2B weights loaded as FP32; task/fusion projections seeded, only selected action expert linear trainable. Same sampled noise and scheduler. Denoising on a dataset example is offline.',pretrained_expert_matched=loaded,missing=list(missing),unexpected=list(unexpected),selected_layer='final_layer.linear' if n=='dexvla' else 'combine',source_had_selected_head=any(k.startswith('final_layer.linear.') for k in selected) if n=='dexvla' else False,initial_head_max=flatten(init).abs().max().item(),initial_sha256=digest(init),trained_parameters=sum(p.numel() for p in head.parameters()),training=history,initial_actions=metric(before['cpu'],before['tt']),trained_actions_on_own_backend=metric(after['cpu'],after['tt']),trained_actions_same_weights=cross,first_gradient=metric(flatten(grads['cpu']),flatten(grads['tt'])),updated_parameters=metric(flatten(weights['cpu']),flatten(weights['tt'])),device_ops=dict(be.counts),rollouts=[])
    if n=='dexvla':
        (ROOT/'records/dexvla-key-audit.json').write_text(json.dumps(dict(raw=pre_keys,selected=selected,missing=list(missing),unexpected=list(unexpected)),indent=2))
    save(n,report)
be.close()
