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
be=TTBackend(device_ids=[0])
for n in sys.argv[1:2]:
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

    import tempfile,subprocess
    from multiprocessing.connection import Listener
    estimates=[];instruction='Transfer the cube from the right hand to the left hand.'
    reason='Reach for the cube with the right gripper, lift it, and pass it to the left gripper.'
    amean=aa.astype(np.float32).mean(0);astd=np.maximum(aa.astype(np.float32).std(0),np.float32(.01))
    lo=aa.astype(np.float32).min(0);hi=aa.astype(np.float32).max(0);slo=ss.astype(np.float32).min(0);shi=ss.astype(np.float32).max(0)
    @torch.no_grad()
    def action(images,rawst,query):
        imgs=[Image.fromarray(im) for im in images]
        user=[{'role':'user','content':[{'type':'image'}]*3+[{'type':'text','text':instruction}]}]
        prompt=processor.apply_chat_template(user,tokenize=False,add_generation_prompt=True)
        inputs=processor(text=[prompt+reason],images=imgs,return_tensors='pt')
        inputs={k:(v.float() if v.is_floating_point() else v) for k,v in inputs.items()}
        tail=len(processor.tokenizer(reason,add_special_tokens=False).input_ids);labels=inputs['input_ids'].clone();labels[:,:-max(1,tail)]=-100
        hs=fp(q(**inputs,output_hidden_states=True,use_cache=False).hidden_states[-1])
        feat=scope['film_forward'](fusion,labels,inputs['input_ids'],hs)
        rawst=rawst.copy()
        rawst[[6,13]]=np.clip(rawst[[6,13]],0,1)*(shi-slo)[[6,13]]+slo[[6,13]]
        st=torch.from_numpy(norm(rawst,ss))[None]
        torch.manual_seed(1215+query);xt=torch.randn(1,H,14)
        net.noise_scheduler.set_timesteps(net.num_inference_timesteps)
        for t in net.noise_scheduler.timesteps:
            eps=fp(net.model_forward(xt,t,global_cond=feat,states=st))
            xt=fp(net.noise_scheduler.step(eps,t,xt).prev_sample)
        res=xt[0,:16].numpy()*astd+amean
        res[:,[6,13]]=np.clip((res[:,[6,13]]-lo[[6,13]])/(hi-lo)[[6,13]],np.float32(0),np.float32(1))
        assert res.dtype==np.float32 and np.isfinite(res).all()
        return res
    with tempfile.TemporaryDirectory(dir='/tmp') as td,Listener(td+'/s') as server:
        env=dict(os.environ,PYTHONPATH=str(OLD/'aloha_deps')+':'+os.environ['PYTHONPATH'])
        with (ROOT/'logs'/(n+'-transfer-sim.log')).open('w') as logfile:
            child=subprocess.Popen([sys.executable,'-u',str(ROOT/'dex_sim.py'),td+'/s'],env=env,stdout=logfile,stderr=logfile)
            with server.accept() as conn:
                for train,ev in [('initial','cpu'),('tt','cpu')]:
                    be.enabled=False
                    prior=Path('/data/s2/minseok/fp32-nov29/policies-c')
                    assert digest(init)==json.loads((prior/'records'/(n+'.json')).read_text())['initial_sha256']
                    state=init if train=='initial' else torch.load(prior/'weights'/(n+'-tt.pt'),weights_only=True)
                    head.load_state_dict(state)
                    path=ROOT/'videos'/f'{n}-transfer-{train}-{ev}-seed0.mp4'
                    conn.send((0,str(path)));query=0
                    while True:
                        row=conn.recv()
                        if row[0]=='done':break
                        a=action(row[1],row[2],query);conn.send(a);query+=1
                        if query%5==0:print(n,train,ev,query,'queries',flush=True)
                    estimates.append(dict(train=train,eval=ev,seed=0,simulator='gym_aloha/AlohaTransferCube-v0',domain='exploratory cross-robot/task transfer; real training data episode 47 Cook rice; no paper AgileX success estimate',checkpoint_sha256=digest(state),success=row[1],steps=row[2],max_reward=row[3],init_qpos_qvel_sha256=row[4],queries=query,video=str(path.relative_to(ROOT)),trajectory=str(path.with_suffix('.npz').relative_to(ROOT))))
                    save(n+'-transfer-roll',estimates);print(estimates[-1],flush=True)
                conn.send(None)
            assert child.wait(timeout=35)==0
    be.close()
