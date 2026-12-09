import json,sys,h5py,torch,numpy as np
from pathlib import Path
from PIL import Image
from tt_smolvla.model import load_policy,parameter_digest
from tt_smolvla.data import BatchProcessor
from tt_smolvla.tt_backend import install_ttnn,TTBackend
from smol_environment import evaluate
import os
root=Path(__file__).parent.resolve()
out=Path('/workspace/workspace/outputs');source=out/'posttrain_libero'
torch.set_num_threads(4);torch.manual_seed(372)
model=load_policy(source/'checkpoints/step_001000/pretrained_model')
proc=BatchProcessor(model,json.loads((source/'stats.json').read_text()))
backend=TTBackend(device_ids=[0]);install_ttnn(model,backend)
pars=[v for v in model.parameters() if v.requires_grad]
initial=[v.detach().clone() for v in pars]
def restore(vals):
    with torch.no_grad():
        for v,w in zip(pars,vals):v.copy_(w)
h5=next(Path('/data/libero/libero_spatial').glob('*between*ramekin*'))
sample=[]
with h5py.File(h5) as f:
    for idx,t in [(8,24),(9,48),(46,32)]:
        d=f[f'data/demo_{idx}'];o=d['obs'];ix=np.arange(t+1,t+1+model.config.chunk_size)
        raw=dict(image=torch.tensor(o['agentview_rgb'][t][::-1].copy())[None],image2=torch.tensor(o['eye_in_hand_rgb'][t][::-1].copy())[None],state=torch.tensor(np.r_[o['ee_states'][t],o['gripper_states'][t]],dtype=torch.float32)[None],action=torch.tensor(d['actions'][:][np.minimum(ix,len(d['actions'])-1)],dtype=torch.float32)[None],action_is_pad=torch.tensor(ix>=len(d['actions']))[None],task=[h5.stem.removesuffix('_demo').replace('_',' ')])
        sample.append(proc(raw))
def noise(seed):
    return torch.randn(1,model.config.chunk_size,model.config.max_action_dim,generator=torch.Generator().manual_seed(seed))
def loss(i):
    torch.manual_seed(80+i)
    return model(dict(sample[i]),noise=noise(30+i),time=torch.tensor([.2+i*.17]))[0]
def predict(batch,n):
    model.eval()
    with torch.no_grad():return proc.unnormalize(model.predict_action_chunk(dict(batch),noise=n)).clamp(-1,1)
res=dict(scope='SmolVLA step1000 checkpoint, full unfrozen action expert, identical fixed noise/time flow loss, two SGD updates, no physics regularizer. LIBERO Spatial task0/init0/seed7; 256px cameras resized to128; horizons 10',parameters=sum(v.numel() for v in pars),train={},rollouts=[])
work=Path('/data/s2/minseok/vla-web-replays/robot')
fp=work/'records/smol.json'
save=lambda:fp.write_text(json.dumps(res,indent=2))
params={};pre={};post={}
for mode in ('cpu','tt'):
    backend.enabled=(mode=='tt');restore(initial);model.eval()
    pre[mode]=predict(sample[2],noise(42))
    model.train()
    with torch.no_grad():b=[float(loss(i)) for i in range(3)]
    opt=torch.optim.SGD(pars,lr=.0001)
    for i in range(2):
        opt.zero_grad(set_to_none=True);loss(i).backward();opt.step()
    with torch.no_grad():a=[float(loss(i)) for i in range(3)]
    post[mode]=predict(sample[2],noise(42))
    params[mode]=[v.detach().clone() for v in pars]
    res['train'][mode]=dict(before=b,after=a);save();print(mode,res['train'][mode],flush=True)
res.update(pretrained_mae=float((pre['cpu']-pre['tt']).abs().mean()),trained_action_mae=float((post['cpu']-post['tt']).abs().mean()),max_parameter_difference=max(float((x-y).abs().max()) for x,y in zip(params['cpu'],params['tt'])),tt_counts=dict(backend.counts));save()
for tr,ev in [('cpu','cpu'),('tt','tt'),('cpu','tt'),('tt','cpu')]:
    restore(params[tr]);backend.enabled=ev=='tt';model.eval()
    rng=torch.Generator().manual_seed(42)
    def action(task,img,wrist,state):
        def convert(pic):return torch.tensor(np.array(Image.fromarray(pic[:,::-1]).resize((128,128),Image.Resampling.BILINEAR)))[None]
        batch=proc(dict(task=[task],image=convert(img),image2=convert(wrist),state=torch.tensor(state)[None]))
        n=torch.randn(1,model.config.chunk_size,model.config.max_action_dim,generator=rng)
        return predict(batch,n)[0,:10].numpy()
    os.environ['VLA_CAPTURE_MP4']=str(work/'videos'/('smol-'+tr+'-'+ev+'.mp4'))
    row=evaluate(action,'libero_spatial');res['rollouts'].append(dict(train=tr,eval=ev,**row));save();print(row,flush=True)
backend.close()
