import os
import collections
from audit import select_device, release_device, record_update, write_summary
import sys,types,json,torch,numpy as np,h5py
from pathlib import Path
from PIL import Image
from torch import nn
from safetensors import safe_open
from transformers import AutoTokenizer
from vector_backend import TTLinear,TTBackend
from sim_eval import evaluate
root=Path(__file__).parent.resolve();source=root/'src/VLA-Adapter'
for n in ['prismatic','prismatic.training','prismatic.models','prismatic.vla','prismatic.extern','prismatic.extern.hf']:
    m=types.ModuleType(n);m.__path__=[str(source/n.replace('.','/'))];sys.modules[n]=m
from prismatic.extern.hf.modeling_prismatic import OpenVLAForActionPrediction,OpenVLAConfig
from prismatic.extern.hf.processing_prismatic import PrismaticImageProcessor
from prismatic.models.action_heads import L1RegressionActionHead
from prismatic.models.projectors import ProprioProjector
torch.set_num_threads(6);torch.set_float32_matmul_precision('highest')

base=root/'downloads/VLA-Adapter-Object'
cfg=OpenVLAConfig.from_pretrained(base)
net=OpenVLAForActionPrediction.from_pretrained(base,config=cfg,torch_dtype=torch.float32,attn_implementation='eager',low_cpu_mem_usage=True).eval().requires_grad_(False)
net.vision_backbone.set_num_images_in_input(2)
stats=json.loads((base/'dataset_statistics.json').read_text());key=next(iter(stats));net.norm_stats=stats
head=L1RegressionActionHead(input_dim=896,hidden_dim=896,action_dim=7,use_pro_version=True)
prop=ProprioProjector(llm_dim=896,proprio_dim=8)
for module,filename in [(head,'action_head--checkpoint.pt'),(prop,'proprio_projector--checkpoint.pt')]:
    state=torch.load(base/filename,map_location='cpu',weights_only=True)
    module.load_state_dict({k.removeprefix('module.'):v for k,v in state.items()},strict=True)
    module.float().eval().requires_grad_(False)
tok=AutoTokenizer.from_pretrained(base);image_proc=PrismaticImageProcessor.from_pretrained(base);be=TTBackend(device_ids=[0])
class Dense(TTLinear):
    def forward(self,x):return super().forward(x.float()).to(x.dtype)
head.model.fc2=Dense(head.model.fc2.float(),be).requires_grad_(True)
cached=[]
real_predict=head.predict_action
def capture(actions_hidden_states,proprio=None,proprio_projector=None,phase="Inference"):
    if collecting:cached.append((actions_hidden_states.detach().clone(),proprio.detach().clone()))
    return real_predict(actions_hidden_states,proprio=proprio,proprio_projector=proprio_projector,phase=phase)
head.predict_action=capture
collecting=True
def norm(x,stat):
    x=np.asarray(x,dtype=np.float32)
    lo=np.array(stat['q01'],dtype=np.float32);hi=np.array(stat['q99'],dtype=np.float32);mask=stat.get('mask',np.ones_like(lo,dtype=bool))
    return np.clip(np.where(mask,2*(x-lo)/(hi-lo+1e-8)-1,x),-1,1)
def action(task,im,wrist,st):
    processed=[]
    for img in (im,wrist):
        p=Image.fromarray(img).resize((224,224),Image.Resampling.LANCZOS)
        p=p.crop((6,6,218,218)).resize((224,224),Image.Resampling.BILINEAR)
        processed.append(image_proc(p,return_tensors='pt')['pixel_values'])
    prompt='<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n<|im_start|>user\nWhat action should the robot take to '+task.lower()+'?<|im_end|>\n<|im_start|>assistant\n'
    args=tok(prompt,return_tensors='pt');pixels=torch.cat(processed,1).float()
    with torch.no_grad(): a,_=net.predict_action(**args,pixel_values=pixels,proprio=norm(st,stats[key]['proprio']),proprio_projector=prop,action_head=head,unnorm_key=key,do_sample=False)
    assert a.dtype==np.float32,a.dtype
    a[:,6]=-np.sign(2*a[:,6]-1);return a
p=next(Path('/data/libero/libero_object').glob('*alphabet*'))
task=p.stem.removesuffix('_demo').replace('_',' ')
samples=[]
train_ids=[1,2,3,4,5,6,7,10]
test_ids=[46,12,16,20,24,28,32,36,40]
frame_ids=[20,48,76]
with h5py.File(p) as f:
    for demo in train_ids+test_ids:
        for t in frame_ids:
            d=f[f'data/demo_{demo}'];o=d['obs'];y=d['actions'][t+1:t+9].astype(np.float32);y[:,6]=(1-y[:,6])/2
            assert len(y)==8
            samples.append(((task,o['agentview_rgb'][t][::-1,::-1],o['eye_in_hand_rgb'][t][::-1,::-1],np.r_[o['ee_states'][t],o['gripper_states'][t]]),torch.tensor(norm(y,stats[key]['action']),dtype=torch.float32)[None]))
import hashlib, time
from audit import select_device, release_device, record_update
D=Path(__file__).parent
out=D/'results'/'adapter-extended.json'
start=time.time()
projection=head.model.fc2
inputs=[];labels=[]
be.enabled=False
collecting=True
def save_hidden(layer,args):inputs.append(args[0].detach().clone())
for i,(obs,y) in enumerate(samples):
    action(*obs)
    h,pr=cached.pop()
    torch.manual_seed(66+i)
    handle=projection.register_forward_pre_hook(save_hidden)
    with torch.no_grad():
        raw=real_predict(h,proprio=pr,proprio_projector=prop,phase='Training')
    handle.remove()
    with torch.no_grad():reference=projection(inputs[-1])
    assert torch.equal(reference.reshape(raw.shape),raw)
    labels.append(y.reshape(reference.shape))
    if i%10==0:print('real features',i,flush=True)
collecting=False
params=list(projection.parameters())
init=[x.detach().clone() for x in params]
def restore(weights):
    with torch.no_grad():
        for dst,w in zip(params,weights):dst.copy_(w)
def losses():
    with torch.no_grad():
        return np.array([(projection(x)-y).abs().mean().item() for x,y in zip(inputs,labels)])
n_train=len(train_ids)*len(frame_ids)
order=np.random.default_rng(20261130)
order=np.concatenate([order.permutation(n_train) for _ in range(4)]).tolist()
features_sha=hashlib.sha256(b''.join(x.numpy().tobytes() for x in inputs)).hexdigest()
res=dict(model='VLA-Adapter LIBERO-Object-Pro',scope='6,279 original last projection parameters, all remaining weights frozen FP32 CPU. Only final forward and weight gradient can be on NPU; bias-gradient, SGD and simulator are CPU.',dataset=p.name,train_trajectories=train_ids,heldout_trajectories=test_ids,frames_per_demo=frame_ids,targets='next 8 normalized actions, 7 axes, L1',lr=1.e-5,updates=96,update_order=order,features_sha256=features_sha,cached_objective='One fixed author training-mode perturbation per frame. Exact equality of selected-layer outputs to author training head verified for all 51 frames at initialization.',arms={},update={},rollouts=[])
def save():
    tmp=out.with_suffix('.tmp')
    tmp.write_text(json.dumps(res,indent=2,ensure_ascii=False))
    tmp.replace(out)
def info(row):
    held=row[n_train:].reshape(len(test_ids),len(frame_ids))
    return dict(train_mean=float(row[:n_train].mean()),heldout_mean=float(held.mean()),heldout_by_demo=held.mean(axis=1).tolist(),per_frame=row.tolist())
weights={}
for arm in ('cpu','cpu-shift-labels','tt'):
    if arm=='tt':select_device()
    restore(init);be.enabled=arm=='tt'
    before=losses()
    opt=torch.optim.SGD(params,lr=res['lr'])
    for i in order:
        opt.zero_grad(set_to_none=True)
        prediction=projection(inputs[i])
        target=labels[(i+7)%n_train if arm=='cpu-shift-labels' else i]
        loss=(prediction-target).abs().mean()
        assert torch.isfinite(loss)
        loss.backward()
        opt.step()
    after=losses()
    weights[arm]=[v.detach().clone() for v in params]
    record_update(res,arm,init,weights[arm])
    data={'before':info(before),'after':info(after)}
    a,b=np.array(data['before']['heldout_by_demo']),np.array(data['after']['heldout_by_demo'])
    data['heldout_trajectories_improved']=int((b<a).sum())
    rng=np.random.default_rng(20261130)
    means=(b-a)[rng.integers(0,len(a),(20000,len(a)))].mean(axis=1)
    data['heldout_paired_mean_diff_95pct_trajectory_bootstrap']=np.quantile(means,[.025,.975]).tolist()
    res['arms'][arm]=data
    if arm=='tt':
        res['hardware']=json.loads((Path(os.environ['FP32_RUN'])/'hardware.json').read_text())
        res['worker']=json.loads((Path(os.environ['FP32_RUN'])/'worker.json').read_text())
        res['projection_calls']=dict(be.counts)
        assert res['projection_calls']['backward_weight']==96 and res['worker']['fallback']==[]
        res['max_cpu_tt_trained_weight_diff']=max(float((a-b).abs().max()) for a,b in zip(weights['cpu'],weights['tt']))
        torch.save({'before':init,'after':weights['tt']},D/'results'/'adapter-extended-weights.pt')
        release_device(be)
    save()
    print(arm, data['before']['train_mean'],data['after']['train_mean'],data['before']['heldout_mean'],data['after']['heldout_mean'],flush=True)
for ev,init_id in [('cpu',0),('tt',0),('tt',1)]:
    os.environ['INIT_ID']=str(init_id)
    if ev=='tt':select_device()
    be.enabled=ev=='tt';restore(weights['tt'])
    os.environ['REPLAY_SERIES']=f'adapter-96-tt-{ev}-init{init_id}'
    outcome=evaluate(action,'libero_object')
    res['rollouts'].append(dict(train='tt-96',eval=ev,init_id=init_id,**outcome))
    if ev=='tt':release_device(be)
    save();print(outcome,flush=True)
