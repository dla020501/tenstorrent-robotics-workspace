"""Lockstep LIBERO evaluation of three replay-updated actors. Share a frozen backbone only on exactly matching observations and greedy token prefixes."""
import atexit, collections, hashlib, json, os, subprocess, sys, tempfile, time
from multiprocessing.connection import Listener, Client
from pathlib import Path
import numpy as np
import torch
from torch import nn
from PIL import Image
from transformers import AutoTokenizer
from vector_backend import TTBackend, TTLinear

root=Path('/data/s2/minseok/vla7');here=Path(__file__).parent
sys.path.insert(0,str(root/'src/openvla/prismatic/extern'))
from hf.modeling_prismatic import OpenVLAForActionPrediction,OpenVLAConfig
from hf.processing_prismatic import PrismaticImageProcessor
ev=sys.argv[1]
out=here/'strict'
reported=json.loads((out/'rl.json').read_text())

base=root/'downloads/openvla-7b-finetuned-libero-spatial'
torch.set_num_threads(10);torch.set_float32_matmul_precision('highest')
model=OpenVLAForActionPrediction.from_pretrained(base,config=OpenVLAConfig.from_pretrained(base),torch_dtype=torch.float32,attn_implementation='eager',low_cpu_mem_usage=True).eval().requires_grad_(False)
tk=AutoTokenizer.from_pretrained(base)
pp=PrismaticImageProcessor.from_pretrained(base)
sockname='/tmp/fp32-rl-resident-'+str(os.getpid())+'.sock'
env2=dict(os.environ)
for key in ['PYTHONPATH','LD_LIBRARY_PATH','TT_METAL_HOME','TT_METAL_RUNTIME_ROOT']:env2.pop(key,None)
env2.update(PJRT_DEVICE='TT',XLA_STABLEHLO_COMPILE='1',TMPDIR=str(out/'roll-worker/tmp'),TT_METAL_CACHE=str(out/'roll-worker/cache'))
worker=subprocess.Popen(['/opt/venvs/forge/bin/python','-u',str(here/'rl_device.py'),str(out),sockname],env=env2,cwd=out/'roll-worker',stdout=open(out/'eval_device.log','w'),stderr=subprocess.STDOUT)
atexit.register(worker.terminate)
while not os.path.exists(sockname):
    if worker.poll() is not None:raise RuntimeError('resident worker failed')
    time.sleep(.1)
device_client=Client(sockname)
methods=list(reported['methods'])+['OpenVLA']
arms=[(n,t,e) for n in methods for t in ('cpu','tt') for e in ('cpu','tt')]
heads={}
for n in methods:
    weights=torch.load(out/('rl-'+n+'.pt'),weights_only=True)
    for t,w in weights.items():
        h=nn.Linear(4096,256,bias=False)
        h.weight=nn.Parameter(w,requires_grad=False)
        heads[n,t,'cpu']=h
        
class Split(nn.Module):
    def __init__(self,full):
        super().__init__()
        self.full=full
    def forward(self,h):
        # Transformers greedy decoding observes only the last position, so retain exactly that row.
        h=h[:,-1:].contiguous()
        outside=self.full(h)
        original=outside.float()
        select=[k for k in self.compatible if k[2]=='tt']
        resident={}
        if select:
            device_client.send((h.detach().contiguous().numpy(),select));resident=device_client.recv()
        def logits(k):
            action_logits=torch.from_numpy(resident[k]) if k in resident else heads[k](h.float())
            return torch.cat((original[...,:31744],action_logits,original[...,32000:]),dim=-1)
        pivot=logits(self.pivot)
        token=pivot.argmax(-1).item()
        self.compatible=[k for k in self.compatible if k==self.pivot or logits(k).argmax(-1).item()==token]
        self.tokens+=1;self.chosen.append(token)
        return pivot
head=Split(model.language_model.lm_head)
model.language_model.lm_head=head
def policy(row,group):
    task,img=row[1:3]
    im=Image.fromarray(img).resize((224,224),Image.Resampling.LANCZOS).crop((6,6,218,218)).resize((224,224),Image.Resampling.BILINEAR)
    ids=tk('In: What action should the robot take to '+task.lower()+'?\nOut:',return_tensors='pt').input_ids
    if ids[0,-1]!=29871:ids=torch.cat([ids,torch.tensor([[29871]])],dim=1)
    pix=pp(im,return_tensors='pt')['pixel_values'].float()
    head.pivot=group[0];head.compatible=group;head.tokens=0;head.chosen=[]
    with torch.inference_mode():a=model.predict_action(input_ids=ids,pixel_values=pix,unnorm_key='libero_spatial',do_sample=False)
    assert head.tokens==7
    tokens=torch.tensor(head.chosen);bins=torch.as_tensor(model.bin_centers,dtype=torch.float32)
    norm=bins[(model.vocab_size-tokens-1).clamp(0,len(bins)-1)]
    stats=model.get_action_stats('libero_spatial');hi,lo=(torch.tensor(stats[key],dtype=torch.float32) for key in ('q99','q01'))
    a=torch.where(torch.tensor(stats['mask']),(.5*(norm+1))*(hi-lo)+lo,norm).numpy()
    a[6]=-np.sign(2*a[6]-1)
    return a[None].astype('float32').tolist(),head.compatible
env=dict(os.environ,LIBERO_CONFIG_PATH='/data/s2/minseok/vla-jepa/rollout-sim-config',PYTHONPATH='/workspace/workspace/third_party/LIBERO',MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl',EGL_PLATFORM='surfaceless',LIBGL_ALWAYS_SOFTWARE='1',OPENBLAS_NUM_THREADS='1',LP_NUM_THREADS='2',OMP_NUM_THREADS='1')
env.pop('LD_LIBRARY_PATH',None)
r={'eval':ev,'scope':'Offline replay-updated OpenVLA Spatial heads evaluated in fresh physical LIBERO environments. No online training, world model, Ray cluster or SimplerEnv. Separate environment for each arm. Backbone shared only for identical observation hash and seven verified greedy argmax tokens.','rollouts':[],'verified_token_comparisons':0,'full_backbone_calls':0}
dst=out/('rl_roll_'+ev+'.json')
def save():dst.write_text(json.dumps(r,indent=2))
with tempfile.TemporaryDirectory(dir='/tmp') as tmp:
    cs={};sims=[];listeners={};digests={}
    for i,k in enumerate(arms):
        path=tmp+'/s'+str(i);listeners[k]=Listener(path)
        sim=subprocess.Popen(['/data/s2/minseok/vla-jepa/rollout-sim-venv/bin/python',here/'rl_sim.py',path,'libero_spatial',str(here/'videos'/('-'.join(k)+'.mp4'))],env=env,stdout=open(out/('rlroll-'+ev+'-'+str(i)+'.sim'),'w'),stderr=subprocess.STDOUT)
        sims.append(sim);atexit.register(sim.terminate)
    for k,l in listeners.items():
        l._listener._socket.settimeout(100);cs[k]=l.accept();cs[k].send('start')
    step=0
    while cs:
        groups=collections.defaultdict(list);obs={}
        for k,c in list(cs.items()):
            row=c.recv()
            if row[0]=='done':
                r['rollouts'].append(dict(method=k[0],train=k[1],eval=k[2],success=row[1],steps=row[2],initial_observation_sha256=digests[k]))
                c.send('stop');c.close();del cs[k];save();continue
            digest=hashlib.sha256(b''.join(x.tobytes() for x in row[2:])).hexdigest()
            digests.setdefault(k,digest);groups[(row[1],digest)].append(k);obs[k]=row
        for group in groups.values():
            while group:
                a,same=policy(obs[group[0]],group)
                r['full_backbone_calls']+=1;r['verified_token_comparisons']+=7*len(same)
                for k in same:cs[k].send(a)
                group=[k for k in group if k not in same]
        step+=1
        r['steps_processed']=step;save()
        if step%20==0:print('policy step',step,'full calls',r['full_backbone_calls'],flush=True)
    for s in sims:s.wait()
    for l in listeners.values():l.close()
device_client.send(None);device_client.close();worker.wait()
assert len(r['rollouts'])==len(arms)
save()
