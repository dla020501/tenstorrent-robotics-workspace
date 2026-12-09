"""Run the original author policy and the previous skill-guided mixed-device policy on the same demonstrations."""
from pathlib import Path
import argparse,hashlib,json,os,sys
import torch
from linkcheck import check
import torch.nn as nn
here=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('policy',choices=['flow','diffusion']);args=p.parse_args()
policy=args.policy
src=Path('/data/s2/minseok/fp32-nov29')/('tasks' if policy=='diffusion' else 'policies-c')
sys.path.insert(0,str(src))
if policy=='flow':
    import flow
    def make(mode):
        m,h=flow.build()
        if mode=='original':
            conv=nn.Conv1d(h.weight.shape[1],h.weight.shape[0],1)
            conv.load_state_dict(h.state_dict());m.model.final_conv[-1]=conv;h=conv
        flow.be.enabled=(mode=='port')
        return m,h,flow.be
    def loss(m,i):return flow.loss(m,i)
    def predict(m,i):return flow.predict(m,i)
else:
    script=src/'diffusion_one.py';s=script.read_text()
    prefix=s.split('backend=TTBackend')[0]
    samples=s[s.index('def sample('):s.index('res={')]
    port=s[s.index('backend=TTBackend'):s.index('head.requires_grad_(True)')]
    sys.argv=['diffusion_one.py','diffusion']
    def make(mode):
        global ctx
        ctx={'__file__':str(script)}
        extra=('backend=TTBackend(device_ids=[0]);backend.enabled=False\nhead=model.diffusion.unet.final_conv[-1]\n' if mode=='original' else port)
        exec(compile(prefix+extra+'\nhead.requires_grad_(True)\n'+samples,str(script),'exec'),ctx)
        return ctx['model'],ctx['head'],ctx['backend']
    def loss(m,i):return ctx['score'](i)
    def predict(m,i):return torch.from_numpy(ctx['single'](0,i))
torch.set_float32_matmul_precision('highest')
res={'policy':policy,'source':json.loads((here/'inputs'/(policy+'-source.json')).read_text()),'rows':{}}
path=here/'results'/(policy+'-policy.json')
def save():path.write_text(json.dumps(res,indent=2,allow_nan=False))
def weights(h):
    return torch.cat([p.detach().cpu().flatten() for p in h.parameters()])
def sha(v):return hashlib.sha256(v.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
def delta(a,b):
    x=(a.detach().double()-b.detach().double()).abs();return {'max_abs':float(x.max()),'mae':float(x.mean()),'n':x.numel()}
outputs={}
for mode in ('original','port'):
    m,h,be=make(mode)
    w0=weights(h)
    row=dict(trainable=w0.numel(),initial_sha256=sha(w0),before=[],after=[])
    res['rows'][mode]=row
    with torch.no_grad():
        row['before']=[float(loss(m,i)) for i in range(3)]
        a0=predict(m,2)
    opts=torch.optim.SGD(h.parameters(),lr=1e-4)
    for i in range(2):
        opts.zero_grad(set_to_none=True); l=loss(m,i);l.backward()
        if i==0:grad=torch.cat([pp.grad.detach().flatten() for pp in h.parameters()])
        if mode=='port' and policy=='flow':flow.update(h,be,'tt',.0001,flow.gradient(h))
        else:opts.step()
    with torch.no_grad():
        row['after']=[float(loss(m,i)) for i in range(3)]
        a2=predict(m,2)
    w2=weights(h);row['updated_sha256']=sha(w2);row['updated_values']=int((w2!=w0).sum());row['action_before']=a0.tolist();row['action_after']=a2.tolist()
    outputs[mode]=[w0,w2,a0,a2,grad]
    if mode=='port':
        row['live_worker_device']=check(be.proc.pid);row['hardware_calls']=dict(be.counts)
    save();print(mode,row['before'],row['after'],flush=True)
    if mode=='port':
        be.close()
        row['worker']=json.loads((Path(os.environ['FP32_RUN'])/'worker.json').read_text())
    del m,h
res['matched_initial_weights']=res['rows']['original']['initial_sha256']==res['rows']['port']['initial_sha256']
assert res['matched_initial_weights']
res['port_vs_original']={name:delta(a,b) for name,a,b in zip(['initial_weights','updated_weights','initial_action','updated_action','first_full_loss_grad'],outputs['port'],outputs['original'])}
save()
