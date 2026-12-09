"""Roll out the unmodified original and prior SFPU-ported readout using the same post-SGD CPU weights."""
from pathlib import Path
import hashlib,json,os,sys,time
import numpy as np
import torch
root=Path(__file__).resolve().parent
mode=sys.argv[1]
source=Path('/data/s2/minseok/fp32-nov29/tasks')
sys.path.insert(0,str(source))
from capture_video import Recorder
from linkcheck import check
script=source/'diffusion_one.py';s=script.read_text()
prefix=s.split('backend=TTBackend')[0];samples=s[s.index('def sample('):s.index('res={')]
port=s[s.index('backend=TTBackend'):s.index('head.requires_grad_(True)')]
sys.argv=['diffusion_one.py','diffusion'];ctx={'__file__':str(script)}
extra=('backend=TTBackend(device_ids=[0]);backend.enabled=False\nhead=model.diffusion.unet.final_conv[-1]\n' if mode=='original' else port)
exec(compile(prefix+extra+'\nhead.requires_grad_(True)\n'+samples,str(script),'exec'),ctx)
model,head,be=ctx['model'],ctx['head'],ctx['backend'];key=ctx['key'];gym=ctx['gym']
def sha(v):return hashlib.sha256(v).hexdigest()
wfile=root/'inputs/pusht-roll-shared.pt'
if mode=='original':
    opt=torch.optim.SGD(head.parameters(),lr=1e-4)
    losses=[]
    for i in range(2):
        opt.zero_grad(set_to_none=True);l=ctx['score'](i);losses.append(l.item());l.backward();opt.step()
    w={'weight':head.weight.detach().clone().squeeze(-1),'bias':head.bias.detach().clone()}
    part=wfile.with_suffix('.tmp');torch.save(w,part);part.replace(wfile)
else:
    while not wfile.exists():time.sleep(1)
    w=torch.load(wfile,weights_only=True);head.load_state_dict(w);losses=None
sha_w=sha(w['weight'].numpy().tobytes()+w['bias'].numpy().tobytes())
model.eval();model.reset()
e=gym.make('gym_pusht/PushT-v0',obs_type='pixels_agent_pos')
obs,_=e.reset(seed=42);torch.manual_seed(31)
ref0=sha(obs['pixels'].tobytes()+obs['agent_pos'].tobytes())
assert ref0=='66c551b3d00f92151c3579e3e01f66654507d642188ff19a28f7b31e647d744d'
out=dict(policy='Diffusion Policy; PushT with two native CPU SGD steps then common weights',evaluation=mode,init_seed=42,policy_seed=31,
         init_observation_sha256=ref0,shared_head_sha256=sha_w,training_losses=losses,steps=0,actions=[],success=None,peak_reward=0.)
pp=root/'results'/('pusht-roll-'+mode+'.json')
def save():
    tmp=pp.with_suffix('.tmp');tmp.write_text(json.dumps(out,indent=2));tmp.replace(pp)
save()
vid=root/'results'/('pusht-roll-'+mode+'.mp4')
rec=Recorder(vid,10)
for n in range(300):
    img=obs['pixels']
    if n%2==0:rec.write(e.unwrapped._get_img(e.unwrapped._draw(),384,384,render_action=False))
    x=torch.from_numpy(np.array(img)).permute(2,0,1)[None].float()/255
    st=torch.tensor(obs['agent_pos'][None],dtype=torch.float32)
    with torch.no_grad():action=model.select_action({key:x,'observation.state':st})[0].numpy()
    if n==0 and mode=='port':out['actual_worker']=check(be.proc.pid)
    obs,reward,term,trunc,info=e.step(action);out['steps']=n+1;out['peak_reward']=max(out['peak_reward'],float(reward));out['actions'].append(action.tolist())
    if n%8==0:save();print(n,out['peak_reward'],flush=True)
    if term or trunc:
        out['success']=bool(info.get('is_success',term));out['terminated']=bool(term);out['truncated']=bool(trunc);break
assert out['success'] is not None
rec.write(e.unwrapped._get_img(e.unwrapped._draw(),384,384,render_action=False));rec.close();e.close()
out['action_sha256']=sha(np.array(out['actions'],dtype='<f4').tobytes())
out['video_sha256']=sha(vid.read_bytes())
if mode=='port':
    out['actual_worker_after']=check(be.proc.pid);out['calls']=dict(be.counts)
be.close();save();print(mode,out['success'],out['steps'],out['peak_reward'],flush=True)
