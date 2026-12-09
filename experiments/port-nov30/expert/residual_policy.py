import os,sys,json,time,socket,struct,subprocess,threading,hashlib,traceback
from pathlib import Path
from multiprocessing.connection import Listener
import numpy as np,torch,h5py
from PIL import Image
from vector_backend import TTBackend,TTLinear
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'src/vla.cpp/eval/client'))
from vla_cpp_client import VlaCppClient
arch=sys.argv[1]
configs={
'adapter':('vla_adapter','vla-adapter-libero-gguf/libero_object/*gguf','aex.head.fc2.weight',8),
'oft':('openvla_oft','openvla-oft-libero-gguf/*gguf','aex.head.fc2.weight',8),
'groot':('gr00t_n1_5','gr00tn1d5-libero-object-gguf/*gguf','aex.act_dec.l2.W',16),
'pi0':('pi0','pi0-libero-finetuned-v044-gguf/*gguf','action_out_proj.weight',32),
'octo':('octo','octo*/*gguf','octo.head.diffusion.reverse.out.weight',4)}
name,pattern,layer,horizon=configs[arch]
out=root/'results'
ts=int(time.time())
stem=f'{arch}-{ts}'
proj=f'/tmp/v7-{stem}.sock'
simpath=proj+'.sim'
torch.set_num_threads(1)
class Projection:
    def __init__(self):
        self.backend='cpu'
        self.g=1.
        self.last_features=None
        self.calls=0
        self.device=None
        self.sock=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM)
        self.sock.bind(proj)
        self.sock.listen()
        threading.Thread(target=self.serve,daemon=True).start()
    def serve(self):
        while True:
            c,_=self.sock.accept()
            with c,c.makefile('rb') as fd:
                k,o,m=struct.unpack('<3q',fd.read(24))
                w=torch.from_numpy(np.frombuffer(fd.read(4*k*o),'<f4').copy().reshape(o,k))
                x=torch.from_numpy(np.frombuffer(fd.read(4*k*m),'<f4').copy().reshape(m,k))
                self.last_features=x.clone()
                if self.backend=='tt':
                    if self.device is None: self.device=TTBackend(device_ids=[0])
                    if arch in ('octo','oft'):
                        lhs=torch.nn.functional.pad(x,(0,0,0,(-m)%32))
                        rhs=torch.nn.functional.pad(w*self.g,(0,0,0,(-o)%32))
                        y=self.device.mm(lhs,rhs.T.contiguous())[:m,:o].contiguous()
                    else:
                        y=self.device.mm(x,(w*self.g).T.contiguous())
                else: y=x @ (w*self.g).T
                self.calls+=1
                c.sendall(y.numpy().astype('<f4').tobytes())
p=Projection()
wfile=next((root/'downloads').glob(pattern))
port=int(os.environ.get("EXPERT_PORT_BASE","26940"))+list(configs).index(arch)
addr=f'tcp://127.0.0.1:{port}'
env=dict(os.environ,VLA_PROJECTION_NAME=layer,VLA_OCTO_UNNORM_DATASET='libero_object',VLA_PROJECTION_SOCKET=proj,VLA_N_THREADS='6',VLA_GR00T_EMBODIMENT='new_embodiment',VLA_OPENVLA_OFT_UNNORM_KEY='libero_object_no_noops',VLA_FIXED_NOISE_SEED='42')
os.environ.update({k:v for k,v in env.items() if k.startswith('VLA_')})
slog=open(root/'logs'/f'{stem}.server','w')
srv=subprocess.Popen([root/'build/vla-server','--bind',addr,str(wfile)],env=env,stdout=slog,stderr=subprocess.STDOUT)
import atexit
atexit.register(srv.terminate)
stats=wfile.parent/'dataset_statistics.json' if arch=='groot' else None
client=VlaCppClient(addr,arch=name,tokenizer_name=str(root/'tokens'/arch),n_action_steps=horizon,stats_json=stats,recv_timeout_ms=240000,bitvla_unnorm_key='libero_object_no_noops' if arch=='oft' else None)
def action(task,im1,im2,st):
    ob={'task':task,'observation.state':st}
    if arch=='groot':
        ob.update({'video.image':im1,'video.wrist_image':im2})
        ob.update({'state.'+key:np.atleast_1d(v) for key,v in zip(('x','y','z','roll','pitch','yaw','gripper'),[*st[:6],st[6:]])})
    elif arch=='octo':
        ob['observation.images.image']=np.asarray(Image.fromarray(im1).resize((256,256)))
    else:
        for k,im in zip(client.image_keys,[im1,im2]):
            ob[k]=im.transpose(2,0,1).astype('float32')/255
    before=p.calls
    meth=getattr(client,'_predict_chunk_'+name,client._predict_chunk)
    a=meth(ob)[:horizon,:7].copy()
    if arch=='octo': a[:,6]=np.where(a[:,6]>0.5,-1.,1.)
    if p.calls==before: raise RuntimeError(f'projection {layer} not invoked')
    if not np.isfinite(a).all(): raise RuntimeError('nonfinite policy')
    return a
def persist():
    (out/f'{arch}_residual.json').write_text(json.dumps(res,indent=2))
res={'checkpoint':str(wfile),'layer':layer,'horizon':horizon,'full_model_on_npu':False,'samples':[],'gain':{},'rollouts':[]}
fpath=next(Path('/data/libero/libero_object').glob('*alphabet*'))
task=fpath.stem.removesuffix('_demo').replace('_',' ')
with h5py.File(fpath) as f:
    samples=[]
    for demo,t in [(8,24),(9,48),(11,32)]:
        d=f[f'data/demo_{demo}']
        obs=d['obs']
        samples.append((task,np.ascontiguousarray(obs['agentview_rgb'][t][::-1,::-1]),np.ascontiguousarray(obs['eye_in_hand_rgb'][t][::-1,::-1]),np.r_[obs['ee_states'][t],obs['gripper_states'][t]].astype('float32'),d['actions'][t+1:t+1+horizon,:6].copy()))
frozen_action=action
p.backend='cpu';frozen_action(*samples[0][:4])
width=p.last_features.shape[-1]
be=TTBackend(device_ids=[0]);p.device=be
head=TTLinear(torch.nn.Linear(width,horizon*6),be)
with torch.no_grad():
    head.weight.zero_();head.bias.zero_()
initial={k:v.clone() for k,v in head.state_dict().items()}
res.update(scope='Frozen published policy plus a new learned residual Linear on the last denoising projection input, mean pooled then RMS-normalized, predicting residual for each arm coordinate and each horizon step. Gripper unchanged. Real LIBERO targets, two actual SGD updates, original pretraining objective not rerun.',parameters=sum(v.numel() for v in head.parameters()),training={})
res.pop('gain');res.pop('samples')
def feature():
    v=p.last_features.reshape(-1,width).mean(0,keepdim=True)
    return v/v.square().mean().add(1e-6).sqrt()
def action(task,im,wr,st):
    a=frozen_action(task,im,wr,st)
    with torch.no_grad():delta=head(feature()).view(horizon,6).numpy()
    a[:,:6]=np.clip(a[:,:6]+delta,-1,1)
    return a
weights={};before={};post={}
for mode in ['cpu','tt']:
    p.backend=mode;be.enabled=mode=='tt';head.load_state_dict(initial);p.g=1.;cache=[]
    for i,sample in enumerate(samples):
        client._episode=1;client._step=i
        base=frozen_action(*sample[:4])
        cache.append((feature(),torch.from_numpy(base[:,:6].copy()),torch.from_numpy(sample[4][:len(base)]).to(dtype=torch.float32)))
        if i==2:before[mode]=base
    check={}
    def loss(i):
        x,a,y=cache[i];estimate=a+head(x).reshape(horizon,6)
        residual=estimate-y;squared=residual.square();result=squared.mean(dtype=torch.float32)
        check.update(activation=str(x.dtype),base=str(a.dtype),source_target=str(samples[i][4].dtype),target=str(y.dtype),prediction=str(estimate.dtype),difference=str(residual.dtype),squared=str(squared.dtype),mean=str(result.dtype),weight=str(head.weight.dtype))
        assert all(check[k]=='torch.float32' for k in ('activation','base','target','prediction','difference','squared','mean','weight'))
        return result
    with torch.no_grad():b=[float(loss(i)) for i in range(3)]
    opt=torch.optim.SGD(head.parameters(),lr=.01)
    for i in range(2):
        opt.zero_grad(set_to_none=True);loss(i).backward()
        check['weight_grad']=str(head.weight.grad.dtype);check['bias_grad']=str(head.bias.grad.dtype)
        assert head.weight.grad.dtype==head.bias.grad.dtype==torch.float32
        assert torch.isfinite(head.weight.grad).all() and torch.isfinite(head.bias.grad).all()
        torch.save({'weight':head.weight.grad.detach().clone(),'bias':head.bias.grad.detach().clone()},root/'generated'/f'{arch}_{mode}_gradient_step{i+1}.pt')
        opt.step()
    with torch.no_grad():af=[float(loss(i)) for i in range(3)]
    weights[mode]={k:v.clone() for k,v in head.state_dict().items()}
    res['training'][mode]=dict(before=b,after=af,dtype=check);persist()
    client._episode=1;client._step=2;post[mode]=action(*samples[2][:4])
for train,state in weights.items():
    torch.save(state,root/'generated'/f'{arch}_{train}.pt')
res['same_checkpoint_actions']={}
for tr,state in weights.items():
    head.load_state_dict(state)
    pred={}
    for mode in ['cpu','tt']:
        be.enabled=mode=='tt';p.backend=mode;client._episode=1;client._step=2
        pred[mode]=action(*samples[2][:4]).astype('float32')
    err=np.abs(pred['cpu']-pred['tt'])
    res['same_checkpoint_actions'][tr]={'mae6':float(err[:,:6].mean(dtype=np.float32)),'max6':float(err[:,:6].max())}
d=before['cpu']-before['tt'];res.update(mae6=float(abs(d[:,:6]).mean()),maxabs6=float(abs(d[:,:6]).max()),trained_action_mae6=float(abs((post['cpu']-post['tt'])[:,:6]).mean()),weights_max_diff=max(float((weights['cpu'][k]-weights['tt'][k]).abs().max()) for k in initial),counts=dict(be.counts))
persist()
senv=dict(os.environ,LIBERO_CONFIG_PATH='/data/s2/minseok/vla-jepa/rollout-sim-config',PYTHONPATH='/workspace/workspace/third_party/LIBERO',MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl',EGL_PLATFORM='surfaceless',LIBGL_ALWAYS_SOFTWARE='1',OPENBLAS_NUM_THREADS='1',LP_NUM_THREADS='2',OMP_NUM_THREADS='1')
senv.pop('LD_LIBRARY_PATH',None)
listener=Listener(simpath)
sim=subprocess.Popen(['/data/s2/minseok/vla-jepa/rollout-sim-venv/bin/python',root/'sim.py',simpath,'libero_object'],env=senv,stdout=open(root/'logs'/f'{stem}.sim','w'),stderr=subprocess.STDOUT)
atexit.register(sim.terminate)
conn=listener.accept()
for tr,ev in [('cpu','cpu'),('tt','tt'),('cpu','tt'),('tt','cpu')]:
    p.backend=ev;be.enabled=ev=='tt';head.load_state_dict(weights[tr]);p.g=1.
    client._episode=1;client._step=0
    conn.send('start')
    first=None;calls=0;start=time.monotonic()
    while True:
        row=conn.recv()
        if row[0]=='done':break
        images=row[2:4]
        if first is None:
            first=hashlib.sha256(b''.join(x.tobytes() for x in [*images,row[4]])).hexdigest()
        a=action(*row[1:]);calls+=1
        conn.send(a.tolist())
    res['rollouts'].append(dict(train=tr,eval=ev,success=row[1],steps=row[2],calls=calls,initial_observation_sha256=first,seconds=time.monotonic()-start))
    res['tt_calls_total']=p.device.counts['forward']
    print('rollout',res['rollouts'][-1],flush=True);persist()
conn.send('stop');sim.wait();srv.terminate();srv.wait();be.close()
