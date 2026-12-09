import os,sys,json,time,socket,struct,subprocess,threading,hashlib,traceback
from pathlib import Path
from multiprocessing.connection import Listener
import numpy as np,torch,h5py
from PIL import Image
from tt_smolvla.tt_backend import TTBackend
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
out=Path('/workspace/workspace/outputs/vla7')
ts=int(time.time())
stem=f'{arch}-{ts}'
proj=f'/tmp/v7-{stem}.sock'
simpath=proj+'.sim'
torch.set_num_threads(1)
class Projection:
    def __init__(self):
        self.backend='cpu'
        self.g=1.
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
port=5900+list(configs).index(arch)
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
    (out/f'{arch}.json').write_text(json.dumps(res,indent=2))
res={'checkpoint':str(wfile),'layer':layer,'horizon':horizon,'full_model_on_npu':False,'samples':[],'gain':{},'rollouts':[]}
fpath=next(Path('/data/libero/libero_object').glob('*alphabet*'))
task=fpath.stem.removesuffix('_demo').replace('_',' ')
with h5py.File(fpath) as f:
    samples=[]
    for demo,t in [(8,24),(9,48),(11,32)]:
        d=f[f'data/demo_{demo}']
        obs=d['obs']
        samples.append((task,np.ascontiguousarray(obs['agentview_rgb'][t][::-1,::-1]),np.ascontiguousarray(obs['eye_in_hand_rgb'][t][::-1,::-1]),np.r_[obs['ee_states'][t],obs['gripper_states'][t]].astype('float32'),d['actions'][t+1:t+1+horizon,:6].copy()))
pred={}
for be in ['cpu','tt']:
    p.backend=be
    vals=[]
    derivatives=[]
    for i,s in enumerate(samples):
        client._episode=1;client._step=i
        p.g=1.
        a=action(*s[:4]); pred[be,i]=a
        if i<2:
            client._step=i;p.g=1.02
            b=action(*s[:4])
            derivatives.append((b[:,:6]-a[:,:6])/.02)
            vals.append(s[4][:len(a)]-a[:,:6])
    gain=1.+float(np.clip(sum(np.sum(x*y) for x,y in zip(vals,derivatives))/(sum(np.sum(x*x) for x in derivatives)+1e-9),-.05,.05))
    p.g=gain
    res['gain'][be]=gain
    for i,s in enumerate(samples):
        client._step=i
        a=action(*s[:4])
        def mse(z):return float(((z[:,:6]-s[4][:len(z)])**2).mean())
        res['samples'].append(dict(backend=be,demo=[8,9,11][i],t=[24,48,32][i],split='train' if i<2 else 'held_out',before=mse(pred[be,i]),after=mse(a)))
    print('training',be,res['gain'],res['samples'][-1],flush=True);persist()
d=np.concatenate([pred['cpu',i]-pred['tt',i] for i in range(len(samples))])
res['same_weights']={'mae6':float(abs(d[:,:6]).mean()),'maxabs6':float(abs(d[:,:6]).max()),'gripper_values_unequal':int(np.count_nonzero(d[:,6])),'gripper_sign_disagreements':int(sum(np.count_nonzero(np.sign(pred['cpu',i][:,6])!=np.sign(pred['tt',i][:,6])) for i in range(len(samples)))),'actions':len(d)}
res['tt_calls_training_and_parity']=p.device.counts['forward']
persist()
senv=dict(os.environ,LIBERO_CONFIG_PATH='/data/s2/minseok/vla-jepa/rollout-sim-config',PYTHONPATH='/workspace/workspace/third_party/LIBERO',MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl',EGL_PLATFORM='surfaceless',LIBGL_ALWAYS_SOFTWARE='1',OPENBLAS_NUM_THREADS='1',LP_NUM_THREADS='2',OMP_NUM_THREADS='1')
senv.pop('LD_LIBRARY_PATH',None)
listener=Listener(simpath)
sim=subprocess.Popen(['/data/s2/minseok/vla-jepa/rollout-sim-venv/bin/python',root/'sim.py',simpath,'libero_object'],env=senv,stdout=open(root/'logs'/f'{stem}.sim','w'),stderr=subprocess.STDOUT)
atexit.register(sim.terminate)
conn=listener.accept()
for tr,ev in [('cpu','cpu'),('tt','tt'),('cpu','tt'),('tt','cpu')]:
    p.backend=ev;p.g=res['gain'][tr]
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
conn.send('stop');sim.wait();srv.terminate();srv.wait()
