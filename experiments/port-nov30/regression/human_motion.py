"""Action readout training on public 30 Hz retargeted human motions and a reduced native physics tracking test."""
import ast,sys,torch,numpy as np,pickle,hashlib,json,tempfile,subprocess
from pathlib import Path
from types import SimpleNamespace
from multiprocessing.connection import Listener
from omegaconf import OmegaConf
from common import *
src=OLD/'src/HumanVLA';sys.path.insert(0,str(src))
from models.dagger.vla_network import VLANetwork
from utils import torch_utils
torch.set_num_threads(2)
root=ROOT/'human-motion';pd=np.load(root/'native-pd.npz')
scale=torch.from_numpy(pd['scale']);offset=torch.from_numpy(pd['offset'])
node=next(n for n in ast.walk(ast.parse((src/'envs/HITRenv.py').read_text())) if isinstance(n,ast.FunctionDef) and n.name=='compute_prop_obs')
ctx=dict(torch=torch,torch_utils=torch_utils);exec(compile(ast.Module([node],[]),str(src/'envs/HITRenv.py'),'exec'),ctx)
def load(n):
    with (root/('OMOMO_sub1_largetable_'+n+'.pkl')).open('rb') as f:m=pickle.load(f)
    p=ctx['compute_prop_obs'](SimpleNamespace(num_body=15),*[fp(m[k]) for k in ['rigid_body_pos','rigid_body_rot','rigid_body_vel','rigid_body_anv']])
    a=fp((m['dof_pos']-offset)/scale);assert tuple(p.shape)==(m['num_frame'],223)
    return m,p,a
ma,pa,aa=load('011');mb,pb,ab=load('013')
cfg=OmegaConf.load(src/'cfg/student_rearrangement.yaml').student_network;cfg.prop_dim=223;cfg.text_dim=768
net=VLANetwork(cfg).eval().requires_grad_(False)
weights=OLD/'downloads/HumanVLA/student.pth'
net.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True)['weight'],strict=True)
be=TTBackend();head=TTLinear(net.actor_mlp[-1],be);net.actor_mlp[-1]=head;head.requires_grad_(True)
initial=snap(head)
with torch.no_grad():
    # Image and text are unavailable for these motion clips; cache their frozen constant branches.
    im=net.image_pre(net.image_backbone(torch.full((1,3,256,256),-1.)))
    tx=net.text_pre(torch.zeros(1,768))
def action(p,last):
    feat=torch.cat((net.prop_normalizer(p),last,im.expand(len(p),-1),tx.expand(len(p),-1)),1)
    return fp(net.actor_mlp(feat))
with torch.no_grad():
    signature=dict(prop=pa[:2],last_action=aa[:2],image=torch.full((2,3,256,256),-1.),text=torch.zeros(2,768))
    be.enabled=False
    cachecheck=metric(net.get_action(signature),action(pa[:2],aa[:2]))
    assert cachecheck['max_abs']<1e-5
split=torch.randperm(len(pa)-1,generator=torch.Generator().manual_seed(260))[:64]
r={};saved={};gr={};before={};after={};lr=.001
for dev in ('cpu','tt'):
    be.enabled=dev=='tt';head.load_state_dict(initial)
    with torch.no_grad():before[dev]=action(pb[:-1],ab[:-1]);loss_before=metric(before[dev],ab[1:])
    history=[]
    for idx in split.split(32):
        head.zero_grad();pred=action(pa[idx],aa[idx]);loss=fp((pred-aa[idx+1]).square().mean());loss.backward();g=gradient(head)
        if not history:gr[dev]=g
        history.append(loss.item());update(head,be,dev,lr,g)
    with torch.no_grad():after[dev]=action(pb[:-1],ab[:-1]);loss_after=metric(after[dev],ab[1:])
    saved[dev]=snap(head);torch.save(saved[dev],ROOT/'weights'/('human-motion-'+dev+'.pt'))
    r[dev]=dict(loss_history=history,heldout_before=loss_before,heldout_after=loss_after,changed=metric(flatten(saved[dev]),flatten(initial)))
cross={}
for tr,w in saved.items():
    head.load_state_dict(w)
    with torch.no_grad():
        be.enabled=False;a=action(pb[:-1],ab[:-1]);be.enabled=True;b=action(pb[:-1],ab[:-1]);cross[tr]=metric(a,b)
report=dict(dataset='Author Google Drive retargeted OMOMO_sub1_largetable_011(171 frames) and disjoint _013(186 frames), both 30 Hz. Target is next human joint angle with original IsaacGym PD offset/scale undone. No teacher action labels/camera observations were released in these motion files. Black RGB, zeros in text embedding, previous reference target for offline training.',source={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.glob('*')) if p.is_file()},pd='Queried from the Isaac Gym native humanoid asset; author methods compute_prop_obs/build_pd_offset_scale',train_start_frames=split.tolist(),n_train_examples=64,n_test_examples=len(pb)-1,trainable=28700,learning_rate=lr,updates=2,frozen_condition_cachecheck=cachecheck,first_gradient=metric(flatten(gr['cpu']),flatten(gr['tt'])),updated_weights=metric(flatten(saved['cpu']),flatten(saved['tt'])),initial_same_weights=metric(before['cpu'],before['tt']),trained_same_weights=cross,training=r)
save('human-real-motion',report)
rows=[]
with tempfile.TemporaryDirectory() as tmp,Listener(tmp+'/s') as server:
    with (ROOT/'logs/human-motion-physics.log').open('w') as f:
        proc=subprocess.Popen([str(ROOT/'human_motion_env.sh'),tmp+'/s'],stdout=f,stderr=f)
        with server.accept() as con:
            for frame in (10,30,60,80,105):
                for tr,dev in [('initial','cpu'),('cpu','cpu'),('tt','cpu')]:
                    be.enabled=dev=='tt';head.load_state_dict(initial if tr=='initial' else saved[tr]);last=ab[frame:frame+1]
                    initroot=torch.cat([mb[k][frame,0] for k in ['rigid_body_pos','rigid_body_rot','rigid_body_vel','rigid_body_anv']]).reshape(1,13)
                    j=torch.stack([mb['dof_pos'][frame],mb['dof_vel'][frame]],-1)
                    con.send((fp(initroot).numpy(),fp(j).numpy()));pos=[];joints=[];acts=[]
                    for t in range(61):
                        proprio,body,jstate=con.recv();pos.append(body);joints.append(jstate)
                        if t==0:initial_sha=hashlib.sha256(body.tobytes()+jstate.tobytes()).hexdigest()
                        if t<60:
                            with torch.no_grad():last=action(torch.from_numpy(proprio),last);con.send(last[0].numpy());acts.append(last[0].numpy())
                    js=torch.from_numpy(np.asarray(joints));ref=mb['dof_pos'][frame+1:frame+62];score=metric(js[:,:,0],ref)
                    b=np.asarray(pos);rootz=b[:,0,2];fn='human-motion-'+tr+'-'+dev+'-frame'+str(frame)
                    np.savez_compressed(ROOT/'videos'/(fn+'.npz'),qpos=js[:,:,0].numpy(),actions=np.asarray(acts),body=b,reference=ref.numpy())
                    rows.append(dict(train=tr,eval=dev,heldout_start_frame=frame,sim='NVIDIA Isaac Gym CPU PhysX, original 15-body/28-joint humanoid, ground only; original PD, no table/scene or cameras; after one fixed warmup frame. Blind motion tracking transfer, not HITR.',steps=60,hz=30,initial_sha256=initial_sha,joint_tracking_radians=score,minimum_pelvis_z=rootz.min().item(),final_pelvis_z=rootz[-1].item(),ever_pelvis_below_0_5m=bool((rootz<np.float32(.5)).any()),trajectory='videos/'+fn+'.npz'))
                    save('human-motion-roll',rows)
            con.send(None)
        assert proc.wait(timeout=35)==0
be.close()
