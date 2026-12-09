"""Re-evaluate the two original residual-head updates on disjoint trajectories, then run paired rollouts."""
from pathlib import Path
import os,sys
archive=Path('/data/s2/minseok/fp32-nov29/policies-b/fp32loss')
source=Path(__file__).with_name('residual_policy.py')
exec(compile(source.read_text().split('weights={};before={};post={}')[0],str(source),'exec'))
def saved(state):
 if state=='base':return initial
 if state=='extended':return torch.load(root/'generated'/'octo-extended-tt.pt',weights_only=True)
 return torch.load(archive/'generated'/f'{arch}_{state}.pt',weights_only=True)
def digest(tensor):return hashlib.sha256(tensor.detach().numpy().tobytes()).hexdigest()
def load_demo(f,demo,t):
 d=f[f'data/demo_{demo}'];o=d['obs'];st=np.r_[o['ee_states'][t],o['gripper_states'][t]].astype('float32')
 return ((task,np.ascontiguousarray(o['agentview_rgb'][t][::-1,::-1]),np.ascontiguousarray(o['eye_in_hand_rgb'][t][::-1,::-1]),st),
         torch.tensor(d['actions'][t+1:t+horizon+1,:6],dtype=torch.float32))
def evaluate_fixed(mode):
 p.backend=mode;be.enabled=mode=='tt'
 with h5py.File(fpath) as f:
  for di,(demo,t,group) in enumerate(pairs):
   ob,y=load_demo(f,demo,t)
   client._episode=1;client._step=di
   a=torch.from_numpy(frozen_action(*ob)[:,:6].copy());x=feature()
   vals={}
   for name in ('base','cpu','tt'):
    head.load_state_dict(saved(name))
    with torch.no_grad():delta=head(x).reshape(horizon,6)
    vals[name]=float((a+delta-y).square().mean(dtype=torch.float32))
   report['fixed'][mode].append(dict(demo=demo,t=t,split=group,mse=vals))
def write(): (root/'results'/f'{arch}-gain-{job}.json').write_text(json.dumps(report,indent=2))
pairs=[(8,24,'train'),(9,48,'train'),(11,32,'prior_validation')]+[(d,t,'new_holdout') for d in [12,20,31,37,44] for t in (24,48)]
job=sys.argv[2]
if arch=='octo' and job=='roll' and not (root/'generated/octo-extended-tt.pt').exists():
 with (root/'logs/reserved-training.log').open('w') as runlog:
  subprocess.run(['bash',str(root/'reserved_training.sh')],stdout=runlog,stderr=subprocess.STDOUT,check=True)
report=dict(model=arch,job=job,hdf5=fpath.name,train=[8,9],fixed={},rollouts=[],note='Targets are next-action windows, six arm axes. Head MSE uses raw prediction before rollout clipping. New evaluation frames are from trajectories excluded from the two recorded SGD updates.')
if job=='extended':
 progress=root/'results/octo-gain-extended.json'
 if progress.exists():report=json.loads(progress.read_text())
for mode in (['cpu','tt'] if job=='fixed' else []):
 report['fixed'][mode]=[];evaluate_fixed(mode);write()
if job=='fixed':
 report['params']=head.weight.numel()+head.bias.numel()
 report['changed_from_zero']=int(sum(torch.count_nonzero(v).item() for v in saved('tt').values()))
 report['cpu_npu_max_delta']=max(float((saved('cpu')[k]-v).abs().max()) for k,v in saved('tt').items())
 report['worker']=dict(be.counts);write()
else:
 machine=os.getenv('EXPERT_EVALUATOR','tt');p.backend=machine;be.enabled=machine=='tt'
 from multiprocessing.connection import Listener
 import tempfile
 senv=dict(os.environ,LIBERO_CONFIG_PATH='/data/s2/minseok/vla-jepa/rollout-sim-config',PYTHONPATH='/workspace/workspace/third_party/LIBERO',MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl',EGL_PLATFORM='surfaceless',LIBGL_ALWAYS_SOFTWARE='1',OPENBLAS_NUM_THREADS='1',LP_NUM_THREADS='2',OMP_NUM_THREADS='1')
 senv.pop('LD_LIBRARY_PATH',None)
 with tempfile.TemporaryDirectory(dir='/tmp') as d, open(root/'logs'/f'{arch}-{job}.sim','w') as log:
  sock=d+'/s'
  with Listener(sock) as listen:
   sim=subprocess.Popen(['/data/s2/minseok/vla-jepa/rollout-sim-venv/bin/python',root/('sim_physics.py' if job=='extended' else 'sim.py'),sock,'libero_object'],env=senv,stdout=log,stderr=subprocess.STDOUT)
   try:
    with listen.accept() as conn:
     for init in map(int,sys.argv[3:]):
      if job=='extended':
       reference=json.loads((root/'results/octo-gain-roll.json').read_text())['rollouts']
       if any(r['state']=='extended' and r['init']==init for r in report['rollouts']):continue
       has_base=any(r['state']=='base' and r['init']==init for r in reference+report['rollouts'])
       states=['extended'] if has_base else ['base','extended']
      else:states=['base','extended'] if job=='extendedcpu' else ['base','tt']
      for state in states:
       head.load_state_dict(saved(state));client._episode=1;client._step=0
       conn.send(('start',init));steps=0;acts=[];first=None
       while True:
        row=conn.recv()
        if row[0]=='done':break
        if first is None:first=hashlib.sha256(b''.join(x.tobytes() for x in row[2:])).hexdigest()
        act=action(*row[1:]);acts.extend(act);conn.send(act.tolist())
       clip_series=os.environ['REPLAY_SERIES'];clip_index=int((root/'clips'/f'{clip_series}.count').read_text())-1
       report['rollouts'].append(dict(state=state,eval=machine,init=init,sim_seed=7,noise_seed=42,success=row[1],steps=row[2],clip=f'{clip_series}-{clip_index}.mp4',initial_sha256=first,applied_actions_sha256=hashlib.sha256(np.asarray(acts[:row[2]],dtype='<f4').tobytes()).hexdigest()));write()
       print(arch,report['rollouts'][-1],flush=True)
      if job=='extended':
       before=next(r for r in reference+report['rollouts'] if r['init']==init and r['state']=='base');assert before['initial_sha256']==report['rollouts'][-1]['initial_sha256']
      else:assert report['rollouts'][-2]['initial_sha256']==report['rollouts'][-1]['initial_sha256']
     conn.send('stop')
   finally:
    sim.wait(timeout=60) if sim.poll() is not None else sim.terminate()
be.close();srv.terminate();srv.wait()
