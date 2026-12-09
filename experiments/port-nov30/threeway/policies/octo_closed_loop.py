"""Closed-loop LIBERO Object episode with the original complete Flax Octo Transformer and the upstream 20-step stochastic DDPM sampler."""
from pathlib import Path
import os,sys,hashlib,json,traceback,time,tempfile,subprocess
from multiprocessing.connection import Listener
from collections import deque
import numpy as np
import jax,jax.numpy as jnp
from flax.serialization import msgpack_restore
D=Path(__file__).resolve().parent;arm=sys.argv[1];R=D/'rollsim';p=D/'work/octo'
os.chdir(D/'work')
if not hasattr(jax.random,'KeyArray'):jax.random.KeyArray=jax.Array
if not hasattr(jax,'tree_map'):jax.tree_map=jax.tree_util.tree_map
from octo.model.octo_module import OctoModule
from transformers import AutoTokenizer
r={'model':'Octo-Small LIBERO step 60000','arm':arm,'suite':'libero_object','task_id':0,'state':0,'physics_seed':7,'policy_rng_seed':42,'steps_limit':280,'diffusion_steps':20,'action_horizon':4,'history':2,'placement':'Full original transformer and original stochastic DDPM on JAX CPU','original_module':'OctoModule.octo_transformer + DiffusionActionHead.predict_action, normal-scale statistics from checkpoint libero_object, gripper threshold >0.5 maps to -1 in LIBERO. One policy query per four simulated steps; image window comprises the last two consecutive true simulator observations. No residual head or adaptation.'}
report=D/'results'/f'octo-rollout-{arm}.json'
def save():report.write_text(json.dumps(r,indent=2,allow_nan=False))
try:
 t0=time.monotonic();c=json.loads((p/'config.json').read_text());net=OctoModule.create(**c['model']);weights=msgpack_restore((p/'60000/default/checkpoint').read_bytes());r['checkpoint_sha256']=hashlib.sha256((p/'60000/default/checkpoint').read_bytes()).hexdigest()
 params=jax.tree.map(jnp.asarray,weights);batch=msgpack_restore((p/'example_batch.msgpack').read_bytes());stats=json.loads((p/'dataset_statistics.json').read_text())['libero_object']['action']
 tok=AutoTokenizer.from_pretrained('/data/s2/minseok/vla7/tokens/octo',local_files_only=True);seed=jax.random.PRNGKey(42)
 if arm=='port':
  from octo_callback import make_port
  predict=make_port();r['placement']='Original CPU JAX transformer, original 20-step DDPM state update, PRNG and normalization; each complete ScoreActor forward inside DDPM uses the explicit FP32 Blackhole worker.'
 @jax.jit
 def policy(params,ob,task,key):
  root=net.bind({'params':params});out=root.octo_transformer(ob,task,ob['timestep_pad_mask'],train=False);head=root.heads['action'];act=(predict(head,out,rng=key,train=False,embodiment_action_dim=7) if arm=='port' else head.predict_action(out,rng=key,train=False,embodiment_action_dim=7))
  return jnp.where(jnp.asarray(stats['mask']),act*jnp.asarray(stats['std'])+jnp.asarray(stats['mean']),act)
 r['status']='running';save();slug='octo-jax-original-'+arm+'-'+str(os.getpid());vid=R/'clips'/(slug+'-0.mp4');history=deque(maxlen=2);queue=deque();actions=[];frames=[];n=0;calls=0
 senv=dict(os.environ,LIBERO_CONFIG_PATH='/data/s2/minseok/vla-jepa/rollout-sim-config',PYTHONPATH='/workspace/workspace/third_party/LIBERO',MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl',EGL_PLATFORM='surfaceless',LIBGL_ALWAYS_SOFTWARE='1',OPENBLAS_NUM_THREADS='1',LP_NUM_THREADS='2',OMP_NUM_THREADS='1',REPLAY_SERIES=slug)
 senv.pop('LD_LIBRARY_PATH',None)
 with tempfile.TemporaryDirectory() as d,Listener(d+'/s') as ln,(D/'logs'/f'octo-rollout-sim-{arm}.log').open('w') as log:
  sim=subprocess.Popen(['/data/s2/minseok/vla-jepa/rollout-sim-venv/bin/python',R/'sim.py',d+'/s','libero_object'],env=senv,stdout=log,stderr=log)
  try:
   with ln.accept() as conn:
    conn.send(('start',0))
    while True:
     msg=conn.recv()
     if msg[0]=='done':break
     _,lang,im,wrist,state=msg
     if n==0:
      r['initial_observation_sha256']=hashlib.sha256(im.tobytes()+wrist.tobytes()+state.tobytes()).hexdigest();r['task']=lang;task=batch['task'];ids=tok(lang,return_tensors='np',padding='max_length',max_length=16,truncation=True);task['language_instruction']={k:np.asarray(v,dtype=np.int32) for k,v in ids.items()};task['pad_mask_dict']['language_instruction']=np.ones(1,dtype=bool);task=jax.tree.map(jnp.asarray,task)
     history.append(im)
     if not queue:
      hist=[history[0],history[-1]];mask=np.array([[n!=0,True]])
      ob={'pad_mask_dict':{'image_primary':mask},'image_primary':np.stack(hist)[None], 'timestep_pad_mask':mask,'timestep':np.array([[max(n-1,0),n]],np.int32)};seed,key=jax.random.split(seed)
      pos=np.asarray(policy(params,ob,task,key))[0].copy();assert pos.shape==(4,7) and np.isfinite(pos).all();pos[:,6]=np.where(pos[:,6]>.5,-1,1);queue.extend(pos);calls+=1
     act=queue.popleft();conn.send([act.tolist()]);actions.append(act);n+=1
     if n%32==0:r['progress_steps']=n;r['policy_calls']=calls;save();print(n,calls,flush=True)
    conn.send('stop');r.update(status='completed',success=bool(msg[1]),steps=int(msg[2]),policy_calls=calls)
   sim.wait(timeout=30)
  finally:
   if sim.poll() is None:sim.terminate();sim.wait(timeout=15)
 assert vid.exists() and vid.stat().st_size>10000;dst=D/'results'/f'octo-rollout-{arm}.mp4';vid.replace(dst);meta=json.loads(vid.with_suffix('.json').read_text());r.update(video=str(dst.relative_to(D)),video_sha256=hashlib.sha256(dst.read_bytes()).hexdigest(),video_frames=meta['frames'],seconds=time.monotonic()-t0,jax_version=jax.__version__)
 assert r['steps']==n;np.savez_compressed(D/'results'/f'octo-rollout-{arm}-actions.npz',actions=np.stack(actions));r['actions_sha256']=hashlib.sha256(np.stack(actions).tobytes()).hexdigest()
except Exception as ex:r.update(status='error',exception=type(ex).__name__,message=str(ex)[:1100]);traceback.print_exc()
save();print(r,flush=True)
