"""Compile but never execute native TT-JAX Octo raw-image full stochastic action sampling graph."""
from pathlib import Path
import hashlib,json,os,sys,time,traceback
import numpy as np
import jax,jax.numpy as jnp
from flax.serialization import msgpack_restore
D=Path(__file__).resolve().parent;os.chdir(D/'work');p=D/'work/octo';start=time.monotonic()
if not hasattr(jax.random,'KeyArray'):jax.random.KeyArray=jax.Array
if not hasattr(jax,'tree_map'):jax.tree_map=jax.tree_util.tree_map
from octo.model.octo_module import OctoModule
from linkcheck import check
r=dict(stage='starting',status='running',scope='No-execution compiler test of the full source JAX/Flax stochastic rollout policy from raw RGB uint8, language token IDs and history masks through all 20 DDPM steps. Uses abstract input/parameter signatures from original checkpoint and actual LIBERO inputs; no tensor data was sent to the device, no environment run in this control.')
record=D/'results/octo-native-stochastic-compile.json'
def save():record.write_text(json.dumps(r,indent=2,allow_nan=False))
save()
try:
 stats=json.loads((p/'dataset_statistics.json').read_text())['libero_object']['action'];cfg=json.loads((p/'config.json').read_text());net=OctoModule.create(**cfg['model']);batch=msgpack_restore((p/'example_batch.msgpack').read_bytes());raw=msgpack_restore((p/'60000/default/checkpoint').read_bytes());f=np.load(D/'fixtures/octo-full-input.npz');task=batch['task'];task['language_instruction']={'input_ids':f['ids'],'attention_mask':f['mask']};task['pad_mask_dict']['language_instruction']=np.ones(1,dtype=bool);mask=np.array([[False,True]]);ob={'pad_mask_dict':{'image_primary':mask},'image_primary':f['images'],'timestep_pad_mask':mask,'timestep':np.array([[0,0]],np.int32)}
 def spec(x):return jax.ShapeDtypeStruct(x.shape,x.dtype)
 params=jax.tree.map(spec,raw);obs=jax.tree.map(spec,ob);tasks=jax.tree.map(spec,task);rng=jax.ShapeDtypeStruct((2,),jnp.uint32)
 @jax.jit
 def policy(params,ob,task,key):
  bound=net.bind({'params':params});out=bound.octo_transformer(ob,task,ob['timestep_pad_mask'],train=False);a=bound.heads['action'].predict_action(out,rng=key,train=False,embodiment_action_dim=7);return jnp.where(jnp.asarray(stats['mask']),a*jnp.asarray(stats['std'])+jnp.asarray(stats['mean']),a)
 r['stage']='open PJRT TT compiler client';save();device=jax.devices('tt')[0];r.update(device=str(device),pcie=check(),stage='abstract StableHLO lowering');save();lower=policy.lower(params,obs,tasks,rng);h=lower.as_text();r.update(stablehlo_sha256=hashlib.sha256(h.encode()).hexdigest(),stablehlo_bytes=len(h),while_loops=h.count('stablehlo.while'),image_signature=str(obs['image_primary']),result=str(lower.out_info));(D/'results/octo-native-stochastic.mlir').write_text(h);r['stage']='TT PJRT ahead-of-time compile';save();exe=lower.compile();r.update(status='compiled',stage='TT PJRT compiled without execution',compile_object=type(exe).__name__)
except Exception as ex:r.update(status='error',exception=type(ex).__name__,message=str(ex)[:2200]);traceback.print_exc()
r['wall_seconds']=time.monotonic()-start;r['hardware_execution_calls']=0;save();print(r,flush=True)
