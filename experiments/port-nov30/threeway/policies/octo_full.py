"""Unmodified Octo Flax transformer + diffusion head on a real LIBERO clip; checkpoint restores from raw official msgpack."""
from pathlib import Path
import sys,os,json,traceback,hashlib,time
import numpy as np
import jax,jax.numpy as jnp
from flax.serialization import msgpack_restore
D=Path(__file__).resolve().parent;arm=sys.argv[1];target='cpu' if arm.startswith('cpu') else 'tt'
p=D/'work/octo'
# Octo's annotations import KeyArray from JAX 0.4.20. JAX 0.7 changes that
# type name to Array. This compatibility alias does not change any calculation.
if not hasattr(jax.random,'KeyArray'):jax.random.KeyArray=jax.Array
if not hasattr(jax,'tree_map'):jax.tree_map=jax.tree_util.tree_map
from octo.model.octo_module import OctoModule
from octo.model.components.action_heads import continuous_loss
config=json.loads((p/'config.json').read_text());model=OctoModule.create(**config['model'])
f=np.load(D/'fixtures/octo-full-input.npz')
batch=msgpack_restore((p/'example_batch.msgpack').read_bytes());params=msgpack_restore((p/'60000/default/checkpoint').read_bytes())
obs={'pad_mask_dict':{}};task=batch['task']
obs['image_primary']=f['images'];obs['timestep_pad_mask']=np.ones((1,2),dtype=bool);obs['timestep']=np.array([[23,24]],dtype=np.int32)
if arm.endswith('pixels-f32'):obs['image_primary']=obs['image_primary'].astype(np.float32)
task['language_instruction']={'input_ids':f['ids'],'attention_mask':f['mask']}
obs['pad_mask_dict']['image_primary']=np.ones((1,2),dtype=bool);task['pad_mask_dict']['language_instruction']=np.ones((1,),dtype=bool)
res={'arm':arm,'model':'Octo-Small LIBERO','scope':'Original Flax OctoModule.create and native OctoTransformer from two real RGB frames plus T5 token IDs; upstream model classes and parameters unchanged. JAX 0.7 provides old KeyArray type name as Array and tree_map as tree_util.tree_map in runner, read official msgpack directly. Full evaluation includes denoiser with a common explicit noisy action per timestep (no DDPM rollout claimed).','jax_version':jax.__version__,'input_sha256':hashlib.sha256((D/'fixtures/octo-full-input.npz').read_bytes()).hexdigest(),'checkpoint_sha256':hashlib.sha256((p/'60000/default/checkpoint').read_bytes()).hexdigest()}
try:
    d=jax.devices(target)[0];print('selected',d,flush=True)
    put=lambda x:jax.device_put(np.asarray(x),d)
    raw=np.load(D/'fixtures/octo-score.npz');noisy=np.repeat(raw['noisy'][None],2,axis=1);times=np.full((1,2,1),7,dtype=np.float32)
    params=jax.tree.map(put,params);ob=jax.tree.map(put,obs);task=jax.tree.map(put,task);t=put(times);xt=put(noisy)
    def forward(params,ob,task,t,xt):
        bound=model.bind({'params':params});out=bound.octo_transformer(ob,task,ob['timestep_pad_mask'],train=False)
        pred=bound.heads['action'](out,time=t,noisy_actions=xt,train=False)
        return out['readout_action'].tokens.mean(axis=-2),pred
    print('tracing',flush=True);enc,pred=jax.jit(forward)(params,ob,task,t,xt);enc,pred=np.asarray(enc),np.asarray(pred);print(enc.shape,pred.shape,flush=True)
    if arm=='cpu':np.savez(D/'work/octo-full-ref.npz',embedding=enc,prediction=pred)
    ref=np.load(D/'work/octo-full-ref.npz')
    res.update(status='completed',loss=float(((pred[:,-1]-raw['noise'])**2).mean()),error={n:{'max':float(abs(a-ref[n]).max()),'mae':float(abs(a-ref[n]).mean())} for n,a in [('embedding',enc),('prediction',pred)]})
except Exception as ex:
    traceback.print_exc();res.update(status='error',exception=type(ex).__name__,message=str(ex)[:2400])
if not arm.startswith('cpu'):
    from linkcheck import check
    try:res['pcie']=check()
    except Exception as ex:res['pcie_error']=str(ex)
(D/'results'/f'octo-full-{arm}.json').write_text(json.dumps(res,indent=2));print(res)
