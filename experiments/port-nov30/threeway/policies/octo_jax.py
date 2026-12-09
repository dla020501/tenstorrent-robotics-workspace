"""Run Octo's original JAX/Flax ScoreActor on CPU and TT PJRT with real LIBERO 60000 params and a recorded vision-language embedding."""
import os,sys,json,hashlib,traceback
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
from flax.serialization import msgpack_restore
from octo.model.components.diffusion import create_diffusion_model,cosine_beta_schedule
D=Path(__file__).resolve().parent
arm=sys.argv[1];target='cpu' if arm=='cpu' else 'tt'
cp=D/'work/octo/60000/default/checkpoint';weights=msgpack_restore(cp.read_bytes())['heads_action']['diffusion_model']
f=np.load(D/'fixtures/octo-embedding.npz');stats=json.loads((D/'work/octo/dataset_statistics.json').read_text())['libero_object']['action']
cond=f['reverse_input'][:,32:-28].copy();assert cond.shape==(1,384)
s=np.asarray(stats['std'],np.float32);m=np.asarray(stats['mean'],np.float32)
action=np.where(stats['mask'],(f['actions']-m)/(s+1.e-8),f['actions']).reshape(1,28);action=np.clip(action,-5.,5.)
time=np.array([[7]],dtype=np.float32);noise=np.random.default_rng(125).standard_normal((1,28),dtype=np.float32)
# Compute the shared diffusion input once on host using Octo's cosine schedule.
steps=np.linspace(0,20,21,dtype=np.float64);a=np.cos((steps/20+.008)/1.008*np.pi/2)**2;a/=a[0];beta=np.clip(1-a[1:]/a[:-1],0,.999)
at=np.float32(np.cumprod(1-beta)[7]);noisy=np.sqrt(at)*action+np.sqrt(1-at)*noise
score=create_diffusion_model(out_dim=28,time_dim=32,num_blocks=3,dropout_rate=0.,hidden_dim=256,use_layer_norm=True)
def one(params,h,t,x,eps):
    def loss_fn(p):
        y=score.apply({'params':p},h,x,t,train=False)
        return jnp.mean((y-eps)**2),y
    (loss,pred),gradients=jax.value_and_grad(loss_fn,has_aux=True)(params)
    g=gradients['reverse_network']['Dense_1']['kernel']
    w=params['reverse_network']['Dense_1']['kernel']
    return loss,pred,g,w-jnp.float32(.0001)*g
summary=dict(model='Octo-Small 1.5 LIBERO',framework='Unmodified Octo JAX/Flax original ScoreActor incl. three residual/LayerNorm blocks, conditions/time/noisy actions and all gradients; SGD measured on final projection',arm=arm,checkpoint='cyrusneary/octo-finetuned-libero@f8a0888c, small LIBERO step 60000',weight_sha256=hashlib.sha256(cp.read_bytes()).hexdigest(),source_commit=os.popen('git -C /data/s2/minseok/vla7/src/octo rev-parse HEAD').read().strip(),jax=jax.__version__,input_sha256=hashlib.sha256(b''.join(x.tobytes() for x in [cond,time,noisy,noise])).hexdigest(),input='GGUF recording of same checkpoint on LIBERO Object demo8 frame24; 384-dim observation embedding extracted prior to native denoiser, then shared noisy next 4 actions and fixed noise. No JAX backbone measured in this run.')
try:
    d=jax.devices(target)[0];summary['device']=str(d)
    put=lambda x:jax.device_put(jnp.asarray(x),d)
    p=jax.tree.map(put,weights);h,t,x,e=map(put,[cond,time,noisy,noise])
    vals=jax.jit(one)(p,h,t,x,e);a={k:np.array(v) for k,v in zip(['loss','forward','gradient','weight_after'],vals)}
    if arm=='cpu':
        np.savez(D/'work/octo-jax-reference.npz',**a)
        # Prepare a real input to the exact last dense projection through Flax's
        # public method interceptor. Verify the captured contraction reproduces
        # the full original denoiser for this noised example.
        from flax import linen as nn
        buffers=[]
        def intercept(next_fn,args,kwargs,context):
            if context.module.name=='Dense_1' and context.module.parent is not None and context.module.parent.name=='reverse_network' and type(context.module).__name__=='Dense' and context.method_name=='__call__':buffers.append(np.asarray(args[0]))
            return next_fn(*args,**kwargs)
        with nn.intercept_methods(intercept):
            y=score.apply({'params':p},h,x,t,train=False)
        assert len(buffers)==1,len(buffers)
        w=weights['reverse_network']['Dense_1'];nt=buffers[0]@w['kernel']+w['bias']
        assert np.max(np.abs(nt-a['forward']))<.0001
        np.savez(D/'fixtures/octo-final.npz',x=buffers[0],w=w['kernel'].T.copy(),b=w['bias'],dy=(2/28*(a['forward']-noise)).copy(),y=a['forward'],gold_weight_grad=a['gradient'].T.copy(),loss=a['loss'])
        save={}
        def flatten(key,obj):
            if isinstance(obj,dict):
                for k,v in obj.items():flatten(key+'__'+k if key else k,v)
            else:save[key]=obj
        flatten('',weights)
        np.savez(D/'fixtures/octo-score.npz',**save,condition=cond,time=time,noisy=noisy,noise=noise)
    ref=np.load(D/'work/octo-jax-reference.npz')
    summary.update(status='completed',loss=float(a['loss']),error={k:{'max':float(np.max(np.abs(v-ref[k]))),'mae':float(np.mean(np.abs(v-ref[k]))),'nonfinite':int((~np.isfinite(v)).sum())} for k,v in a.items()})
except Exception as err:
    traceback.print_exc();summary.update(status='error',exception=type(err).__name__,message=str(err)[:1800])
if arm!='cpu':
    from linkcheck import check
    try:summary['pcie']=check()
    except Exception as err:summary['pcie_error']=str(err)
(D/'results'/f'octo-jax-{arm}.json').write_text(json.dumps(summary,indent=2,allow_nan=False));print(summary,flush=True)
