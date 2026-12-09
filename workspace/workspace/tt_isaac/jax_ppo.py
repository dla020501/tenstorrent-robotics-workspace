"""Released decPLM PPO loss/backpropagation/Adam as exportable tensor kernels.

Experimental until actual original-runner mini-batches pass CPU/native gates.
Uses dynamic actor/critic parameters and optimizer moments, never frozen weights.
"""
import numpy as np

POLICY='decplm-dynamic-ppo-adam-v1'
BATCH_FIELDS=('observations','critic_observations','actions','target_values',
              'advantages','returns','old_log_prob','old_mean','old_std')


def parameter_layout(records):
    expected={'std':(9,)}
    for part,inputs,outputs in [('actor',52,9),('critic',104,1)]:
        for index,a,b in [(0,inputs,128),(2,128,128),(4,128,outputs)]:
            expected[f'{part}.{index}.weight']=(b,a)
            expected[f'{part}.{index}.bias']=(b,)
    actual={r['name']:tuple(r['shape']) for r in records}
    if actual!=expected or len(records)!=len(expected):
        raise ValueError('Expected the original 52/104→128→128→9/1 actor/critic and scalar std')
    layout=[];offset=0
    for record in records:
        size=int(np.prod(record['shape']))
        layout.append({**record,'start':offset,'stop':offset+size});offset+=size
    return layout


def flatten(values,layout,prefix):
    return np.concatenate([np.asarray(values[prefix+r['name']],dtype='float32').reshape(-1) for r in layout])


def functions(layout,config):
    import jax
    import jax.numpy as jp
    if not config['use_clipped_value_loss']:
        raise ValueError('Audit changed original value loss configuration')
    beta1,beta2=config['betas'];eps=config['epsilon']
    def unpack(vector):
        return {r['name']:vector[r['start']:r['stop']].reshape(r['shape']) for r in layout}
    def network(parameters,part,observation):
        x=observation
        for index in (0,2,4):
            x=x@parameters[f'{part}.{index}.weight'].T+parameters[f'{part}.{index}.bias']
            if index!=4:x=jp.where(x>=0,x,jp.expm1(jp.minimum(x,0.)))
        return x
    def loss(p,*batch):
        observation,critic_observation,actions,target,advantage,returns,old_log_prob,old_mean,old_std=batch
        mean=network(p,'actor',observation)
        value=network(p,'critic',critic_observation)
        std=jp.maximum(p['std'],1e-8)
        log_prob=jp.sum(-.5*((actions-mean)/std)**2-jp.log(std)-.5*np.log(2*np.pi),axis=-1)
        entropy=jp.sum(jp.log(std)+.5*(1+np.log(2*np.pi)))
        if config['normalize_advantage_per_mini_batch']:
            advantage=(advantage-jp.mean(advantage))/(jp.std(advantage,ddof=1)+1e-8)
        ratio=jp.exp(log_prob-old_log_prob.reshape(-1))
        advantage=advantage.reshape(-1)
        surrogate=jp.mean(jp.maximum(-advantage*ratio,-advantage*jp.clip(ratio,1-config['clip_param'],1+config['clip_param'])))
        clipped=target+jp.clip(value-target,-config['clip_param'],config['clip_param'])
        value_loss=jp.mean(jp.maximum((value-returns)**2,(clipped-returns)**2))
        kl=jp.mean(jp.sum(jp.log(std/old_std+1e-5)+(old_std**2+(old_mean-mean)**2)/(2*std**2)-.5,axis=-1))
        total=surrogate+config['value_loss_coef']*value_loss-config['entropy_coef']*entropy
        return total,jp.stack([value_loss,surrogate,entropy,kl])
    def gradient(vector,*batch):
        # Differentiate the original parameter tensors. Differentiating slices
        # of one packed vector creates a full-vector zero pad per parameter;
        # TTNN's tiled pad cannot represent the 9 -> 54547 std-gradient pad.
        (total,metrics),parts=jax.value_and_grad(loss,has_aux=True)(unpack(vector),*batch)
        grad=jp.concatenate([parts[r['name']].reshape(-1) for r in layout])
        # Match the original norm-of-per-parameter-norms, including +1e-6.
        norms=jp.stack([jp.linalg.norm(parts[r['name']]) for r in layout])
        norm=jp.linalg.norm(norms)
        clipped=grad*jp.minimum(1.,config['max_grad_norm']/(norm+1e-6))
        return clipped,jp.concatenate([total.reshape(1),metrics,norm.reshape(1)])
    def adam(vector,first,second,step,learning_rate,grad):
        first=first+(1-beta1)*(grad-first)
        second=beta2*second+(1-beta2)*grad*grad
        count=step+1
        denominator=jp.sqrt(second)/jp.sqrt(1-beta2**count)+eps
        vector=vector-(learning_rate/(1-beta1**count))*first/denominator
        return vector,first,second,count
    def update(vector,first,second,step,learning_rate,*batch):
        grad,metrics=gradient(vector,*batch)
        return (*adam(vector,first,second,step,learning_rate,grad),grad,metrics)
    return {'gradient':gradient,'adam':adam,'update':update}
