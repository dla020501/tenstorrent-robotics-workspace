"""Full-batch MAPush PPO on a single selected device, including ValueNorm and both Adam moments."""
import math
import re
import hashlib
import json
import sys
import time
from pathlib import Path

import torch
from precision_contract import fp32
from torch.nn import functional as F
from mapush_policy import Policy,WEIGHTS
from accurate_ops import patch, ExactGaussian, sum_fp32,mean_fp32

ROOT=Path(__file__).resolve().parent

def save(path,record):
    (ROOT/path).write_text(json.dumps(record,indent=2,allow_nan=False))

def cpu(t):
    return t.detach().cpu().contiguous()

def digest(t):
    return hashlib.sha256(cpu(t).numpy().tobytes()).hexdigest()

class Engine:
    def __init__(self,kind):
        self.kind=kind
        self.tx=None
        self.device=torch.device('cpu')
        if kind=='xla':
            import torch_xla as tx
            tx.set_custom_compile_options({'optimization_level':'0','math_fidelity':'hifi4','fp32_dest_acc_en':'true'})
            self.tx=tx
            self.device=tx.device()
    def sync(self):
        if self.tx:self.tx.sync(wait=True)
    def counters(self):
        if not self.tx:return {}
        import torch_xla.debug.metrics as met
        return dict(fallback_ops=met.executed_fallback_ops(),aten={k:met.counter_value(k) for k in met.counter_names() if k.startswith('aten::')},metrics={k:str(met.metric_data(k)[:2]) for k in met.metric_names()})
    def ir(self,tensors,filename):
        if self.tx:
            import torch_xla.core.xla_model as xm
            ir=xm.get_stablehlo(tensors)
            (ROOT/'logs'/filename).write_text(ir)
            if re.search(r'tensor<[^>]*(?:bf16|f16|f64)>',ir):
                raise TypeError(f'{filename} contains a non-FP32 floating tensor')

class ResidentAdam:
    def __init__(self,model,dev):
        self.params=dict(model.named_parameters())
        self.state={k:(torch.zeros_like(p),torch.zeros_like(p)) for k,p in self.params.items()}
        self.step_counter=torch.zeros(1,device=dev)
        self.beta1_power=torch.ones(1,device=dev)
        self.beta2_power=torch.ones(1,device=dev)
    @torch.no_grad()
    def step(self):
        self.step_counter.add_(1.)
        self.beta1_power.mul_(.9)
        self.beta2_power.mul_(.999)
        correction1=1.-self.beta1_power
        sqrt_correction2=torch.sqrt(1.-self.beta2_power)
        for k,p in self.params.items():
            m,v=self.state[k]
            g=p.grad
            m.lerp_(g,.1)
            v.mul_(.999).addcmul_(g,g,value=.001)
            denominator=v.sqrt()/sqrt_correction2+1e-5
            p.sub_((.0005/correction1)*m/denominator)
    def payload(self):
        return {k:{'exp_avg':cpu(m),'exp_avg_sq':cpu(v)} for k,(m,v) in self.state.items()}

def setup(e):
    model=Policy()
    if e.tx:patch(model)
    model=model.to(e.device)
    norm=model.critic.value_normalizer
    for key in ('running_mean','running_mean_sq','debiasing_term'):
        setattr(norm,key,getattr(norm,key).to(e.device))
    return model

def huber(error):
    return torch.where(error.abs()<=error.new_tensor(10.),.5*error.square(),10.*(error.abs()-5.))

def loss(model,b):
    action_mean=model.mean(b['obs'])
    logstd=model.actor.act.action_out.logstd._bias.reshape(1,3)
    on_tt=action_mean.device.type=="xla"
    reduce_sum=sum_fp32 if on_tt else torch.sum
    reduce_mean=mean_fp32 if on_tt else torch.mean
    logp=ExactGaussian.apply(action_mean,logstd,b["actions"]) if on_tt else -.5*(b["actions"]-action_mean).square()*(-2*logstd).exp()-logstd-.5*math.log(2*math.pi)
    ratio=(logp-b['old_logp']).exp()
    adv=b['advantages'].reshape(-1,1)
    actor=-reduce_mean(reduce_sum(torch.minimum(ratio*adv,ratio.clamp(ratio.new_tensor(.8),ratio.new_tensor(1.2))*adv),1))
    entropy=reduce_sum(logstd+.5*(1+math.log(2*math.pi)))
    value=model.value(b['obs'])
    old=b['oldv']
    clipped=old+(value-old).clamp(value.new_tensor(-.2),value.new_tensor(.2))
    norm=model.critic.value_normalizer
    target=b['returns']
    with torch.no_grad():
        beta=norm.beta
        norm.running_mean.mul_(beta).add_(reduce_mean(target)*(1.-beta))
        norm.running_mean_sq.mul_(beta).add_(reduce_mean(target.square())*(1.-beta))
        norm.debiasing_term.mul_(beta).add_(1.-beta)
        w=norm.debiasing_term.clamp(min=norm.epsilon)
        mean=norm.running_mean/w
        var=(norm.running_mean_sq/w-mean.square()).clamp(min=.01)
        z=(target-mean)*torch.rsqrt(var)
    vl=reduce_mean(torch.maximum(huber(value-z),huber(clipped-z)))
    return actor-.01*entropy,.5*vl

def clip(module):
    params=list(module.parameters())
    reducer=sum_fp32 if params[0].device.type=="xla" else torch.sum
    sq=reducer(torch.stack([reducer(p.grad.square()) for p in params]))
    norm=sq.sqrt()
    coef=(10./(norm+1e-6)).clamp(max=1.)
    for p in params:p.grad.mul_(coef)
    return norm

def train(kind,source='native-batch-cpu.pt',tag=None):
    tag=tag or kind
    torch.set_num_threads(1)
    e=Engine(kind)
    model=setup(e)
    b={k:v.to(e.device) for k,v in torch.load(ROOT/'data'/source,weights_only=True).items()}
    opt=ResidentAdam(model,e.device)
    e.sync()
    initial={k:cpu(v).clone() for k,v in model.named_parameters()}
    initial_hash={k:digest(v) for k,v in model.named_parameters()}
    epoch_rows=[]
    placement={}
    for epoch in range(10):
        epoch_started=time.monotonic()
        for p in model.parameters():p.grad=None
        for key,t in b.items():
            if key=='dones':
                assert t.dtype==torch.bool
            else:fp32(t,'batch '+key)
        al,cl=loss(model,b)
        fp32(al,'actor loss');fp32(cl,'critic loss')
        if epoch==0:e.ir([al,cl],'loss-'+tag+'.mlir')
        e.sync()
        al.backward()
        cl.backward()
        if epoch==0:e.ir([p.grad for p in model.parameters()],'backward-'+tag+'.mlir')
        e.sync()
        ag=clip(model.actor);cg=clip(model.critic)
        if epoch==0:e.ir([ag,cg,*[p.grad for p in model.parameters()]],'clip-'+tag+'.mlir')
        e.sync()
        opt.step()
        for name,p in model.named_parameters():
            for label,t in [('weight',p),('gradient',p.grad),('m',opt.state[name][0]),('v',opt.state[name][1])]:
                fp32(t,name+' '+label)
                assert t.device==e.device
        for label,t in [('step',opt.step_counter),('beta1',opt.beta1_power),('beta2',opt.beta2_power),
                ('value_mean',model.critic.value_normalizer.running_mean),('value_m2',model.critic.value_normalizer.running_mean_sq),
                ('value_debias',model.critic.value_normalizer.debiasing_term),('grad norm actor',ag),('grad norm critic',cg)]:
            fp32(t,label)
            assert t.device==e.device
        if epoch==0:
            e.ir([*model.parameters(),*(t for ss in opt.state.values() for t in ss)],'adam-'+tag+'.mlir')
        e.sync()
        if epoch in (0,9):
            placement[str(epoch+1)]={k:dict(weight=str(p.device),gradient=str(p.grad.device),first_moment=str(opt.state[k][0].device),
               second_moment=str(opt.state[k][1].device),step=str(opt.step_counter.device),dtype=str(p.dtype),shape=list(p.shape)) for k,p in model.named_parameters()}
            torch.save(dict(params={k:cpu(p).clone() for k,p in model.named_parameters()},grads={k:cpu(p.grad).clone() for k,p in model.named_parameters()},state=opt.payload(),
                       action=cpu(fp32(model.mean(b['obs']),'action output')),value=cpu(fp32(model.value(b['obs']),'value output'))),ROOT/'data'/f'{tag}-epoch{epoch+1}.pt')
        row=dict(epoch=epoch+1,actor_loss=float(cpu(al)),critic_loss=float(cpu(cl)),actor_grad_norm=float(cpu(ag)),critic_grad_norm=float(cpu(cg)),step=float(cpu(opt.step_counter)))
        row["wall_seconds_with_diagnostics"]=time.monotonic()-epoch_started
        epoch_rows.append(row)
        print(tag,row,flush=True)
    state={k:cpu(p).clone() for k,p in model.named_parameters()}
    norm=model.critic.value_normalizer
    scalar_tensors={'step':opt.step_counter,'beta1_power':opt.beta1_power,'beta2_power':opt.beta2_power,'value_mean':norm.running_mean,'value_mean_square':norm.running_mean_sq,'debias':norm.debiasing_term}
    tensors={k:cpu(v).clone() for k,v in scalar_tensors.items()}
    torch.save(dict(parameters=state,adam=opt.payload(),scalars=tensors),ROOT/'data'/f'{tag}-resume.pt')
    changes={k:float((v-initial[k]).abs().max()) for k,v in state.items()}
    torch.save(state,ROOT/'data'/f'{tag}-trained.pt')
    out=dict(float32_assertions='all 10 epochs actor/critic loss, gradients, weights, Adam first/second moments, step+beta powers, ValueNorm, inputs except bool masks and clipping norms. Snapshot action/value verified.',device=str(e.device),batch_sha256=hashlib.sha256((ROOT/'data'/source).read_bytes()).hexdigest(),checkpoint_sha256=hashlib.sha256(WEIGHTS.read_bytes()).hexdigest(),
        parameters=sum(p.numel() for p in model.parameters()),scalar_state={k:dict(device=str(v.device),value=float(cpu(v))) for k,v in scalar_tensors.items()},initial=initial_hash,placement=placement,epochs=epoch_rows,
        final_changes=changes,all_parameters_finite=all(torch.isfinite(v).all().item() for v in state.values()),
        all_moments_finite=all(torch.isfinite(t).all().item() for s in opt.payload().values() for t in s.values()),counters=e.counters())
    if e.tx:
        from kernel_audit import audit
        audit(ROOT,tag)
    save(f'{tag}-training.json',out)

if __name__=='__main__':train(*sys.argv[1:])
