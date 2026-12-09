"""MAPush PPO and functional Adam on one device. CPU is used for input/diagnostic I/O."""
from pathlib import Path
import argparse
import json
import math
import torch
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parent
def host(x):
    return x.detach().cpu().clone()

def normalize(x,w,b,primitive):
    if not primitive:
        return F.layer_norm(x,(64,),w,b,1e-5)
    centered=x-x.mean(-1,keepdim=True)
    return centered*(centered.square().mean(-1,keepdim=True)+1e-5).rsqrt()*w+b

def linear_net(obs,p,primitive):
    h=F.linear(obs,p[0],p[1]).relu()
    h=normalize(h,p[2],p[3],primitive)
    h=F.linear(h,p[4],p[5])
    h=normalize(h,p[6],p[7],primitive)
    return F.linear(h,p[8],p[9])

def normalize_returns(returns,normalizer,beta,eps):
    m,q,n=normalizer
    a=1-beta
    m=m*beta+returns.mean(0)*a
    q=q*beta+returns.square().mean(0)*a
    n=n*beta+a
    mean=m/n.clamp(min=eps)
    var=(q/n.clamp(min=eps)-mean.square()).clamp(min=.01)
    return (returns-mean)/var.sqrt(),(m,q,n)

def objectives(obs,actions,oldlog,adv,vold,target,actor,critic,coeff,primitive):
    mean=linear_net(obs,actor,primitive)
    logstd=actor[10].reshape(1,2)
    std=logstd.exp()
    lp=-(actions-mean).square()/(2*std.square())-std.log()-.5*math.log(2*math.pi)
    ratio=(lp-oldlog).exp()
    c=coeff['clip_param']
    pi=-torch.minimum(ratio*adv,ratio.clamp(1-c,1+c)*adv).sum(dim=1).mean()
    ent=(std.log()+.5*(1+math.log(2*math.pi))).sum()
    value=linear_net(obs,critic,primitive)
    clipped=vold+(value-vold).clamp(-c,c)
    err=target-value
    errc=target-clipped
    d=coeff['huber_delta']
    vl=torch.maximum(torch.where(err.abs()<=d,err.square()*.5,d*(err.abs()-.5*d)),
                     torch.where(errc.abs()<=d,errc.square()*.5,d*(errc.abs()-.5*d))).mean()
    return pi-ent*coeff['entropy_coef'],vl*coeff['value_loss_coef'],(pi,vl,ent,ratio.mean())

def unflatten(flat,shapes):
    return [v.reshape(shape) for v,shape in zip(flat.split([math.prod(s) for s in shapes]),shapes)]

def update(parameters,grad,m,v,step,config,limit):
    beta1,beta2=config['betas']
    gradnorm=grad.square().sum().sqrt()
    clipped=grad*(limit/(gradnorm+1.e-6)).clamp(max=1.)
    m=m+(clipped-m)*(1-beta1)
    v=v*beta2+clipped.square()*(1-beta2)
    step=step+1.
    correction1=1.-torch.pow(beta1,step)
    correction2=1.-torch.pow(beta2,step)
    denom=v.sqrt()/correction2.sqrt()+config['eps']
    w=parameters-(config['lr']/correction1)*m/denom
    return w.detach(),m.detach(),v.detach(),step.detach(),clipped.detach(),gradnorm.detach()

def main():
    p=argparse.ArgumentParser()
    p.add_argument('backend',choices=['cpu','xla'])
    p.add_argument('--primitive',action='store_true')
    a=p.parse_args()
    label=a.backend+('_primitive' if a.primitive else '')
    torch.set_num_threads(1)
    d=torch.device('cpu')
    stats={}
    if a.backend=='xla':
        import torch_xla
        import torch_xla.core.xla_model as xm
        import torch_xla.debug.metrics as met
        torch_xla.set_custom_compile_options({'optimization_level':'0','math_fidelity':'hifi4','fp32_dest_acc_en':'true'})
        d=torch_xla.device()
        assert torch_xla.runtime.device_type()=='TT'
        met.clear_all()
    b=torch.load(ROOT/'input.pt',weights_only=True)
    inputs=[b[k].to(d) for k in ['obs','actions','oldlog','advantages','vprev']]
    returns=b['returns'].to(d)
    norm=tuple(b['norm'][k].to(d) for k in ('running_mean','running_mean_sq','debiasing_term'))
    keys=['policy','critic']
    state={}
    records=[]
    gold=torch.load(ROOT/'author_updates.pt',weights_only=True)
    for k in keys:
        s=b[k]
        assert s['adam']['weight_decay']==0 and not s['adam']['amsgrad'] and len(set(s['steps']))==1
        state[k]=[s[q].to(d) for q in ('weights','first','second')]+[torch.tensor(s['steps'][0],device=d)]
    for epoch in range(10):
        params={}
        for k in keys:
            state[k][0]=state[k][0].detach().requires_grad_()
            params[k]=unflatten(state[k][0],b[k]['shapes'])
        target,norm=normalize_returns(returns,norm,b['norm_beta'],b['norm_epsilon'])
        al,cl,values=objectives(*inputs,target,params['policy'],params['critic'],b['coef'],a.primitive)
        if epoch==0:
            print('forward constructed',flush=True)
        grads=torch.autograd.grad(al+cl,[state[k][0] for k in keys])
        if epoch==0:print('gradients constructed',flush=True)
        diagnostics={}
        for k,g in zip(keys,grads):
            result=update(state[k][0],g,*state[k][1:],b[k]['adam'],b['coef']['max_grad_norm'])
            state[k]=list(result[:4])
            diagnostics[k]=(g.detach(),result[4],result[5])
        if a.backend=='xla':
            if epoch==0:
                hlo=xm.get_stablehlo([*state['policy'][:3],*state['critic'][:3]])
                (ROOT/('primitive_update.stablehlo.mlir' if a.primitive else 'full_update.stablehlo.mlir')).write_text(hlo)
                print('complete graph exported',len(hlo),'bytes',flush=True)
            torch_xla.sync(wait=True)
        row={'epoch':epoch+1,'loss':[float(host(v)) for v in values],'net':{}}
        for k in keys:
            w,m,v,t=state[k];raw,clipped,size=diagnostics[k]
            named={'weights':w,'first':m,'second':v,'step':t,'raw_grad':raw,'clipped_grad':clipped}
            cpu={j:host(x) for j,x in named.items()}
            row['net'][k]=dict(devices={j:str(x.device) for j,x in named.items()},finite={j:bool(torch.isfinite(x).all()) for j,x in cpu.items()},
                preclip_l2=float(host(size)),step=float(cpu['step']),
                delta_from_author_start={j:float((cpu[j]-b[k][j]).norm()) for j in ('weights','first','second')},
                deviation_from_author_cpu={j:float((cpu[j]-gold[epoch][k][j]).norm()) for j in ('weights','first','second')},
                gradient_vs_author_cpu_l2=float((cpu['clipped_grad']-gold[epoch][k]['grads']).norm()))
            if epoch in [0,9]:
                torch.save(cpu,ROOT/f'{label}_{k}_epoch{epoch+1}.pt')
        records.append(row)
        print('epoch',epoch+1,row['loss'],[n['step'] for n in row['net'].values()],flush=True)
    ck={}
    for k in keys:
        ck[k]=dict(zip(b[k]['names'],unflatten(host(state[k][0]),b[k]['shapes'])))
    torch.save(ck,ROOT/'native_upper'/f'resident_{label}.pt')
    if a.backend=='xla':
        counts={n:met.counter_value(n) for n in met.counter_names()}
        stats=dict(counters=counts,aten_cpu_fallback={n:v for n,v in counts.items() if n.startswith('aten::') and v},torch_version=torch.__version__,device_type=torch_xla.runtime.device_type())
        (ROOT/f'{label}_metrics.txt').write_text(met.metrics_report())
    (ROOT/f'train_{label}.json').write_text(json.dumps(dict(backend=a.backend,sample_sha256=b['sample_sha256'],epochs=records,stats=stats),indent=2)+'\n')

if __name__=='__main__':main()
