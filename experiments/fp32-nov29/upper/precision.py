"""Inspect output dtype, FP32 low bits, fixed-input errors and matched single-loss values."""
from pathlib import Path
import hashlib,json
import numpy as np
import torch,torch_xla
import torch.nn.functional as F
import torch_xla.core.xla_model as xm
import torch_xla.debug.metrics as met
from train_vector import unflatten,normalize_returns,objectives
from vector_ops import network,vmm,pair_sum,Norm
ROOT=Path(__file__).resolve().parent

def fmetrics(x,y):
    assert x.dtype==y.dtype==torch.float32
    a=x.flatten();b=y.flatten()
    delta=a-b
    ca=a-a.mean(dtype=torch.float32);cb=b-b.mean(dtype=torch.float32)
    den=(ca.square().sum(dtype=torch.float32)*cb.square().sum(dtype=torch.float32)).sqrt()
    return dict(mae=delta.abs().mean(dtype=torch.float32).item(),max_abs=delta.abs().max().item(),
                rmse=delta.square().mean(dtype=torch.float32).sqrt().item(),pcc=((ca*cb).sum(dtype=torch.float32)/den).item(),
                count=a.numel(),exact_elements=(a==b).sum().item(),finite=bool(x.isfinite().all() and y.isfinite().all()))

def native(x,p):
    z=F.layer_norm(F.linear(x,p[0],p[1]).relu(),(64,),p[2],p[3],1e-5)
    z=F.layer_norm(F.linear(z,p[4],p[5]),(64,),p[6],p[7],1e-5)
    return F.linear(z,p[8],p[9])

def native_dot_control(x,p):
    z=Norm.apply(F.linear(x,p[0],p[1]).relu(),p[2],p[3])
    z=Norm.apply(F.linear(z,p[4],p[5]),p[6],p[7])
    return F.linear(z,p[8],p[9])

def moved(values,d):
    return [v.to(d) for v in values]

def main():
    torch.set_num_threads(1)
    torch_xla.set_custom_compile_options({'optimization_level':'0','math_fidelity':'hifi4','fp32_dest_acc_en':'true'})
    d=torch_xla.device()
    assert torch_xla.runtime.device_type()=='TT'
    b=torch.load(ROOT/'input.pt',weights_only=True)
    x=torch.from_numpy(np.load(ROOT/'native_upper/fixed_observations.npz')['obs'])
    report={'fixed_inputs':len(x),'fixed_inputs_sha256':hashlib.sha256(x.numpy().tobytes()).hexdigest(),'weights':{},'eval_metrics_dtype':'torch.float32'}
    # Runtime tensor data cross the device boundary, avoiding all-constant expressions.
    k=64
    q=torch.zeros(4,k,dtype=torch.float32);q[:,0]=1+torch.tensor([2**-13,2**-16,2**-20,2**-22],dtype=torch.float32)
    mat=torch.eye(k,dtype=torch.float32)
    mat[0,0]=1+2**-20
    qd=q.to(d);md=mat.to(d)
    strict=vmm(qd,md).cpu()[:,0]
    native_dot=(qd@md).cpu()[:,0]
    ref=(q@mat)[:,0]
    xx=torch.zeros(4,64);xx[:,0]=1.;xx[:,1]=q[:,0]-1.
    sr=pair_sum(xx.to(d),1).cpu()
    low=dict(input_first=q[:,0].tolist(),expected=ref.tolist(),vector=strict.tolist(),native_dot=native_dot.tolist(),
             vector_matches=bool(torch.equal(strict,ref)),native_dot_matches=bool(torch.equal(native_dot,ref)),
             reduction=sr.tolist(),reduction_matches=bool(torch.equal(sr,q[:,0])))
    assert low['vector_matches'] and low['reduction_matches']
    report['low_bits']=low
    met.clear_all()
    for tag in ['released','resident_cpu_vector','resident_xla_vector']:
        inp={k:unflatten(b[k]['weights'],b[k]['shapes']) for k in ('policy','critic')}
        if tag!='released':
            ck=torch.load(ROOT/f'native_upper/{tag}.pt',weights_only=True)
            inp={k:[ck[k][n] for n in b[k]['names']] for k in inp}
        np_=moved(inp['policy'],d)
        refs=[];cpuv=[];outs=[];dot_cpu=[];dot_npu=[]
        for xb in x.split(4):
            refs.append(native(xb,inp['policy']))
            cpuv.append(network(xb,inp['policy']))
            y=network(xb.to(d),np_)
            outs.append(y.cpu())
            dot_cpu.append(native_dot_control(xb,inp['policy']))
            dot_npu.append(native_dot_control(xb.to(d),np_).cpu())
        ref=torch.cat(refs);cpu=torch.cat(cpuv);npu=torch.cat(outs)
        np.savez_compressed(ROOT/f'fixed_{tag}.npz',native_cpu=ref.numpy(),vector_cpu=cpu.numpy(),vector_npu=npu.numpy(),native_dot_cpu=torch.cat(dot_cpu).numpy(),native_dot_npu=torch.cat(dot_npu).numpy())
        loss_arms={}
        for name,dev in [('cpu','cpu'),('npu',d)]:
            inp6=moved([b[k] for k in ['obs','actions','oldlog','advantages','vprev','returns']],dev)
            norm=moved([b['norm'][k] for k in ('running_mean','running_mean_sq','debiasing_term')],dev)
            target,_=normalize_returns(inp6[-1],norm,b['norm_beta'],b['norm_epsilon'])
            al,cl,scores=objectives(*inp6[:-1],target,*[moved(inp[k],dev) for k in ('policy','critic')],b['coef'])
            # A device stack of six rank-zero values previously rounded its outputs.
            # Read each rank-zero tensor independently, then stack and subtract in host FP32.
            if name=='npu':torch_xla.sync(wait=True)
            diagnostic=torch.stack([v.detach().cpu() for v in (al,cl,*scores)])
            assert diagnostic.dtype==torch.float32
            loss_arms[name]=diagnostic
        losses={k:v.tolist() for k,v in loss_arms.items()}
        losses['abs_difference']=(loss_arms['cpu']-loss_arms['npu']).abs().tolist()
        meters=((cpu*.5).clamp(-1,1)-(npu*.5).clamp(-1,1))*torch.tensor([7.,5.5],dtype=torch.float32)
        sep=meters.square().sum(-1,dtype=torch.float32).sqrt()
        report['weights'][tag]=dict(native_cpu_vs_vector_npu=fmetrics(ref,npu),vector_cpu_vs_vector_npu=fmetrics(cpu,npu),
            native_cpu_vs_vector_cpu=fmetrics(ref,cpu),native_dot_same_norm_cpu_vs_npu=fmetrics(torch.cat(dot_cpu),torch.cat(dot_npu)),subgoal_mean_m=sep.mean(dtype=torch.float32).item(),subgoal_max_m=sep.max().item(),
            matched_frozen_loss=losses)
    report['diagnostic_loss_order']=['actor_with_entropy','weighted_critic','actor','critic','entropy','ratio_mean']
    counters={k:met.counter_value(k) for k in met.counter_names()}
    report['aten_fallback']={k:v for k,v in counters.items() if k.startswith('aten::') and v}
    (ROOT/'precision.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(report['low_bits']),[(k,v['vector_cpu_vs_vector_npu']['mae']) for k,v in report['weights'].items()])
if __name__=='__main__':main()
