"""Replay the original OpenRL gradients after clipping for MAPush's upper policy and critic."""
import argparse
import hashlib
import json
from pathlib import Path

import torch


KEYS = ('weights', 'first', 'second', 'step')
GROUPS = ('policy', 'critic')
MODES = ('restored', 'zero_moments_keep_step', 'fresh')


def digest(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def comparison(a, b):
    x = a.detach().double()
    y = b.detach().double()
    delta = x-y
    return {'max_abs': float(delta.abs().max()), 'rmse': float(delta.square().mean().sqrt()),
            'l2': float(delta.norm()), 'reference_l2': float(y.norm()), 'bitwise_equal': torch.equal(a,b)}


def apply_adam(weights, first, second, step, clipped_gradient, options):
    # Preserve the parent full-PPO port's functional FP32 arithmetic. The inputs
    # here already passed the author's global clip. Clipping a second time would
    # change the intervention.
    b1,b2 = options['betas']
    first = first+(clipped_gradient-first)*(1-b1)
    second = second*b2+clipped_gradient.square()*(1-b2)
    step = step+1.
    correct1 = 1.-torch.pow(b1,step)
    correct2 = 1.-torch.pow(b2,step)
    denominator = second.sqrt()/correct2.sqrt()+options['eps']
    weights = weights-(options['lr']/correct1)*first/denominator
    return weights,first,second,step


def initial(snapshot, mode):
    assert len(set(snapshot['steps'])) == 1
    state = [snapshot['weights'].clone(),snapshot['first'].clone(),snapshot['second'].clone(),
             torch.tensor(snapshot['steps'][0], dtype=torch.float32)]
    if mode in ('fresh', 'zero_moments_keep_step'):
        state[1].zero_();state[2].zero_()
    if mode=='fresh':state[3].zero_()
    return state


def stock_update_control(data, gold):
    # Retain the upstream parameter boundaries and complete first and second
    # moments. One optimizer per network exactly as in the upstream algorithm.
    controls={}
    for group in GROUPS:
        s=data[group]
        counts=[shape.numel() for shape in s['shapes']]
        parameters=[torch.nn.Parameter(v.clone().reshape(shape)) for v,shape in zip(s['weights'].split(counts),s['shapes'])]
        opt=torch.optim.Adam(parameters, **s['adam'], foreach=False, fused=False)
        for i,(p,first,second) in enumerate(zip(parameters,s['first'].split(counts),s['second'].split(counts))):
            opt.state[p]={'step':torch.tensor(s['steps'][i],dtype=torch.float32),
                          'exp_avg':first.clone().reshape_as(p),'exp_avg_sq':second.clone().reshape_as(p)}
        rows=[]
        for ref in gold:
            for p,g in zip(parameters,ref[group]['grads'].split(counts)):p.grad=g.reshape_as(p).clone()
            opt.step()
            result={'weights':torch.cat([p.detach().flatten() for p in parameters]),
                    'first':torch.cat([opt.state[p]['exp_avg'].flatten() for p in parameters]),
                    'second':torch.cat([opt.state[p]['exp_avg_sq'].flatten() for p in parameters]),
                    'step':torch.stack([opt.state[p]['step'] for p in parameters])}
            rows.append({k:comparison(v,torch.tensor(ref[group]['steps']) if k=='step' else ref[group][k]) for k,v in result.items()})
        controls[group]=rows
    return controls


def main():
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument('backend',choices=['cpu','xla'])
    arg.add_argument('--source',type=Path,required=True)
    arg.add_argument('--output',type=Path,required=True)
    args=arg.parse_args()
    torch.set_num_threads(1)
    data=torch.load(args.source/'input.pt',weights_only=True,map_location='cpu')
    gold=torch.load(args.source/'author_updates.pt',weights_only=True,map_location='cpu')
    source={n:hashlib.sha256((args.source/n).read_bytes()).hexdigest() for n in ('input.pt','author_updates.pt','prepare_reference.py','resident_ppo.py')}
    device=torch.device('cpu')
    if args.backend=='xla':
        import torch_xla
        import torch_xla.core.xla_model as xm
        import torch_xla.debug.metrics as met
        torch_xla.set_custom_compile_options({'optimization_level':'0','math_fidelity':'hifi4','fp32_dest_acc_en':'true'})
        device=torch_xla.device()
        assert torch_xla.runtime.device_type()=='TT'
        met.clear_all()
    args.output.mkdir(exist_ok=True,parents=True)
    rows=[]; snapshots={mode:{k:[] for k in GROUPS} for mode in MODES}
    roundtrip={}; options={}; initial_sha={}
    for grp in GROUPS:
        sample=data[grp]
        assert sample['adam']['weight_decay']==0 and not sample['adam']['amsgrad']
        options[grp]=sample['adam']
        initial_sha[grp]={k:digest(t) for k,t in zip(KEYS,initial(sample,'restored'))}
        roundtrip[grp]=[]
        for mode in MODES:
            start=initial(sample,mode)
            state=[x.to(device) for x in start]
            assert all(v.dtype==torch.float32 and digest(v)==digest(base) for v,base in zip(state,start))
            for epoch,item in enumerate(gold,1):
                ref=item[grp]
                gradient=ref['grads'].to(device)
                # The hash of the materialized XLA tensor also detects host-to-device casting.
                if mode=='restored':
                    copied=digest(gradient)
                    assert copied==digest(ref['grads'])
                    roundtrip[grp].append(copied)
                state=apply_adam(*state,gradient,sample['adam'])
                if args.backend=='xla':
                    if epoch==1 and mode=='restored' and grp=='policy':
                        (args.output/'adam.stablehlo.mlir').write_text(xm.get_stablehlo(list(state)))
                    torch_xla.sync(wait=True)
                assert all(x.device==device and x.dtype==torch.float32 for x in state)
                cpu=[x.detach().cpu().clone() for x in state]
                assert all(torch.isfinite(x).all() for x in cpu)
                author=[ref['weights'],ref['first'],ref['second'],torch.tensor(ref['steps'][0],dtype=torch.float32)]
                assert len(set(ref['steps']))==1
                rows.append({'group':grp,'mode':mode,'epoch':epoch,'step':float(cpu[-1]),
                             'device':str(state[0].device),'dtype':str(state[0].dtype),
                             'author':{k:comparison(x,y) for k,x,y in zip(KEYS,cpu,author)}})
                snapshots[mode][grp].append(dict(zip(KEYS,cpu)))
    torch.save(snapshots,args.output/'states.pt')
    stats={'runtime':str(device),'torch':str(torch.__version__)}
    if args.backend=='xla':
        counts={k:met.counter_value(k) for k in met.counter_names()}
        fallback={k:v for k,v in counts.items() if k.startswith('aten::') and v}
        stats.update(device_type=torch_xla.runtime.device_type(),cpu_fallback=fallback,counters=counts,options={'optimization_level':'0','math_fidelity':'hifi4','fp32_dest_acc_en':True})
        (args.output/'metrics.txt').write_text(met.metrics_report())
        assert not fallback,fallback
    report={'experiment':'Fixed, real post-clip author gradients; no forward, backward, re-clipping or rollout here.',
            'backend':args.backend,'source_sha256':source,'sample_sha256':data['sample_sha256'],'options':options,
            'initial_tensors_sha256':initial_sha,'actual_restored_gradient_roundtrip_sha256':roundtrip,
            'epochs':len(gold),'rows':rows,'stats':stats}
    if args.backend=='cpu':
        report['stock_Adam_CPU_vs_author']=stock_update_control(data,gold)
    (args.output/'raw.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
