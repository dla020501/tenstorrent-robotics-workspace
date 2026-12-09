"""Compare each device to the recorded OpenRL update and to the other device."""
import csv
import hashlib
import json
import math
from pathlib import Path
import argparse
import torch
from fixed_adam import comparison, GROUPS, MODES, KEYS


def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def clean(value):
    if isinstance(value,float):return value if math.isfinite(value) else None
    if isinstance(value,dict):return {k:clean(v) for k,v in value.items()}
    if isinstance(value,list):return [clean(v) for v in value]
    return value


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    a=parser.parse_args()
    root=Path(__file__).resolve().parent
    cpu,xla=[json.loads((root/b/'raw.json').read_text()) for b in ['cpu','xla']]
    assert cpu['source_sha256']==xla['source_sha256'] and cpu['actual_restored_gradient_roundtrip_sha256']==xla['actual_restored_gradient_roundtrip_sha256']
    assert cpu['initial_tensors_sha256']==xla['initial_tensors_sha256']
    data=torch.load(a.source/'input.pt',weights_only=True,map_location='cpu')
    gold=torch.load(a.source/'author_updates.pt',weights_only=True,map_location='cpu')
    states={d:torch.load(root/d/'states.pt',weights_only=True,map_location='cpu') for d in ['cpu','xla']}
    records=[];equivalence={};reset={};side=[]
    for g in GROUPS:
        for epoch in range(len(gold)):
            expected=gold[epoch][g]
            for mode in MODES:
                left=states['cpu'][mode][g][epoch];right=states['xla'][mode][g][epoch]
                for k in KEYS:
                    ref=expected[k] if k!='step' else torch.tensor(expected['steps'][0])
                    orig=data[g][k] if k!='step' else torch.tensor(data[g]['steps'][0])
                    x,y=left[k],right[k]
                    records.append(dict(network=g,mode=mode,epoch=epoch+1,field=k,
                        cpu_author=comparison(x,ref),xla_author=comparison(y,ref),xla_cpu=comparison(y,x),
                        author_movement_l2=float((ref-orig).double().norm())))
        base=[r for r in records if r['network']==g and r['mode']=='restored']
        equivalence[g]={}
        for k in KEYS:
            rs=[r for r in base if r['field']==k]
            r=rs[-1]
            equivalence[g][k]={'max_abs_across_epochs':{t:max(v[t]['max_abs'] for v in rs) for t in ['cpu_author','xla_author','xla_cpu']},
                'epoch10':r,'max_stock_CPU_author':max(v[k]['max_abs'] for v in cpu['stock_Adam_CPU_vs_author'][g])}
        reset[g]={}
        for mode in MODES:
            v=next(r for r in records if r['network']==g and r['mode']==mode and r['field']=='weights' and r['epoch']==10)
            reset[g][mode]={'cpu_versus_author_max':v['cpu_author']['max_abs'],'xla_versus_author_max':v['xla_author']['max_abs'],
                            'xla_versus_cpu_max':v['xla_cpu']['max_abs']}
    for path in sorted(a.source.glob('train_*.json')):
        j=json.loads(path.read_text())
        if not j.get('epochs') or 'net' not in j['epochs'][-1]:continue
        row={'file':path.name,'sha256':sha(path),'epochs':len(j['epochs']),'network':{}}
        for g in GROUPS:
            n=j['epochs'][-1]['net'][g]
            row['network'][g]={'epoch10_weight_L2_vs_author':n['deviation_from_author_cpu']['weights'],
                               'epoch10_postclip_grad_L2_vs_author':n['gradient_vs_author_cpu_l2'],
                               'finite_final_weights':n['finite']['weights']}
        side.append(clean(row))
    report=dict(scope='MAPush upper policy and critic Adam intervention. One recorded 256-transition PPO batch reused for ten epochs. The 20 exact post-clip author gradient tensors and released Adam state are supplied directly; this intervention does not calculate PPO gradients or execute a simulator.',
        sample_sha256=cpu['sample_sha256'],inputs=cpu['source_sha256'],preparation_script='prepare_reference.py',params={g:int(data[g]['weights'].numel()) for g in GROUPS},
        adam=cpu['options'],initial_step={g:data[g]['steps'][0] for g in GROUPS},final_step=10000,
        restored_equivalence=equivalence,zero_moment_ablation_final_weights=reset,
        modes={'restored':'Released iteration-9990 moments and iteration-9990 counters.',
               'zero_moments_keep_step':'Zero moments but retain released step 9990. Counter-isolation diagnostic.',
               'fresh':'Zero moments and reset step to 0. Same weights, gradients, learning rate and actual eps=1e-5.'},
        full_PPO_separate=side,cpu_reference='Stock torch.optim.Adam with original parameter shapes and restored state independently matched the saved per-epoch author tensors.',
        device={'torch':xla['stats']['torch'],'type':xla['stats']['device_type'],'runtime':xla['stats']['runtime'],'physical_pcie_device':9,
                'precision':xla['stats']['options'],'gradient_moment_weight_and_step_dtype':'float32','aten_cpu_fallback':xla['stats']['cpu_fallback'],
                'gradients_roundtrip_sha_match_count':sum(len(v) for v in xla['actual_restored_gradient_roundtrip_sha256'].values()),
                'host_work':['load recorded gradient and initial weights','serialize outputs, roundtrip checksum and numerical comparisons']},
        records=records)
    (root/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    with (root/'epochs.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['network','mode','epoch','field','CPU-author_max','XLA-author_max','XLA-CPU_max','CPU-author_L2','XLA-author_L2','XLA-CPU_L2','author_movement_L2'])
        for r in records:
            w.writerow([r[k] for k in ['network','mode','epoch','field']]+[r[k][v] for v in ['max_abs','l2'] for k in ['cpu_author','xla_author','xla_cpu']]+[r['author_movement_l2']])
    for g in GROUPS:
        print(g)
        for k,v in equivalence[g].items():
            print(k,v['max_abs_across_epochs'],v['epoch10']['xla_author']['l2'])
        print('zero',reset[g])
    print('device',report['device'])

if __name__=='__main__':main()
