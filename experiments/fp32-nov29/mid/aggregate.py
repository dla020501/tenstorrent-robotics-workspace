"""Rebuild all FP32 parity metrics from fresh strict snapshots and matched native first episodes."""
import csv,re,sys,json,hashlib,zipfile
from pathlib import Path
from collections import Counter
import numpy as np,torch
from precision_contract import metric
root=Path(__file__).resolve().parent
def load(f):return json.loads((root/f).read_text())
def write(name,x):(root/name).write_text(json.dumps(x,indent=2,allow_nan=False))
def sha(p):
    with Path(p).open('rb') as fd:return hashlib.file_digest(fd,'sha256').hexdigest()
def stats(a,b):return {k:metric(torch.cat([v.flatten() for v in aa]),torch.cat([v.flatten() for v in bb])) for k,(aa,bb) in {
    'weights':(a['params'].values(),b['params'].values()),'gradient':(a['grads'].values(),b['grads'].values()),
    'm':([p['exp_avg'] for p in a['state'].values()],[p['exp_avg'] for p in b['state'].values()]),
    'v':([p['exp_avg_sq'] for p in a['state'].values()],[p['exp_avg_sq'] for p in b['state'].values()]),
    'actions':([a['action']],[b['action']]),'value':([a['value']],[b['value']])}.items()}
def pair(a,b):
    assert len(a)==len(b) and all(x['initial_sha256']==y['initial_sha256'] for x,y in zip(a,b))
    c=Counter((x['success'],y['success']) for x,y in zip(a,b))
    return dict(n=len(a),matching_initial_hashes=len(a),cpu_only=c[1,0],xla_only=c[0,1],both_success=c[1,1],both_failed=c[0,0])
def main():
    a,b=[load('strict-'+d+'-training.json') for d in ('cpu','xla')]
    assert a['initial']==b['initial'] and a['batch_sha256']==b['batch_sha256'] and not b['counters']['fallback_ops'] and not b['counters']['aten']
    hlos={}
    for part in ('loss','backward','clip','adam'):
        path=root/'logs'/f'{part}-strict-xla.mlir';src=path.read_text()
        forbidden=re.findall(r'tensor<[^>]*(?:bf16|f16|f64)>|stablehlo\.dot(?:_general)?\b',src)
        assert not forbidden
        hlos[part]=dict(ops=dict(Counter(re.findall(r'stablehlo\.(\w+)',src))),non_f32_floating_tensors=0,hlo_sha256=sha(path))
    comparisons={}
    for n in (1,10):
        snapshots=[torch.load(root/'data'/f'strict-{d}-epoch{n}.pt',weights_only=True) for d in ('cpu','xla')]
        comparisons[str(n)]=stats(*snapshots)
    # A generic floating cast in the caller's first implementation was eliminated before release.
    pilot={p:len(re.findall(r'stablehlo.compare[^\n]*f64',(root/'diagnostic'/f'{p}-xla.mlir').read_text())) for p in ('loss','backward','adam') if (root/'diagnostic'/f'{p}-xla.mlir').is_file()}
    write('precision.json',dict(epochs=[a['epochs'],b['epochs']],parameter_count=a['parameters'],parameter_tensors=len(a['initial']),comparison=comparisons,hlo=hlos,pilot_f64_compares=pilot,
        corrected_vs_pilot=load('strict-ready.json'),fallback=b['counters']['fallback_ops'],aten=b['counters']['aten'],placement=b['placement']['10'],observed_runtime='logs/kernels-strict-xla/descriptor-index.json'))
    public_done=(root/'eval-original-xla.json').is_file() and (root/'author_runs/author-original-trained-xla-seed0-parity.json').is_file()
    trainers=('cpu','xla','original') if public_done else ('cpu','xla')
    allrows=[];groups={};arms=[];pairs=[];ledger={}
    for suite in (16,300):
        for train in trainers:
            for dev in ('cpu','xla'):
                tag='strict-'+train if train!='original' and dev=='cpu' else train
                path=f'eval-{tag}-{dev}.json' if suite==16 else f'author_runs/author-{tag}-trained-{dev}-seed0.json'
                v=load(path);rows=v.get('episodes',v.get('rows'))
                assert len(rows)==suite
                if suite==300:
                    ll=(root/path).with_suffix('.log').read_text()
                    success_rate=np.float32(re.findall(r'success rate:\s*([\d.]+)',ll)[-1])
                    assert np.abs(success_rate-np.float32(sum(r['success'] for r in rows))/np.float32(300))<np.float32(1e-6)
                groups[(suite,train,dev)]=rows
                reasons=Counter()
                for x in rows:
                    rs=x.get('reason') or ('goal' if x['success'] else '+'.join(k for k,z in x['flags'].items() if z))
                    reasons[rs]+=1
                    allrows.append(dict(n=suite,train=train,eval=dev,seed=x.get('seed',0),env=x['env_index'],success=int(x['success']),steps=x['steps'],reason=rs,initial_sha256=x['initial_sha256'],final_box_goal_distance_m=x['distance_m'],trajectory=x.get('trajectory','')))
                arms.append(dict(suite=suite,train=train,eval=dev,n=len(rows),success=sum(r['success'] for r in rows),termination=dict(reasons),source=path))
            pairs.append(dict(suite=suite,train=train,**pair(groups[suite,train,'cpu'],groups[suite,train,'xla'])))
        starts=[x['initial_sha256'] for x in groups[suite,'cpu','cpu']]
        assert all([x['initial_sha256'] for x in rows]==starts for (sz,t,e),rows in groups.items() if sz==suite)
    for train in trainers:
        k=f'author_runs/author-{train}-trained-xla-seed0'
        led=load(k+'-parity.json');sums=np.zeros(2,np.float32);n=0
        with (root/(k+'-ledger.csv')).open() as stream:
            for row in csv.DictReader(stream):
                n+=int(row['components'])
                sums+=np.array([row['raw_sum_fp32'],row['command_sum_fp32']],np.float32)
        assert sums.view(np.uint32).tolist()==led['sum_float32_uint32_bits'] and n==led['action_components']
        ledger[train]={n:v for n,v in led.items() if n!='counters'}
    fixed=load('strict-fixed-inputs.json')
    assert not fixed['counters']['fallback_ops'] and not fixed['counters']['aten']
    with (root/'episodes.csv').open('w') as fp:
        w=csv.DictWriter(fp,fieldnames=list(allrows[0]));w.writeheader();w.writerows(allrows)
    with (root/'training.csv').open('w') as fp:
        w=csv.writer(fp);w.writerow(['epoch','device','actor_loss','critic_loss','actor_clip_norm','critic_clip_norm'])
        for tag,t in (('cpu',a),('xla',b)):
            w.writerows([r['epoch'],tag,r['actor_loss'],r['critic_loss'],r['actor_grad_norm'],r['critic_grad_norm']] for r in t['epochs'])
    out=dict(model='MAPush cuboid middle policy',checkpoint=a['checkpoint_sha256'],batch=a['batch_sha256'],experiment='2026-11-29; FP32 policy and fresh CPU/TT 10-step resident Adam continuation; 1600 real PhysX robot observations; official Py3.8 CPU PhysX, frozen walking controller CPU, one Blackhole logical 17 / node 25, PJRT 1.4.0, HiFi4 / FP32 destination.',float_contract='FP32 tensor checks each epoch, every floating tensor in loss/backward/clip/Adam pre-lowering StableHLO f32. Actual compiled kernel registry plus 23-bit numeric probes. CPU and device math are not guaranteed universally IEEE-identical. FP32 PyTorch and NumPy accumulators in error scoring; counts are integers. CPU PhysX engine internal arithmetic not audited.',controlled=dict(parameter_tensors=len(a['initial']),initial_parameter_hashes_identical=True,optimizer='resident SGD-free Adam with m, v, beta powers, clipping, ValueNorm; 10 epochs',final=comparisons['10'],fallback=[],hlo=hlos,pilot_f64_compares=pilot),
    low_bits=dict(native_exact=fixed['low_bits']['native_exact'],vector_exact=fixed['low_bits']['vector_exact'],samples=fixed['low_bits']['n']),fixed=fixed['weights'],public_ablation=fixed['public_forward_ablation'],rollout_arms=arms,paired=pairs,author300_stepwise=ledger,protocol='16 distinct initial states seed410–413 x 4. 300 parallel author calculator seed0, 300 first episodes. env auto-reset observations included in stepwise error ledger only. Success = cuboid centre/target xy <1m before first termination.',public_baseline_new=public_done,assets={'details':'precision.json','by_episode':'episodes.csv','by_epoch':'training.csv','lowbit_data':'strict-fixed-inputs.json'},media=load('media/index.json') if (root/'media/index.json').is_file() else None)
    write('results.json',out)
if __name__=='__main__':main()
