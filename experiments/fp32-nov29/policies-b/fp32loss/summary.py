"""Audit true FP32 residual-objective runs, with FP64-objective control on identical data and initialization."""
import argparse,hashlib,json,subprocess,zipfile
from pathlib import Path
import numpy as np
import torch
P=Path(__file__).resolve().parent
R=P.parent
A=R/'artifacts'
def load(p):return json.loads(p.read_text())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def flat(p):
    vals=torch.load(p,weights_only=True)
    assert all(x.dtype==torch.float32 and torch.isfinite(x).all() for x in vals.values())
    return torch.cat([vals[n].reshape(-1) for n in sorted(vals)])
def delta(a,b):
    assert a.dtype==b.dtype==torch.float32
    x=a-b
    return dict(exact_bytes=bool(torch.equal(a.view(torch.int32),b.view(torch.int32))),differing_elements=int((a.view(torch.int32)!=b.view(torch.int32)).sum()),total=a.numel(),mae=float(x.abs().mean(dtype=torch.float32)),max=float(x.abs().max()),l2=float(torch.linalg.vector_norm(x)))
def archive(p,files):
    with zipfile.ZipFile(p,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=4) as z:
        for f in sorted(set(files)):z.write(f,str(f.relative_to(R)))
def summary(name,partial):
    ref=load(A/f'{name}.json')
    raw=P/'results'/f'{name}_residual.json';r=load(raw)
    old={m:flat(R/'generated'/f'{name}_{m}.pt') for m in ['cpu','tt']};new={m:flat(P/'generated'/f'{name}_{m}.pt') for m in ['cpu','tt']}
    npu=load(P/name/'worker.json')
    assert npu['fallback']==[] and all(v['dot']==0 for v in npu['shapes'].values())
    for tr,t in r['training'].items():
        for v in t['before']+t['after']:assert v==float(np.float32(v)),repr(v)
        assert t['dtype']['source_target']=='float64' and all(y=='torch.float32' for k,y in t['dtype'].items() if k!='source_target')
    grads={}
    for i in (1,2):
        arm={tr:flat(P/'generated'/f'{name}_{tr}_gradient_step{i}.pt') for tr in ['cpu','tt']}
        grads[str(i)]={k:dict(l2=float(torch.linalg.vector_norm(v)),finite=bool(v.isfinite().all())) for k,v in arm.items()}
        grads[str(i)]['cpu_vs_npu']=delta(arm['cpu'],arm['tt'])
    checks=dict(trainable=new['cpu'].numel(),dtype='float32',all_finite=True,
        host_vs_initial=delta(new['cpu'],torch.zeros_like(new['cpu'])),npu_vs_initial=delta(new['tt'],torch.zeros_like(new['tt'])),
        trained_cpu_vs_trained_npu=delta(new['cpu'],new['tt']))
    oldvsnew={tr:delta(old[tr],new[tr]) for tr in ['cpu','tt']}
    vids=[]
    order=[('cpu','cpu'),('tt','tt'),('cpu','tt'),('tt','cpu')]
    for i,row in enumerate(r['rollouts']):
        assert (row['train'],row['eval'])==order[i] and row['initial_observation_sha256']==ref['rollouts'][i]['initial_sha256']
        v=P/'clips'/f'{name}-fp32loss-{i}.mp4'
        cap=load(v.with_suffix('.json'));assert cap['success']==row['success'] and cap['steps']==row['steps']
        s=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=width,height,nb_read_frames','-of','json',v]))['streams'][0]
        assert s['width']==s['height']==256 and int(s['nb_read_frames'])==cap['frames']
        vids.append(dict(train=row['train'],evaluate=row['eval'],success=row['success'],steps=row['steps'],calls=row['calls'],seconds=row['seconds'],initial_sha256=row['initial_observation_sha256'],clip=str(v.relative_to(R)),frames=cap['frames'],sha256=sha(v),bytes=v.stat().st_size))
    matched=P/'results'/f'{name}_loop_parity.json'
    if not partial:assert len(vids)==4 and matched.is_file()
    item=dict(model=name,variant='strict_fp32_residual_objective',scope=ref['scope'],chip=npu['chip'],npu_full_model=False,optimizer='Two matched SGD updates; host FP32 optimizer and bias gradient, selected FP32 SFPU forward and dW contractions',
        fp32_scope='LIBERO HDF5 target explicitly converted from FP64 to FP32 before subtraction; prediction/residual/square/mean/weight/gradient/SGD FP32. All final action parity errors also FP32. Frozen GGUF backbone hosted.',
        training_and_fixed_counters=r['counts'],objective_dtype=r['training']['tt']['dtype'],loss=r['training'],fixed_input_same_checkpoint=r['same_checkpoint_actions'],frozen_baseline_action_mae=r['mae6'],checkpoint_checks=checks,gradient_checks=grads,worker=npu,rollouts=vids,
        previous_mixed_objective=dict(artifact=name+'.json',before_after_weight_comparison=oldvsnew,previous_training_loss=ref['loss'],previous_rollouts=[dict(train=v['train'],evaluate=v['evaluate'],success=v['success'],steps=v['steps']) for v in ref['rollouts']]),
        pretrained=ref['pretrained'],weight_sha256={tr:sha(P/'generated'/f'{name}_{tr}.pt') for tr in ['cpu','tt']})
    if matched.exists():item['same_reduction_full_denoising_loop']=load(matched)
    out=A/f'{name}_fp32loss.json';out.write_text(json.dumps(item,indent=2,allow_nan=False)+'\n')
    print(name,oldvsnew,'episodes',[(v['train'],v['evaluate'],v['steps']) for v in vids],flush=True)
    if not partial:
        source=[P/s for s in ['summary.py','residual_policy.py','vector_backend.py','worker.py','fast_worker.py','sim.py','record.py','libero_client.py','run.sh','loop_parity.py','README.md']]+[R/'dependencies'/s for s in ['hook.h','ggml-port.patch','tt_backend.py','base_env.sh']]
        data=[raw,out,matched,P/name/'worker.log',P/name/'worker.json',P/'logs'/f'{name}.log',R/'provenance.json',*P.glob(f'generated/{name}_*.pt'),*(P/'clips').glob(f'{name}-fp32loss-*.json'),*(P/'logs').glob(f'{name}-*.sim')]
        archive(A/f'{name}_fp32loss_code.zip',source);archive(A/f'{name}_fp32loss_evidence.zip',data)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('name');parser.add_argument('--partial',action='store_true');a=parser.parse_args();summary(a.name,a.partial)
