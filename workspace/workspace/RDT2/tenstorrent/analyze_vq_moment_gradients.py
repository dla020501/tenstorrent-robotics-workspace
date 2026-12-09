"""CPU-only diagnostic: infer first native VJPs from checked AdamW moments.

At the first update, zero initial moments make exp_avg proportional to the
clipped gradient. The common positive scale is removed with the native raw
gradient norm independently recorded by its CPU update oracle. This is
diagnostic evidence, not a direct all-model VJP or raw-input-gradient pass.
"""
import hashlib
import json
import pickle
from pathlib import Path
from tenstorrent.offline_devices import deny_npu_access

deny_npu_access()

import torch


def main():
    torch.set_num_threads(4)
    assets=Path('/data/s2/minseok/rdt2-assets/evidence')
    native=assets/'vq_fp32_vision_shard_training_device'
    parent=json.loads((native/'result.json').read_text())
    assert len(parent['optimizer_oracles'])>=1 and parent['optimizer_oracles'][0]['checked_updates']==729
    assert parent['steps'][0]['learning_rate']==0.0 and parent['steps'][0]['keys']==['717814','716471']
    path=native/'step1.durable.checkpoint.tmp'
    if not path.exists():path=native/'step1.durable.checkpoint'
    cpu=torch.load(assets/'vq_global_mixed_reference/evidence.pt',weights_only=True,mmap=True,map_location='cpu')
    root=assets/'vq_moment_gradient_audit';root.mkdir(exist_ok=True)
    report={'audit_completed':False,'npu_executions':0,'scope':__doc__,'direct_vjp_gate_qualified':False,
        'original_cpu_gradient_gates_waived':False,'parameter_errors':{},'checkpoint':str(path),
        'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    result=root/'result.json';result.write_text(json.dumps(report,indent=2))
    moment_squared=0.0
    with path.open('rb') as stream:
        info=pickle.load(stream)
        assert info['scalars']['steps']==1 and info['header']['completed_steps']==1
        assert info['header']['data']['consumed']==2 and len(info['names'])==729
        assert set(info['names'])==set(cpu['gradients'])
        assert path.stat().st_size==parent['checkpoint_bytes']
        for name in info['names']:
            pickle.load(stream);pickle.load(stream)
            first=pickle.load(stream);pickle.load(stream)
            assert first.dtype==torch.float32 and torch.isfinite(first).all(),name
            moment_squared+=float(first.double().square().sum())
            del first
        assert stream.read(1)==b''
        scale=parent['optimizer_oracles'][0]['gradient_norm_fp64']/moment_squared**0.5
        report.update(moment_norm_fp64=moment_squared**0.5,reconstruction_scale=scale,
            native_raw_gradient_norm_fp64=parent['optimizer_oracles'][0]['gradient_norm_fp64'],
            stage='comparing inferred directions against independent CPU model')
        result.write_text(json.dumps(report,indent=2))
        stream.seek(0);assert pickle.load(stream)==info
        for i,name in enumerate(info['names']):
            pickle.load(stream);pickle.load(stream)
            first=pickle.load(stream);pickle.load(stream)
            a=first.double().reshape(-1)*scale;b=cpu['gradients'][name].double().reshape(-1)
            delta=float((a-b).norm()/b.norm().clamp_min(1e-30))
            cosine=float((a@b)/(a.norm()*b.norm()).clamp_min(1e-30))
            report['parameter_errors'][name]={'nrmse':delta,'cosine':cosine}
            del first,a,b
            if i%32==0:result.write_text(json.dumps(report,indent=2))
        report['diagnostic_failures']=[n for n,e in report['parameter_errors'].items() if e['nrmse']>0.08 or e['cosine']<0.995]
        report.update(audit_completed=True,stage='complete')
    result.write_text(json.dumps(report,indent=2)+'\n')
    print('Native first-moment diagnostic failures:',len(report['diagnostic_failures']),report['diagnostic_failures'],flush=True)


if __name__=='__main__':main()
