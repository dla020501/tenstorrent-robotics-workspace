"""Audit the resumed third update without opening any NPU.

The gradient comparison uses a moment-derived estimate, clearly distinguished
from direct gradient capture, and exact NPU2 weights on both backends.
"""
from tenstorrent.offline_devices import deny_npu_access
deny_npu_access()

import hashlib
import json
import math
import pickle
import subprocess
import time
from pathlib import Path
import ml_dtypes
import numpy as np
import torch
from tenstorrent.checkpoint_layout import to_ttml_layout


def read_checkpoint(root,step,validate):
    path=root/f'native_step{step:09d}.checkpoint';moments={};arrays=0
    weights=torch.load(root/f'native_weights_step{step:09d}.pt',weights_only=True,mmap=True) if validate else None
    with path.open('rb') as stream:
        record=pickle.load(stream);assert record['header']['updates']==step
        manifest=record['manifest'];optimizer=manifest['optimizer'];assert optimizer['steps']==step
        for name,info in manifest['model']['named_parameters'].items():
            value=pickle.load(stream);arrays+=1
            if validate:
                assert info['dtype']=='BFLOAT16' and np.isfinite(value).all()
                expected=to_ttml_layout(name,weights[name],4,128).numpy()
                assert np.array_equal(value.astype(np.float32),expected),name
        for group,node in optimizer.items():
            if not isinstance(node,dict):continue
            assert len(node['named_parameters'])==250
            for name,info in node['named_parameters'].items():
                value=pickle.load(stream);arrays+=1
                if validate:
                    assert info['dtype']=='FLOAT32' and np.isfinite(value).all()
                    if group=='exp_avg_sq':assert (value>=0).all()
                    if group=='master_weights':
                        expected=to_ttml_layout(name,weights[name],4,128).numpy()
                        assert np.array_equal(torch.from_numpy(value).bfloat16().float().numpy(),expected),name
                if group=='exp_avg':moments[name]=value
        assert arrays==1042 and stream.read(1)==b''
    return moments,float(optimizer['beta1'])


def main():
    torch.set_num_threads(4)
    root=Path('/data/s2/minseok/rdt2-assets/evidence/official_recipe_20261116')
    while True:
        progress=json.loads((root/'native_progress.json').read_text())
        if progress['actual_optimizer_updates']>=3 and (root/'activated_corrected_gradient_audit/CPU_reference.json').exists():break
        assert not (root/'native_failure.json').exists()
        time.sleep(5)
    assert progress['all_declared_sources_unchanged']
    reference_report=json.loads((root/'activated_corrected_gradient_audit/CPU_reference.json').read_text())
    reference_weights=next(row['weights_sha256'] for row in reference_report['rows'] if row['initial_weights']=='NPU2')
    assert reference_weights==hashlib.file_digest((root/'native_weights_step000000002.pt').open('rb'),'sha256').hexdigest(), 'CPU gradient reference belongs to a different NPU2 checkpoint; recompute before comparing'
    previous,beta1_previous=read_checkpoint(root,2,False);current,beta1=read_checkpoint(root,3,True)
    assert beta1_previous==beta1
    gradients=torch.load(root/'activated_corrected_gradient_audit/NPU2_third_batch_gradients.pt',weights_only=True,mmap=True)
    row=next(json.loads(line) for line in (root/'native_updates.jsonl').read_text().splitlines() if json.loads(line)['step']==3)
    clip=min(1.,1./(row['gradient_norm']+1e-6));squared=reference=uncertainty=0.;nonzero=0;comparisons={}
    for name,gradient in gradients.items():
        # FP32 AdamW updates m <- beta*m + (1-beta)*clipped_gradient.
        # Cancellation/rounding makes this an estimate, not an exact capture.
        expected=to_ttml_layout(name,gradient.float(),4,128).double()
        m2=torch.from_numpy(previous.pop(name)).double();m3=torch.from_numpy(current.pop(name)).double()
        inferred=(m3-beta1*m2)/((1-beta1)*clip)
        difference=float((inferred-expected).square().sum());scale=float(expected.square().sum())
        error_bound=4*torch.finfo(torch.float32).eps*(m3.abs()+abs(beta1)*m2.abs())/((1-beta1)*clip)
        squared+=difference;reference+=scale;uncertainty+=float(error_bound.square().sum())
        nonzero+=int(bool(expected.count_nonzero()))
        comparisons[name]={'NRMSE':math.sqrt(difference/scale) if scale else None,
            'CPU_reference_norm':math.sqrt(scale),'moment_reconstruction_roundoff_scale_estimate_norm':float(error_bound.norm())}
    comparison={'completed':True,'same_initial_weights':'actual NPU2 checkpoint on both backends',
        'actual_augmented_batch':3,'CPU_nonzero_gradient_tensors':nonzero,'active_gradient_tensors':250,
        'global_NRMSE_of_moment_derived_gradient_estimate':math.sqrt(squared/reference),
        'global_reconstruction_roundoff_scale_estimate_relative_norm':math.sqrt(uncertainty/reference),
        'scope':'CPU batched gradient versus native1x64 gradient inferred from AdamW moments; different CPU/NPU frozen Qwen features; no direct native gradient capture or strict equivalence certification',
        'optimizer_beta1_from_checkpoint':beta1,'roundoff_estimate_scope':'conservative FP32 moment arithmetic scale estimate; not a certified error bound on the complete device kernel or clipping coefficient','parameters':comparisons}
    (root/'activated_corrected_gradient_audit/third_gradient_estimate_comparison.json').write_text(json.dumps(comparison,indent=2)+'\n')
    for registration in ['cpu_registration.json','native_registration.json']:
        sources=json.loads((root/registration).read_text())['source_sha256']
        assert all(hashlib.file_digest(Path(name).open('rb'),'sha256').hexdigest()==sha for name,sha in sources.items())
    report={'passed':True,'scope':'corrected fresh-start third actual update and checkpoint state; moment-derived gradients are diagnostic only; long-term stability unproven',
        'native_CPU_optimizer_updates_in_initialization':0,'actual_NPU_updates':3,'all1042_arrays_finite':True,
        'all_master_weights_round_to_export':True,'CPU_and_NPU_declared_sources_unchanged':True,
        'CPU_process_NPU_access_denied':True,'NPU_executions':0,
        'native_third_update':row,'activated_gradient_reference_comparison':{k:v for k,v in comparison.items() if k!='parameters'},
        'checkpoint_sha256':hashlib.file_digest((root/'native_step000000003.checkpoint').open('rb'),'sha256').hexdigest()}
    (root/'native_activated_step3_validation.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)


if __name__=='__main__':main()
