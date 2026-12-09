"""Independent, device-denied audit of the first two official-recipe updates.

Reads streamed native checkpoints without importing TTML/checkpointing. BF16
parameters must equal their exports; FP32 masters must equal exports after
BF16 rounding, rather than incorrectly requiring the masters to be BF16.
"""
from tenstorrent.offline_devices import deny_npu_access
deny_npu_access()

import hashlib
import json
import math
import pickle
import time
from pathlib import Path
import ml_dtypes
import numpy as np
import torch
from tenstorrent.checkpoint_layout import to_ttml_layout


def audit_native(root,step):
    weights_path=root/f'native_weights_step{step:09d}.pt'
    weights=torch.load(weights_path,weights_only=True,mmap=True)
    initial=torch.load(root/'initial_weights.pt',weights_only=True,mmap=True)
    cpu=torch.load(root/f'cpu_weights_step{step:09d}.pt',weights_only=True,mmap=True)
    active=set(json.loads((root/'active_parameter_names.json').read_text()))
    cfg=json.loads((root/'expert_config.json').read_text())['rdt']
    changed=[];square=reference=0.;maximum=0.
    for name,value in weights.items():
        assert value.dtype==torch.float32 and torch.isfinite(value).all()
        assert torch.equal(value,value.bfloat16().float())
        if name not in active:assert torch.equal(value,initial[name].float()),name
        if not torch.equal(value,initial[name].float()):changed.append(name)
        a,b=value.double(),cpu[name].double();square+=float((a-b).square().sum());reference+=float(b.square().sum())
        maximum=max(maximum,float((a-b).abs().max()))
    assert changed
    arrays=0;groups={};model=root/f'native_step{step:09d}.checkpoint'
    with model.open('rb') as stream:
        meta=pickle.load(stream);assert meta['format']==1 and meta['header']['updates']==step
        optimizer=meta['manifest']['optimizer'];assert optimizer['steps']==step
        assert math.isclose(optimizer['beta1_pow'],.9**step,rel_tol=1e-5)
        assert math.isclose(optimizer['beta2_pow'],.999**step,rel_tol=1e-5)
        for name,info in meta['manifest']['model']['named_parameters'].items():
            array=pickle.load(stream);assert info['dtype']=='BFLOAT16' and np.isfinite(array).all()
            expected=to_ttml_layout(name,weights[name],cfg['num_kv_heads'],128).numpy()
            assert np.array_equal(array.astype(np.float32),expected),name;arrays+=1
        for group,node in optimizer.items():
            if not isinstance(node,dict):continue
            groups[group]=len(node['named_parameters']);assert groups[group]==250
            for name,info in node['named_parameters'].items():
                array=pickle.load(stream);assert info['dtype']=='FLOAT32' and array.dtype==np.float32 and np.isfinite(array).all()
                if group=='exp_avg_sq':assert (array>=0).all()
                if group=='master_weights':
                    expected=to_ttml_layout(name,weights[name],cfg['num_kv_heads'],128).numpy()
                    rounded=torch.from_numpy(array).bfloat16().float().numpy()
                    assert np.array_equal(rounded,expected),name
                arrays+=1
        assert stream.read(1)==b''
    assert arrays==1042 and set(groups)=={'master_weights','exp_avg','exp_avg_sq'}
    report={'passed':True,'actual_optimizer_updates':step,'all1042_arrays_finite':True,
        'model_BF16_arrays':292,'optimizer_FP32_arrays':750,'all_masters_round_to_exported_BF16_parameters':True,
        'changed_parameter_tensors':len(changed),'unchanged_unused_parameters':42,'optimizer_groups':groups,
        'CPU_vs_native_parameter_global_NRMSE':math.sqrt(square/reference),'CPU_vs_native_parameter_max_abs':maximum,
        'CPU_process_NPU_access_denied':True,'TTML_checkpointing_imported':False,'NPU_executions':0,
        'checkpoint_sha256':hashlib.file_digest(model.open('rb'),'sha256').hexdigest(),
        'weights_sha256':hashlib.file_digest(weights_path.open('rb'),'sha256').hexdigest()}
    (root/f'native_checkpoint_audit_{step:09d}.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)


def audit_gradients(root):
    cpu=torch.load(root/'cpu_first_gradients.pt',weights_only=True,mmap=True)
    native=torch.load(root/'native_first_gradients.pt',weights_only=True,mmap=True)
    assert cpu.keys()==native.keys() and len(cpu)==250
    rows={};difference=reference=0.;failed=[]
    for name,expected in cpu.items():
        a,b=native[name].double(),expected.double()
        ds=float((a-b).square().sum());rs=float(b.square().sum());difference+=ds;reference+=rs
        relative=math.sqrt(ds/rs) if rs else (0. if ds==0 else None)
        row={'NRMSE':relative,'reference_norm':math.sqrt(rs),'max_abs':float((a-b).abs().max()),'bitwise_equal':torch.equal(a,b)}
        rows[name]=row
        if (relative is None) or relative>1e-3:failed.append(name)
    report={'all_active_gradients':250,'global_NRMSE':math.sqrt(difference/reference),
        'strict_1e_minus3_gate_passed':not failed,'failed_parameter_tensors':failed,'parameter_comparisons':rows,
        'scope':'same actual first batch64 and initialization; CPU Qwen versus native Qwen; full-batch CPU versus sequential native sample reduction'}
    (root/'first_gradient_comparison.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({key:value for key,value in report.items() if key!='parameter_comparisons'}),flush=True)


def main():
    torch.set_num_threads(4)
    root=Path('/data/s2/minseok/rdt2-assets/evidence/official_recipe_20261116')
    for step in [1,2]:
        while True:
            paths=[root/'cpu_progress.json',root/'native_progress.json']
            if all(p.exists() for p in paths) and all(json.loads(p.read_text())['actual_optimizer_updates']>=step for p in paths):break
            time.sleep(5)
        audit_native(root,step)
        if step==1:audit_gradients(root)
    (root/'first_two_update_audit_complete.json').write_text(json.dumps({'completed':True,'scope':'first two updates only; full training not complete','NPU_executions':0},indent=2)+'\n')


if __name__=='__main__':main()
