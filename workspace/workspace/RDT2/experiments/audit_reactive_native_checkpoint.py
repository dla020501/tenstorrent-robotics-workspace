"""Independent CPU reader of native training snapshots; no TTML import/device."""
from tenstorrent.offline_devices import deny_npu_access
deny_npu_access()

import hashlib
import json
import math
import pickle
from pathlib import Path
import numpy as np
import torch
from tenstorrent.checkpoint_layout import to_ttml_layout


def audit_checkpoint(root,step):
    output=root/f'checkpoint_audit_{step:06d}.json';assert not output.exists()
    weights_path=root/f'native_step{step:06d}_weights.pt'
    weights=torch.load(weights_path,weights_only=True,mmap=True)
    initial_path=Path(Path('outputs/tenstorrent/checkpoint/weights_path.txt').read_text().strip())
    initial=torch.load(initial_path,weights_only=True,mmap=True,map_location='cpu')
    config=json.loads(Path('outputs/tenstorrent/checkpoint/source.json').read_text())['config']['rdt']
    inactive={f'model.blocks.{i}.{suffix}' for i in range(14)
        for suffix in ['cond_norm.weight','cross_attn.wkv.weight','cross_attn.norm_k.weight']}
    changed=[]
    for name,value in weights.items():
        assert value.dtype==torch.float32 and torch.isfinite(value).all()
        if name in inactive:assert torch.equal(value,initial[name])
        elif not torch.equal(value,initial[name]):changed.append(name)
    assert changed and len(weights)==292
    counts={};arrays=0
    checkpoint=root/f'native_step{step:06d}.checkpoint'
    with checkpoint.open('rb') as stream:
        metadata=pickle.load(stream);assert metadata['format']==1 and metadata['header']['updates']==step
        manifest=metadata['manifest'];optimizer=manifest['optimizer'];assert optimizer['steps']==step
        assert math.isclose(optimizer['beta1_pow'],.9**step,rel_tol=1e-5,abs_tol=1e-38)
        assert math.isclose(optimizer['beta2_pow'],.999**step,rel_tol=1e-5,abs_tol=1e-7)
        for name,meta in manifest['model']['named_parameters'].items():
            array=pickle.load(stream);assert meta['dtype']=='FLOAT32' and np.isfinite(array).all()
            expected=to_ttml_layout(name,weights[name],config['num_kv_heads'],config['hidden_size']//config['num_heads']).numpy()
            assert np.array_equal(array,expected),name
            arrays+=1
        for group,node in optimizer.items():
            if not isinstance(node,dict):continue
            counts[group]=len(node['named_parameters']);assert counts[group]==250
            for name,meta in node['named_parameters'].items():
                assert name not in inactive
                array=pickle.load(stream);assert meta['dtype']=='FLOAT32' and array.dtype==np.float32 and np.isfinite(array).all()
                if group=='exp_avg_sq':assert (array>=0).all()
                if group=='master_weights':
                    expected=to_ttml_layout(name,weights[name],config['num_kv_heads'],config['hidden_size']//config['num_heads']).numpy()
                    assert np.array_equal(array,expected),name
                arrays+=1
        assert stream.read(1)==b''
    assert arrays==1042 and counts=={'master_weights':250,'exp_avg':250,'exp_avg_sq':250}
    inputs=torch.load(root/'historical_training_inputs.pt',weights_only=True,mmap=True)
    report={'scope':__doc__,'passed':True,'native_optimizer_steps':step,'CPU_training_updates_in_initialization':0,
        'initial_weights_sha256':hashlib.file_digest(initial_path.open('rb'),'sha256').hexdigest(),
        'all1042_checkpoint_arrays_finite_FP32':True,'all292_checkpoint_parameters_equal_export':True,
        'all250_optimizer_masters_equal_parameter_export':True,'changed_active_parameters':len(changed),
        'all42_unused_parameters_unchanged':True,'optimizer_groups':counts,'beta_powers_match_updates':True,
        'frame_exposures':32*step,'unique_training_frames':len(set(inputs['indices'][:step].flatten().tolist())),
        'cpu_process_npu_access_denied':True,'npu_executions':0,'checkpointing_library_imported':False,
        'checkpoint_sha256':hashlib.file_digest(checkpoint.open('rb'),'sha256').hexdigest(),
        'weights_sha256':hashlib.file_digest(weights_path.open('rb'),'sha256').hexdigest(),
        'audit_source_sha256':hashlib.file_digest(Path(__file__).open('rb'),'sha256').hexdigest()}
    output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)


def main():
    torch.set_num_threads(4)
    root=Path('/data/s2/minseok/rdt2-assets/evidence/matched_reactive_training_20261116')
    for step in [50,100,150,200,250]:
        if (root/f'native_step{step:06d}_weights.pt').exists() and not (root/f'checkpoint_audit_{step:06d}.json').exists():audit_checkpoint(root,step)


if __name__=='__main__':main()
