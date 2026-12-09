"""CPU-only serialized model/export identity and actual optimizer-state audit."""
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


def main(phase='real'):
    assert phase in ['real','sim','sim_low_lr','sim_short_yaw']
    torch.set_num_threads(1)
    root=Path('/data/s2/minseok/rdt2-assets/evidence/three_hour_20261108')
    training_path={'real':'training.json','sim':'sim_training.json',
        'sim_low_lr':'sim_low_lr_extension/sim_training.json','sim_short_yaw':'short_yaw_run/sim_training.json'}[phase]
    training=json.loads((root/training_path).read_text())
    assert training.get('passed',training.get('completed',False))
    steps=training.get('completed_steps',len(training['steps' if phase=='real' else 'updates']))
    weights=torch.load(training['trained_weights']['path'],weights_only=True,mmap=True,map_location='cpu')
    config=json.loads(Path('outputs/tenstorrent/checkpoint/source.json').read_text())['config']
    fingerprints={};counts={}
    checkpoint=root/'fm_step20.checkpoint' if phase=='real' else Path(training['checkpoint']['path'])
    with checkpoint.open('rb') as stream:
        record=pickle.load(stream);assert record['format']==1
        header=record['header'];manifest=record['manifest']
        assert header['completed_steps']==manifest['optimizer']['steps']==steps and header['data']['consumed']==2*steps
        optimizer_scalars={k:v for k,v in manifest['optimizer'].items() if not isinstance(v,dict)}
        assert math.isclose(optimizer_scalars['beta2_pow'],optimizer_scalars['beta2']**steps,rel_tol=1e-5,abs_tol=1e-7)
        assert math.isclose(optimizer_scalars['beta1_pow'],optimizer_scalars['beta1']**steps,rel_tol=1e-5,abs_tol=1e-38)
        assert math.isclose(optimizer_scalars['lr'],training['run_config']['learning_rate'],rel_tol=1e-6)
        for name,meta in manifest['model']['named_parameters'].items():
            array=pickle.load(stream);assert meta['dtype']=='FLOAT32' and np.isfinite(array).all()
            expected=to_ttml_layout(name,weights[name].float(),config['rdt']['num_kv_heads'],config['rdt']['hidden_size']//config['rdt']['num_heads']).numpy()
            assert array.shape==expected.shape and np.array_equal(array,expected),name
            fingerprints['model:'+name]=hashlib.sha256(memoryview(np.ascontiguousarray(array).view(np.uint8))).hexdigest()
        for group,node in manifest['optimizer'].items():
            if isinstance(node,dict) and 'named_parameters' in node:
                counts[group]=len(node['named_parameters'])
                for name,meta in node['named_parameters'].items():
                    array=pickle.load(stream);assert meta['dtype']=='FLOAT32' and np.isfinite(array).all()
                    fingerprints[group+':'+name]=hashlib.sha256(memoryview(np.ascontiguousarray(array).view(np.uint8))).hexdigest()
        assert stream.read()==b''
    assert len(weights)==292 and len(fingerprints)==1042 and counts=={'master_weights':250,'exp_avg':250,'exp_avg_sq':250}
    if phase=='real':initial_path=Path(Path('outputs/tenstorrent/checkpoint/weights_path.txt').read_text().strip())
    elif phase=='sim_low_lr':initial_path=Path(json.loads((root/'sim_training.json').read_text())['trained_weights']['path'])
    else:initial_path=Path(training['initialization']['path'])
    initial=torch.load(initial_path,weights_only=True,mmap=True,map_location='cpu')
    optimized=set(manifest['optimizer']['master_weights']['named_parameters'])
    assert all(torch.equal(weights[name].float(),initial[name].float()) for name in weights if name not in optimized)
    changed=[name for name in optimized if not torch.equal(weights[name].float(),initial[name].float())]
    assert changed
    examples={name:float((weights[name].float()-initial[name].float()).abs().max()) for name in ['state_adaptor.0.bias','model.final_layer.linear.bias'] if name in weights}
    report={'passed':True,'scope':__doc__,'npu_executions':0,'cpu_process_npu_access_denied':True,
        'completed_steps':steps,'consumed_samples':2*steps,'training_phase':phase,'all292_saved_model_tensors_exactly_equal_original_layout_export':True,
        'all1042_serialized_model_optimizer_arrays_finite':True,'optimizer_group_counts':counts,
        'optimizer_scalars':optimizer_scalars,'beta_powers_match_cumulative_step_count':True,
        'initial_export_path':str(initial_path),'changed_optimized_tensors':len(changed),
        'all42_unused_tensors_unchanged':True,'example_parameter_max_abs_changes':examples,
        'fresh_native_replay_performed':False,'fingerprints':fingerprints,
        'audit_source_sha256':hashlib.file_digest(Path(__file__).open('rb'),'sha256').hexdigest()}
    (root/(phase+'_checkpoint_cpu_audit.json')).write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='fingerprints'},indent=2),flush=True)


if __name__=='__main__':main()
