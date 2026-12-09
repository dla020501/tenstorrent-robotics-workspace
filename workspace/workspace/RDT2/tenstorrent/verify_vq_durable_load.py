"""Load the full durable VQ checkpoint and compare every tensor to its file data.

Run only after the native shard parent/replay processes have both exited.
Also checks original-layout export of all 729 weights against the pinned
checkpoint: step one used zero warmup LR, so visible values must be unchanged.
"""
import hashlib
import json
import os
import pickle
import time
from pathlib import Path

os.environ['TT_VISIBLE_DEVICES']='5'
os.environ['TT_METAL_RUNTIME_ROOT']='/workspace/repos/tt-metal'

import torch
from safetensors import safe_open


def main():
    torch.set_num_threads(4)
    root=Path('/data/s2/minseok/rdt2-assets/evidence/vq_shard_training_device/grouped_adamw')
    path=root/'step1.durable.checkpoint'
    storage=json.loads((root/'durable_storage.json').read_text());assert storage['passed']
    parent=json.loads((root/'result.json').read_text());replay=json.loads((root/'resume_result.json').read_text())
    assert parent['functional_shard_training_passed'] and replay['fresh_process_resume_exact']
    assert not Path('/proc',str(parent['pid'])).exists() and not Path('/proc',str(replay['pid'])).exists()
    result=root/'durable_load.json'
    report={'passed':False,'pid':os.getpid(),'restricted_pci_device':5,'stage':'independent CPU file tensor fingerprints',
        'checkpoint_sha256':storage['sha256'],'checkpoint_bytes':path.stat().st_size,
        'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    result.write_text(json.dumps(report,indent=2))
    expected={'tensors':{}}
    with path.open('rb') as stream:
        record=pickle.load(stream);expected['optimizer_scalars']=record['scalars']
        for name in record['names']:
            for group in ['model','optimizer.master_weights','optimizer.exp_avg','optimizer.exp_avg_sq']:
                value=pickle.load(stream).contiguous()
                expected['tensors'][group+':'+name]={'shape':list(value.shape),
                    'dtype':'DataType.BFLOAT16' if value.dtype==torch.bfloat16 else 'DataType.FLOAT32',
                    'sha256':hashlib.sha256(memoryview(value.view(torch.uint8).numpy())).hexdigest()}
        assert stream.read(1)==b''
    assert len(expected['tensors'])==2916
    del value
    import ttnn
    import ttml
    from tenstorrent.train_vq import NativeVQTrainer
    from tenstorrent.verify_full_vq_offload_device import Progress,fingerprint
    from tenstorrent.verify_fusion_device import device_handles
    assert not device_handles(),device_handles()
    progress=Progress(report,result)
    context=ttml.autograd.AutoContext.get_instance();start=time.monotonic();context.open_device([1,1],[0])
    try:
        report['opened_device_files']=device_handles();assert report['opened_device_files']==[5]
        progress.update('staging native trainer for regular-file restore')
        trainer=NativeVQTrainer(batch_size=2,learning_rate=1e-5,total_steps=10000,warmup_steps=500,progress=progress.update)
        with path.open('rb') as stream:trainer.load(stream)
        assert trainer.completed_steps==trainer.scheduler.completed_steps==1 and trainer.data.consumed==2
        assert trainer.data.indices(2)==parent['next_batch_after_step1']
        actual=fingerprint(trainer.optimizer,progress)
        assert actual==expected
        report['all_2916_file_and_restored_tensors_exact']=True
        progress.update('original-layout export of all 729 weights')
        exported=trainer.export_checkpoint()
        source=Path('/data/s2/minseok/rdt2-assets/rdt2_vq')
        index=json.loads((source/'model.safetensors.index.json').read_text())['weight_map']
        assert set(exported)==set(index) and len(exported)==729
        for shard in sorted(set(index.values())):
            with safe_open(source/shard,framework='pt',device='cpu') as stream:
                for name in stream.keys():
                    target=stream.get_tensor(name).bfloat16()
                    assert exported[name].shape==target.shape and torch.equal(exported[name],target),name
        report['all_729_original_layout_exports_exact_at_zero_warmup_lr']=True
        report['source_manifest_validated_before_restore']=True;report['data_and_scheduler_restored']=True;report['passed']=True
    finally:
        context.reset_graph();ttml.close_device_mesh();report['device_session_seconds']=time.monotonic()-start
        progress.update('regular-file restore and export checks completed')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
