"""Replay the qualified nonzero-LR update and export all original VQ tensors.

The original batch, 500-step warmup and source recipe are unchanged. Exported
visible parameters must match the qualified parent fingerprints exactly.
"""
import hashlib
import json
import os
import time
from pathlib import Path

os.environ['TT_VISIBLE_DEVICES']='5'
os.environ['TT_METAL_RUNTIME_ROOT']='/workspace/repos/tt-metal'

import torch
import ttnn
import ttml
from safetensors import safe_open
from tenstorrent.train_vq import NativeVQTrainer
from tenstorrent.verify_full_vq_offload_device import Progress
from tenstorrent.verify_fusion_device import device_handles


def main():
    torch.set_num_threads(4)
    base=Path('/data/s2/minseok/rdt2-assets');root=base/'evidence/vq_trained_export_device'
    qualified_root=base/'evidence/vq_bilateral_shard_training_device'
    assert json.loads((qualified_root/'validation.json').read_text())['passed']
    parent=json.loads((qualified_root/'result.json').read_text());assert parent['passed']
    storage=json.loads((qualified_root/'durable_storage.json').read_text());assert storage['passed']
    checkpoint=root/'step1.input.checkpoint'
    assert checkpoint.stat().st_size==storage['bytes']
    assert hashlib.file_digest(checkpoint.open('rb'),'sha256').hexdigest()==storage['sha256']
    report={'passed':False,'scope':__doc__,'pid':os.getpid(),'restricted_pci_device':5,
        'input_checkpoint_sha256':storage['sha256'],'source_sha256':parent['source_sha256'],
        'verifier_sha256':hashlib.file_digest(Path(__file__).open('rb'),'sha256').hexdigest(),
        'training_convergence_qualified':False,'stage':'opening device'}
    result=root/'result.json';progress=Progress(report,result);progress.update('opening device')
    assert not device_handles(),device_handles()
    context=ttml.autograd.AutoContext.get_instance();start=time.monotonic();context.open_device([1,1],[0])
    try:
        assert device_handles()==[5]
        trainer=NativeVQTrainer(batch_size=2,progress=progress.update)
        assert trainer.source_sha256==parent['source_sha256']
        with checkpoint.open('rb') as stream:trainer.load(stream)
        assert trainer.completed_steps==1 and trainer.data.consumed==2
        ttnn.synchronize_device(context.get_device());begin=time.monotonic()
        record=trainer.step();ttnn.synchronize_device(context.get_device())
        report['one_restored_batch2_update_seconds']=time.monotonic()-begin
        report['timing_scope']='One complete restored batch-2 update including both microbatches, host gradient/state offload, clipping, optimizer and dispatch; not steady-state throughput.'
        assert record=={k:v for k,v in parent['steps'][1].items() if k!='all_729_weighted_gradients_finite_nonzero'}
        assert record['learning_rate']>0 and trainer.completed_steps==2
        report['step']=record;progress.update('exporting original-layout trained tensors')
        weights=trainer.export_checkpoint();assert len(weights)==729
        source=base/'rdt2_vq';index=json.loads((source/'model.safetensors.index.json').read_text())['weight_map']
        assert set(weights)==set(index);changed={'vision':0,'language':0};checks={}
        for shard in sorted(set(index.values())):
            with safe_open(source/shard,framework='pt',device='cpu') as stream:
                for name in stream.keys():
                    value=weights[name];original=stream.get_tensor(name)
                    assert value.shape==original.shape and value.dtype==(torch.float32 if name.startswith('visual.') else torch.bfloat16),name
                    assert bool(torch.isfinite(value).all()),name
                    digest=hashlib.sha256(memoryview(value.contiguous().view(torch.uint8).numpy())).hexdigest()
                    assert digest==parent['fingerprint']['tensors']['model:'+name]['sha256'],name
                    modified=not torch.equal(value,original.to(value.dtype));changed['vision' if name.startswith('visual.') else 'language']+=int(modified)
                    checks[name]={'sha256':digest,'shape':list(value.shape),'dtype':str(value.dtype),'changed':modified}
        assert changed['vision']>0 and changed['language']>0,changed
        progress.update('writing explicit trained parameter export')
        target=root/'weights.pt';temporary=root/'weights.pt.tmp'
        with temporary.open('wb') as stream:
            torch.save(weights,stream);stream.flush();os.fsync(stream.fileno())
        os.replace(temporary,target);directory=os.open(root,os.O_RDONLY|os.O_DIRECTORY);os.fsync(directory);os.close(directory)
        report.update(passed=True,stage='actual trained export complete',all_729_qualified_parent_parameter_fingerprints_exact=True,
            parameters=checks,changed_parameter_tensors=changed,weights_path=str(target),weights_bytes=target.stat().st_size,
            weights_sha256=hashlib.file_digest(target.open('rb'),'sha256').hexdigest())
        checkpoint.unlink();report['temporary_input_checkpoint_removed']=True
    finally:
        context.reset_graph();ttml.close_device_mesh();report['device_session_seconds']=time.monotonic()-start
        result.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ['source_sha256','parameters']},indent=2))


if __name__=='__main__':main()
