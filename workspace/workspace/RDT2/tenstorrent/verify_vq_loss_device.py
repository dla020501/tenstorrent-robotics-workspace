"""Native full vision/28-language-layer causal VQ loss on real training data.

This runs the full teacher-forced training input and native objective. It
does not claim a full-model parameter backward, optimizer step, or RVQ decode.
"""
import hashlib
import json
import os
import time
from pathlib import Path

os.environ['TT_VISIBLE_DEVICES'] = '5'
os.environ['TT_METAL_RUNTIME_ROOT'] = '/workspace/repos/tt-metal'

import torch
from safetensors import safe_open
from transformers import Qwen2_5_VLConfig


def main():
    torch.set_num_threads(4)
    source = Path('/data/s2/minseok/rdt2-assets/rdt2_vq')
    evidence = Path('/data/s2/minseok/rdt2-assets/evidence')
    e = torch.load(evidence/'vq_training_reference/evidence.pt',weights_only=True,mmap=True)
    weights = {}
    index = json.loads((source/'model.safetensors.index.json').read_text())['weight_map']
    for shard in sorted(set(index.values())):
        with safe_open(source/shard,framework='pt',device='cpu') as stream:
            for name in stream.keys():
                weights[name] = stream.get_tensor(name)
    assert set(weights) == set(index)
    cfg = Qwen2_5_VLConfig.from_pretrained(source,local_files_only=True)
    import ttnn
    import ttml
    from ttml.common.utils import no_grad
    from tenstorrent.ttml_qwen_conditioner import TTMLQwenConditioner
    from tenstorrent.verify_fusion_device import device_handles
    output = evidence/'vq_loss_device'
    output.mkdir(exist_ok=True)
    report = {'passed':False,'pid':os.getpid(),'restricted_pci_device':5,'scope':__doc__,
              'sample_key':e['sample_key'],'sequence_length':433,'supervised_tokens':33,
              'thresholds':{'loss_atol':0.05,'loss_rtol':0.01,'logits_nrmse':0.03},
              'source_sha256':{str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in
                  [Path('tenstorrent')/name for name in ['ttml_qwen_conditioner.py','ttml_qwen_language.py','qwen_metadata.py']]},
              'stage':'opening device'}
    (output/'result.json').write_text(json.dumps(report,indent=2))
    assert not device_handles(),device_handles()
    context = ttml.autograd.AutoContext.get_instance()
    start = time.monotonic()
    context.open_device([1,1],[0])
    try:
        report['opened_device_files'] = device_handles()
        assert report['opened_device_files'] == [5]
        report['stage'] = 'staging full pretrained checkpoint'
        (output/'result.json').write_text(json.dumps(report,indent=2))
        model = TTMLQwenConditioner(cfg,weights)
        report['stage'] = 'native full teacher-forced model and causal CE'
        (output/'result.json').write_text(json.dumps(report,indent=2))
        with no_grad():
            hidden,_,_,length = model.forward(e['raw_inputs'])
            assert length == 433
            loss,logits = model.language.causal_loss(hidden,e['raw_inputs']['labels'])
        observed = torch.from_numpy(logits.to_numpy(ttnn.float32)).reshape_as(e['logits'])
        scalar = torch.from_numpy(loss.to_numpy(ttnn.float32)).reshape(())
        report['loss'] = scalar.item()
        report['expected_loss'] = e['loss'].item()
        report['loss_absolute_error'] = abs(report['loss']-report['expected_loss'])
        a,b = observed.double(),e['logits'].double()
        report['logits_nrmse'] = ((a-b).norm()/b.norm()).item()
        torch.save({'actual_logits':observed,'expected_logits':e['logits'],
                    'actual_loss':scalar,'expected_loss':e['loss']},output/'evidence.pt')
        report['loss_passed'] = bool(torch.isclose(scalar,e['loss'],atol=0.05,rtol=0.01))
        report['passed'] = report['loss_passed'] and report['logits_nrmse'] <= 0.03
        report['stage'] = 'complete' if report['passed'] else 'numerical gate remains open'
    finally:
        context.reset_graph()
        ttml.close_device_mesh()
        report['device_session_seconds'] = time.monotonic()-start
        (output/'result.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
    assert report['passed']


if __name__ == '__main__':
    main()
