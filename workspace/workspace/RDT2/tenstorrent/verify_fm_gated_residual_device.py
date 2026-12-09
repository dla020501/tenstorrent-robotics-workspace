"""Whole FM regression with resident attention, resident FFN and gated residual.

Compares against preserved native evidence, not an alternative CPU oracle.
Passing regression cannot waive the original full-model training gates.
"""
import hashlib
import json
import os
import time
from pathlib import Path

os.environ['TT_VISIBLE_DEVICES'] = '5'
os.environ['TT_METAL_RUNTIME_ROOT'] = '/workspace/repos/tt-metal'

import torch
import ttnn
import ttml
from tenstorrent.checkpoint_layout import from_ttml_layout
from tenstorrent.ttml_fm import TTMLFMExpert
from tenstorrent.verify_fm_device import make_native_fixture,device_handles


def main():
    torch.set_num_threads(4)
    checkpoint = Path('outputs/tenstorrent/checkpoint')
    cfg = json.loads((checkpoint/'source.json').read_text())['config']
    weights = torch.load((checkpoint/'weights_path.txt').read_text(),weights_only=True,mmap=True,map_location='cpu')
    e = torch.load('outputs/tenstorrent/fm_device/cpu_evidence.pt',weights_only=True,map_location='cpu')
    reference = Path('outputs/tenstorrent/fm_device/direct_sfpu_attention')
    previous = torch.load(reference/'device_evidence.pt',weights_only=True,mmap=True,map_location='cpu')
    gradients = torch.load(reference/'gradients.pt',weights_only=True,mmap=True,map_location='cpu')['actual']
    original_report = json.loads((reference/'result.json').read_text())
    root = Path('outputs/tenstorrent/fm_resident_expert_device')
    root.mkdir(exist_ok=True)
    report = {'passed':False,'pid':os.getpid(),'restricted_pci_device':5,'scope':__doc__,
              'original_training_gate_passed':original_report['passed'],
              'fused_segments':{'complete_trainable_expert':1,'complete_rdt_blocks':14},
              'resident_expert_programs':{'forward':1,'backward':1},
              'resident_expert_phases':{'forward':843,'frozen_backward':1228},
              'sinusoidal_features_prepared_on_device_before_expert':True,
              'resident_attention_sites':{'self':14,'cross':14},
              'runtime_command_table':True,
              'source_sha256':{str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in
                  [Path('tenstorrent/ttml_fm.py'),Path('tenstorrent/sfpu_gated_residual.py'),
                   Path('tenstorrent/resident_expert.py'),Path('tenstorrent/resident_block.py'),Path('tenstorrent/projected_attention.py'),Path('tenstorrent/modulated_ffn.py'),Path('tenstorrent/persistent_ffn.py'),Path('tenstorrent/persistent_attention.py'),Path('tenstorrent/resident_program.py'),
                   *sorted(Path('tenstorrent/kernels').glob('sfpu_gated_residual_*.cpp')),
                   *sorted(Path('tenstorrent/kernels').glob('resident_program*'))]},
              'reference_result_sha256':hashlib.sha256((reference/'result.json').read_bytes()).hexdigest(),
              'stage':'opening device'}
    (root/'result.json').write_text(json.dumps(report,indent=2))
    assert not device_handles(),device_handles()
    context = ttml.autograd.AutoContext.get_instance()
    start = time.monotonic()
    context.open_device([1,1],[0])
    try:
        report['opened_device_files'] = device_handles()
        assert report['opened_device_files'] == [5]
        model = TTMLFMExpert(cfg,weights)
        inputs,time_input,cache,mask = make_native_fixture(e,cfg,context.get_device(),model.padded_tokens)
        loss = model.loss(*inputs,time_input,cache,mask)
        forward = torch.from_numpy(model.trace['prediction'].to_numpy(ttnn.float32)).reshape_as(previous['actual_forward'])
        observed_loss = torch.from_numpy(loss.to_numpy(ttnn.float32)).reshape(())
        report['forward_exact'] = torch.equal(forward.contiguous().view(torch.int32),
                                               previous['actual_forward'].contiguous().view(torch.int32))
        report['loss_exact'] = torch.equal(observed_loss.view(torch.int32),previous['actual_loss'].view(torch.int32))
        report['equality_scope'] = 'Float32 representation bit patterns, including signed zero'
        report['loss'] = observed_loss.item()
        report['stage'] = 'full native backward'
        (root/'result.json').write_text(json.dumps(report,indent=2))
        loss.backward(False)
        names = {name for name,p in model.parameters.items() if p.is_grad_initialized()}
        assert names == set(gradients),(names ^ set(gradients))
        report['gradient_tensors'] = len(names)
        report['different_gradients'] = {}
        for name in sorted(names):
            value = from_ttml_layout(name,ttnn.to_torch(model.parameters[name].get_grad()),
                                     model.original_shapes[name],model.kv_heads,model.head_dim)
            expected = gradients[name]
            if not torch.equal(value.float().contiguous().view(torch.int32),expected.float().contiguous().view(torch.int32)):
                a,b = value.double(),expected.double()
                report['different_gradients'][name] = {'nrmse':((a-b).norm()/b.norm().clamp_min(1e-30)).item(),
                                                       'max_abs':(a-b).abs().max().item()}
        report['passed'] = report['forward_exact'] and report['loss_exact'] and not report['different_gradients']
        report['stage'] = 'complete' if report['passed'] else 'regression mismatch'
    finally:
        context.reset_graph()
        ttml.close_device_mesh()
        report['device_session_seconds'] = time.monotonic()-start
        (root/'result.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
    assert report['passed']


if __name__ == '__main__':
    main()
