"""Fresh-process full FM checkpoint resume, one NPU and one training step.

Run after verify_fm_device has exited. Overall numerical qualification still
requires its original gradient gate; this checks exact checkpoint continuation.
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
import ttml.checkpointing as checkpointing

from tenstorrent.ttml_fm import TTMLFMExpert
from tenstorrent.verify_fm_device import make_native_fixture, fingerprint_training_state, device_handles


def main():
    torch.set_num_threads(4)
    output = Path('/data/s2/minseok/rdt2-assets/evidence/fm_resident_expert_training')
    parent = json.loads((output / 'result.json').read_text())
    assert parent['optimizer_gate_passed'] and parent['execution_completed']
    for name, digest in parent['source_sha256'].items():
        assert hashlib.sha256(Path('tenstorrent',name).read_bytes()).hexdigest() == digest, name
    for path, digest in parent.get('direct_linear_source_sha256',{}).items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest, path
    for path,digest in parent['persistent_ffn_source_sha256'].items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest,path
    for path,digest in parent['persistent_attention_source_sha256'].items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest,path
    for path,digest in parent['resident_program_source_sha256'].items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest,path
    path = Path(parent['resume_checkpoint_path'])
    assert path.is_file()
    expected = json.loads((output / 'uninterrupted_state.json').read_text())
    evidence = torch.load(output / 'cpu_evidence.pt', weights_only=True, map_location='cpu')
    source = Path('outputs/tenstorrent/checkpoint')
    cfg = json.loads((source / 'source.json').read_text())['config']
    weights = torch.load((source / 'weights_path.txt').read_text(), weights_only=True, mmap=True, map_location='cpu')
    report = {'passed': False, 'pid': os.getpid(), 'parent_pid': parent['pid'], 'restricted_pci_device': 5,
              'checkpoint_bytes': path.stat().st_size}
    (output / 'resume_result.json').write_text(json.dumps(report, indent=2))
    assert not device_handles(), device_handles()
    context = ttml.autograd.AutoContext.get_instance()
    start = time.monotonic()
    context.open_device([1, 1], [0])
    try:
        device = context.get_device()
        report['opened_device_files'] = device_handles()
        assert report['opened_device_files'] == [5]
        model = TTMLFMExpert(cfg, weights)
        parameters = ttml.NamedParameters()
        for name in parent['trainable_names']:
            parameters[name] = model.parameters[name]
        config = ttml.optimizers.AdamWFullPrecisionConfig.make(
            lr=1e-5, beta1=0.9, beta2=0.999, epsilon=1e-8, weight_decay=0.01)
        optimizer = ttml.optimizers.AdamWFullPrecision(parameters, config)
        header = checkpointing.load_checkpoint(str(path), model_params=model.parameters, optimizer=optimizer)
        assert header == {'revision': parent['checkpoint_revision'], 'step': 1}, header
        assert optimizer.get_state_dict()['steps'] == 1
        inputs, timestep, cache, mask = make_native_fixture(evidence, cfg, device, model.padded_tokens)
        optimizer.zero_grad()
        context.reset_graph()
        loss = model.loss(*inputs, timestep, cache, mask)
        report['resumed_loss'] = float(loss.to_numpy(ttnn.float32).reshape(-1)[0])
        loss.backward(False)
        optimizer.step()
        context.reset_graph()
        observed = fingerprint_training_state(model.parameters, optimizer)
        report['fingerprinted_tensors'] = len(observed['tensors'])
        report['different_tensors'] = [name for name, value in expected['tensors'].items()
                                       if observed['tensors'].get(name) != value]
        (output / 'resumed_state.json').write_text(json.dumps(observed, indent=2))
        assert observed == expected, report['different_tensors'][:10]
        assert report['resumed_loss'] == parent['second_loss_uninterrupted']
        report['passed'] = True
        parent['functional_training_and_resume_passed'] = True
        parent['resume_gate_passed'] = True
        parent['passed'] = parent['gradient_gate_passed'] and parent['optimizer_gate_passed']
        parent['stage'] = 'complete' if parent['passed'] else 'gradient numerical gate remains open'
        (output / 'result.json').write_text(json.dumps(parent, indent=2))
    finally:
        context.reset_graph()
        ttml.close_device_mesh()
        report['device_session_seconds'] = time.monotonic() - start
        (output / 'resume_result.json').write_text(json.dumps(report, indent=2))
    path.unlink()
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
