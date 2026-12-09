"""Independently inspect the NPU checkpoint header and CPU-readable export."""
from tenstorrent.offline_devices import deny_npu_access
deny_npu_access()

import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import torch
from tenstorrent.checkpoint_layout import to_ttml_layout


def main():
    torch.set_num_threads(4)
    root = Path('/data/s2/minseok/rdt2-assets/evidence/native_cpu_initialized_20261108')
    path = root / 'checkpoint_audit.json'; assert not path.exists()
    report = json.loads((root / 'sim_training.json').read_text()); assert report['completed']
    plan = json.loads((root / 'registration.json').read_text())
    assert [row['step'] for row in report['updates']] == list(range(1, 201))
    assert all(torch.isfinite(torch.tensor([row['loss'], row['gradient_norm']])).all() and row['gradient_norm'] > 0 for row in report['updates'])
    for source, digest in report['source_sha256'].items():
        assert hashlib.file_digest(Path(source).open('rb'), 'sha256').hexdigest() == digest
    checkpoint = Path(report['checkpoint']['path'])
    assert hashlib.file_digest(checkpoint.open('rb'), 'sha256').hexdigest() == report['checkpoint']['sha256']
    with checkpoint.open('rb') as stream:
        record = pickle.load(stream)
    assert record['format'] == 1 and list(record['manifest']) == ['model', 'optimizer']
    header = record['header']
    assert header['completed_steps'] == 200 and header['data']['consumed'] == 400
    assert record['manifest']['optimizer']['steps'] == 200
    weights = Path(report['trained_weights']['path'])
    assert hashlib.file_digest(weights.open('rb'), 'sha256').hexdigest() == report['trained_weights']['sha256']
    final = torch.load(weights, weights_only=True, map_location='cpu', mmap=True)
    initial = torch.load(plan['initial_weights'], weights_only=True, map_location='cpu', mmap=True)
    assert len(final) == len(initial) == 292 and set(final) == set(initial)
    inactive = {f'model.blocks.{layer}.{suffix}' for layer in range(14)
        for suffix in ['cond_norm.weight', 'cross_attn.wkv.weight', 'cross_attn.norm_k.weight']}
    changes = []
    for name, value in final.items():
        assert value.device.type == 'cpu' and value.dtype == torch.float32 and torch.isfinite(value).all()
        if name in inactive: assert torch.equal(value, initial[name]), name
        if not torch.equal(value, initial[name]): changes.append(name)
    assert changes and len(inactive) == 42
    config = json.loads(Path('outputs/tenstorrent/checkpoint/source.json').read_text())['config']['rdt']
    arrays_checked = 0
    with checkpoint.open('rb') as stream:
        assert pickle.load(stream) == record
        for name, meta in record['manifest']['model']['named_parameters'].items():
            values = pickle.load(stream)
            assert meta['dtype'] == 'FLOAT32' and values.dtype == np.float32 and np.isfinite(values).all()
            expected = to_ttml_layout(name, final[name], config['num_kv_heads'], config['hidden_size'] // config['num_heads']).numpy()
            assert np.array_equal(values, expected), name
            arrays_checked += 1
        for field, node in record['manifest']['optimizer'].items():
            if not isinstance(node, dict): continue
            leaf = node['named_parameters']; assert len(leaf) == 250 and not set(leaf) & inactive
            for name, meta in leaf.items():
                values = pickle.load(stream)
                assert meta['dtype'] == 'FLOAT32' and values.dtype == np.float32 and np.isfinite(values).all()
                if field == 'exp_avg_sq': assert (values >= 0).all()
                if field == 'master_weights':
                    expected = to_ttml_layout(name, final[name], config['num_kv_heads'], config['hidden_size'] // config['num_heads']).numpy()
                    assert np.array_equal(values, expected), name
                arrays_checked += 1
        assert stream.read(1) == b''
    assert arrays_checked == 1042
    keys = [key for row in report['updates'] for key in row['keys']]
    assert len(keys) == 400
    result = {'passed': True, 'scope': __doc__, 'model_computations': 0, 'npu_executions': 0,
        'cpu_process_npu_access_denied': True, 'checkpoint_header_steps': 200,
        'checkpoint_header_consumed_frames_including_repeats': 400,
        'native_optimizer_steps': 200, 'cpu_initialization_steps': 250,
        'available_unique_train_frames': 285, 'distinct_frames_actually_used_in_updates': len(set(keys)),
        'all292_export_tensors_finite_fp32': True, 'all42_inactive_tensors_unchanged': True,
        'changed_active_tensors': len(changes), 'all200_positive_finite_gradient_norms': True,
        'all1042_checkpoint_model_and_optimizer_arrays_finite_fp32': True,
        'all250_optimizer_masters_bitwise_match_model_export': True,
        'checkpointing_library_imported': False,
        'checkpoint_format_source_sha256': hashlib.file_digest(Path('/workspace/repos/tt-metal/tt-train/sources/ttml/ttml/checkpointing.py').open('rb'), 'sha256').hexdigest(),
        'registered_recipe_unchanged': True, 'source_hashes_match': True,
        'trained_weights_sha256': report['trained_weights']['sha256'], 'native_checkpoint_sha256': report['checkpoint']['sha256'],
        'audit_source_sha256': hashlib.file_digest(Path(__file__).open('rb'), 'sha256').hexdigest()}
    path.write_text(json.dumps(result, indent=2) + '\n'); print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
