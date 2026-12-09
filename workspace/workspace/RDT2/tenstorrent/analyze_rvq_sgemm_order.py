"""CPU-only ordering probes at the original six-row RVQ convolution geometry.

These probes attribute arithmetic differences; they do not replace the original
encoder gate or provide a CPU fallback for native execution.
"""
import hashlib
import json
from pathlib import Path

from tenstorrent.offline_devices import deny_npu_access

deny_npu_access()

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open


def main():
    torch.set_num_threads(4)
    base = Path('/data/s2/minseok/rdt2-assets')
    root = base / 'evidence/rvq_affine_arithmetic_audit'
    source = root / 'reference.pt'
    records = torch.load(source, weights_only=True, mmap=True)
    record = next(r for r in records if
                  r['name'] == 'pos_vqvae.encoder.down_3.block_1.conv2')
    with safe_open(base / 'rvq/model.safetensors', framework='pt') as stream:
        weight = stream.get_tensor(record['name'] + '.weight')
        bias = stream.get_tensor(record['name'] + '.bias')
    m = record['output'].shape[-1]
    n = weight.shape[0]
    k = weight.shape[1] * weight.shape[2]
    cols = F.pad(record['input'], (1, 1))[0].unfold(-1, 3, 1)
    cols = cols.permute(1, 0, 2).reshape(m, k).T.contiguous().T
    expected = record['output'][0].T
    out = torch.empty(n, m).T
    thread_cases = []
    for threads in [1, 2, 4, 8]:
        torch.set_num_threads(threads)
        torch.addmm(bias, cols, weight.reshape(n, k).T, out=out)
        equal = out.view(torch.int32) == expected.view(torch.int32)
        thread_cases.append({'threads': threads, 'exact_values': int(equal.sum()),
                             'values': out.numel(),
                             'maximum_absolute_error': float((out - expected).abs().max())})
    torch.set_num_threads(4)
    selected = list(range(32)) + [1565]
    products = (cols.numpy()[:, None, :].astype(np.float64) *
                weight[selected].reshape(len(selected), k).numpy()[None].astype(np.float64))
    products = products.astype(np.float32)
    target = expected[:, selected].contiguous().numpy()
    orders = {'forward': np.arange(k), 'reverse': np.arange(k)[::-1],
              'reverse_channels': np.arange(k).reshape(-1, 3)[::-1].reshape(-1),
              'reverse_kernel': np.arange(k).reshape(-1, 3)[:, ::-1].reshape(-1),
              'kernel_then_channel': np.arange(k).reshape(-1, 3).T.reshape(-1)}
    recurrence_cases = []
    for name, order in orders.items():
        value = np.broadcast_to(bias[selected].numpy(), target.shape).copy()
        for index in order:
            value += products[:, :, index]
        equal = value.view(np.uint32) == target.view(np.uint32)
        recurrence_cases.append({'order': name, 'exact_values': int(equal.sum()),
                                 'values': int(equal.size),
                                 'equal_per_row': equal.sum(axis=1).tolist(),
                                 'maximum_absolute_error': float(np.max(np.abs(value - target)))})
    value = np.broadcast_to(bias[selected].numpy(), target.shape).copy()
    prefix = (np.arange(m)[:, None] < 2) & (np.asarray(selected)[None, :] % 2 == 1)
    for index in range(0, k, 8):
        first = value.copy()
        for offset in range(4):
            first += products[:, :, index + offset]
        second = products[:, :, index + 4] + products[:, :, index + 5]
        second += products[:, :, index + 6]
        second += products[:, :, index + 7]
        sequential = first.copy()
        for offset in range(4, 8):
            sequential += products[:, :, index + offset]
        value = np.where(prefix, second + first, sequential)
    equal = value.view(np.uint32) == target.view(np.uint32)
    recurrence_cases.append({'order': 'observed_mkl_pst_prefix_8',
                             'exact_values': int(equal.sum()), 'values': int(equal.size),
                             'equal_per_row': equal.sum(axis=1).tolist(),
                             'maximum_absolute_error': float(np.max(np.abs(value - target)))})
    x = torch.empty(k, m).T
    w = torch.ones(n, k)
    zero_bias = torch.zeros(n)
    cancellation_cases = []
    for step in [1, 2, 3, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048]:
        for values in [(2**25, -(2**25), 1), (1, 2**25, -(2**25))]:
            x.zero_()
            for index, value in zip([0, step, 2 * step], values):
                x[:, index] = value
            torch.addmm(zero_bias, x, w.T, out=out)
            cancellation_cases.append({'positions': [0, step, 2 * step],
                                       'input_values': list(values),
                                       'even_output': out[:, 0].tolist(),
                                       'odd_output': out[:, 1].tolist(),
                                       'unique_outputs': torch.unique(out).tolist()})
    paths = [Path(__file__), source, base / 'rvq/model.safetensors']
    report = {'scope': __doc__, 'cpu_process_npu_access_denied': True,
              'npu_executions': 0, 'shape': [m, n, k], 'case': record['case'],
              'thread_cases': thread_cases, 'recurrence_cases': recurrence_cases,
              'cancellation_cases': cancellation_cases,
              'source_sha256': {str(p): hashlib.file_digest(p.open('rb'), 'sha256').hexdigest()
                                for p in paths}}
    (root / 'sgemm_order_probe.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: v for k, v in report.items()
                      if k not in ['source_sha256', 'scope']}, indent=2), flush=True)


if __name__ == '__main__':
    main()
