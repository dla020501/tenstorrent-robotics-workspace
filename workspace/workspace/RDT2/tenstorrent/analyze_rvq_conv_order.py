"""CPU-only independent original CNN inputs versus observed MKL PST ordering.

The six-row alignment-prefix recurrence is derived from the actually executed
MKL PST kernel, not fitted to token outputs. All original gates are retained.
"""
import hashlib
import json
from pathlib import Path

from tenstorrent.offline_devices import deny_npu_access

deny_npu_access()

import numpy as np
import torch
from safetensors import safe_open
from tenstorrent.analyze_rvq_affine_recurrence import operands


def main():
    torch.set_num_threads(4)
    base = Path('/data/s2/minseok/rdt2-assets')
    root = base / 'evidence/rvq_affine_arithmetic_audit'
    records = torch.load(root / 'reference.pt', weights_only=True, mmap=True)
    checked = []
    with safe_open(base / 'rvq/model.safetensors', framework='pt') as stream:
        for record in records:
            if record['kind'] != 'conv':
                continue
            w = stream.get_tensor(record['name'] + '.weight')
            b = stream.get_tensor(record['name'] + '.bias')
            p, bias, expected = operands(record, w, b)
            exact_products = p
            p = p.astype(np.float32)
            m = record['output'].shape[-1]
            selected = list(range(min(32, len(b)))) + ([1565] if len(b) > 1565 else [])
            prefix_rows = (-np.asarray(selected) * m) % 4
            prefix = (np.arange(m)[:, None] < prefix_rows[None, :])
            prefix &= (m >= prefix_rows + 4)[None, :]
            prefix = prefix.reshape(-1)
            value = bias.copy()
            if m in [12,24]:
                fused = np.broadcast_to((np.arange(m) < (16 if m==24 else m))[:,None],
                                        (m,len(selected))).reshape(-1)
                chunk = 128 if len(p)==256 else 192
                for start in range(0,len(p),chunk):
                    partial = np.zeros_like(bias)
                    sequential = value.copy()
                    for index in range(start,min(start+chunk,len(p))):
                        partial = (partial.astype(np.float64)+exact_products[index]).astype(np.float32)
                        sequential += p[index]
                    value = np.where(fused,value+partial,sequential)
            stop = len(p) // 8 * 8
            for index in range(0, stop if m<=6 else 0, 8):
                first = value.copy()
                for offset in range(4):
                    first += p[index + offset]
                sequential = first.copy()
                for offset in range(4, 8):
                    sequential += p[index + offset]
                if prefix.any():
                    second = p[index + 4] + p[index + 5]
                    second += p[index + 6]
                    second += p[index + 7]
                    value = np.where(prefix, first + second, sequential)
                else:
                    value = sequential
            for index in range(stop if m<=6 else len(p), len(p)):
                value += p[index]
            equal = value.view(np.uint32) == expected.view(np.uint32)
            result = {'case': record['case'], 'name': record['name'], 'rows': m,
                      'input_channels': int(w.shape[1]), 'kernel_width': int(w.shape[2]),
                      'outputs': int(w.shape[0]), 'values': int(equal.size),
                      'bitwise_exact_values': int(equal.sum()), 'passed': bool(equal.all()),
                      'maximum_absolute_error': float(np.max(np.abs(value - expected)))}
            checked.append(result)
            if not result['passed']:
                print(json.dumps(result), flush=True)
    qualified = [r for r in checked if r['rows'] <= 6]
    paths = [Path(__file__), root / 'reference.pt', base / 'rvq/model.safetensors',
             Path('tenstorrent/analyze_rvq_affine_recurrence.py')]
    report = {'scope': __doc__, 'audit_completed': True,
              'cpu_process_npu_access_denied': True, 'npu_executions': 0,
              'all_convolution_records': len(checked),
              'all_convolution_records_passed': sum(r['passed'] for r in checked),
              'three_and_six_row_records': len(qualified),
              'three_and_six_row_records_passed': sum(r['passed'] for r in qualified),
              'three_and_six_row_values': sum(r['values'] for r in qualified),
              'records': checked,
              'source_sha256': {str(p): hashlib.file_digest(p.open('rb'), 'sha256').hexdigest()
                                for p in paths}}
    (root / 'conv_order_cpu_zen_validation.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k not in ['records', 'source_sha256', 'scope']}), flush=True)


if __name__ == '__main__':
    main()
