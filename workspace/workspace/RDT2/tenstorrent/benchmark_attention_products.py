"""Compare direct products with the preserved pre-change broadcast program.

This is a warm single-product latency measurement, including Python dispatch
and synchronization. It is not a model-wide inference/training benchmark.
"""
import hashlib
import importlib.util
import json
import os
import statistics
import time
from pathlib import Path

os.environ['TT_VISIBLE_DEVICES'] = '5'
os.environ['TT_METAL_RUNTIME_ROOT'] = '/workspace/repos/tt-metal'

import torch
import ttnn
from tenstorrent.native_program import NativeProgram
from tenstorrent.ttml_attention import matmul_sfpu
from tenstorrent.verify_fusion_device import device_handles


def main():
    torch.set_num_threads(4)
    torch.manual_seed(20261104)
    source = Path('/data/s2/minseok/rdt2-assets/evidence/pre_direct_attention_sources/ttml_attention.py')
    spec = importlib.util.spec_from_file_location('broadcast_attention_reference', source)
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    programs = {(rows,width): NativeProgram(Path('outputs/tenstorrent/fusion_compile') / f'fp32_row_dot_{rows}_{width}.json')
                for rows,width in [(8192,128),(106496,128),(32768,416)]}
    output = Path('outputs/tenstorrent/attention_product_benchmark')
    output.mkdir(exist_ok=True)
    report = {'passed': False, 'pid': os.getpid(), 'restricted_pci_device': 5,
              'scope': 'warm product wall time including host dispatch and device synchronization; no model-wide speedup claim',
              'baseline_source': str(source), 'baseline_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
              'source_sha256': {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in [Path('tenstorrent/ttml_attention.py'), Path('tenstorrent/sfpu_linear.py'),
                             *sorted(Path('tenstorrent/kernels').glob('sfpu_linear_*.cpp'))]}, 'cases': []}
    assert not device_handles(), device_handles()
    device = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1,1), physical_device_ids=[0])
    try:
        report['opened_device_files'] = device_handles()
        assert report['opened_device_files'] == [5]
        for m,n,k in [(32,32,128),(32,416,128),(32,128,416)]:
            x, w = torch.randn(1,8,m,k), torch.randn(1,8,n,k)
            expected = x @ w.transpose(-1,-2)
            a,b = [ttnn.from_torch(value,dtype=ttnn.float32,layout=ttnn.TILE_LAYOUT,device=device) for value in [x,w]]
            record = {'m': m, 'n': n, 'k': k, 'heads': 8,
                      'removed_expanded_operand_bytes': 2*8*m*n*k*4, 'implementations': {}}
            for name, implementation in [('broadcast',old.matmul_sfpu),('direct',matmul_sfpu)]:
                result = implementation(a,b,programs,transpose_b=True)
                actual = ttnn.to_torch(result).float()
                torch.testing.assert_close(actual,expected,atol=3e-5,rtol=3e-4)
                samples = []
                for _ in range(5):
                    ttnn.synchronize_device(device)
                    start = time.perf_counter()
                    result = implementation(a,b,programs,transpose_b=True)
                    ttnn.synchronize_device(device)
                    samples.append(time.perf_counter()-start)
                record['implementations'][name] = {'seconds': samples, 'median_seconds': statistics.median(samples),
                    'nrmse': ((actual-expected).norm()/expected.norm()).item()}
            record['median_speedup'] = (record['implementations']['broadcast']['median_seconds'] /
                                       record['implementations']['direct']['median_seconds'])
            report['cases'].append(record)
            (output/'result.json').write_text(json.dumps(report,indent=2))
        report['passed'] = True
    finally:
        ttnn.close_mesh_device(device)
        (output/'result.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    main()
