"""Bounded checks of the direct parallel SFPU linear kernel on NPU 5."""
import hashlib
import json
import os
import time
from pathlib import Path

os.environ['TT_VISIBLE_DEVICES'] = '5'
os.environ['TT_METAL_RUNTIME_ROOT'] = '/workspace/repos/tt-metal'
os.environ['TT_METAL_WATCHER'] = '1'

import torch
import ttnn
from tenstorrent.sfpu_linear import linear
from tenstorrent.verify_fusion_device import device_handles


def main():
    torch.set_num_threads(4)
    torch.manual_seed(20261104)
    cases = []
    for m,n,k,bias in [(1,32,32,False), (28,64,128,True), (32,128,1024,True), (33,20,288,False),
                       (1,32,2048,True), (1,32,9216,False), (1,4096,256,True)]:
        x = torch.randn(1,1,m,k).bfloat16()
        w = torch.randn(1,1,n,k).bfloat16()
        b = torch.randn(1,1,1,n).bfloat16() if bias else None
        expected = torch.nn.functional.linear(x, w.reshape(n,k), b.reshape(n) if b is not None else None)
        cases.append((x,w,b,expected))
    for m,n,k in [(32,32,128), (32,416,128), (32,128,416), (416,128,32), (128,32,416)]:
        x = torch.randn(1,8,m,k)
        w = torch.randn(1,8,n,k)
        cases.append((x,w,None,x @ w.transpose(-1,-2)))
    output = Path('outputs/tenstorrent/sfpu_linear_device/batched_fp32')
    output.mkdir(exist_ok=True)
    report = {'passed': False, 'pid': os.getpid(), 'restricted_pci_device': 5, 'watcher_enabled': True,
              'source_sha256': {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in [Path('tenstorrent/sfpu_linear.py'), *sorted(Path('tenstorrent/kernels').glob('sfpu_linear_*.cpp'))]},
              'thresholds': {'bfloat16': {'nrmse': 0.001, 'atol': 1e-5, 'rtol': 1/128},
                             'float32': {'nrmse': 2e-5, 'atol': 3e-5, 'rtol': 3e-4}}, 'cases': []}
    (output / 'result.json').write_text(json.dumps(report, indent=2))
    assert not device_handles(), device_handles()
    start = time.monotonic()
    device = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1,1), physical_device_ids=[0])
    try:
        report['opened_device_files'] = device_handles()
        assert report['opened_device_files'] == [5]
        for x,w,b,expected in cases:
            report['executing_shape'] = [x.shape[-2],w.shape[-2],x.shape[-1]]
            (output / 'result.json').write_text(json.dumps(report, indent=2))
            print('executing', report['executing_shape'], flush=True)
            kind = 'bfloat16' if x.dtype == torch.bfloat16 else 'float32'
            dtype = ttnn.bfloat16 if kind == 'bfloat16' else ttnn.float32
            nx, nw = [ttnn.from_torch(value, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device) for value in [x,w]]
            nb = ttnn.from_torch(b, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device) if b is not None else None
            actual = ttnn.to_torch(linear(nx,nw,nb)).float()
            record = {'shape': [x.shape[-2],w.shape[-2],x.shape[-1]], 'bias': b is not None,
                      'dtype': kind, 'batch_heads': list(x.shape[:-2]),
                      'nrmse': ((actual-expected.float()).norm()/expected.float().norm()).item(),
                      'max_abs': (actual-expected.float()).abs().max().item()}
            report['cases'].append(record)
            torch.save({'x': x, 'weight': w, 'bias': b, 'expected': expected, 'actual': actual}, output / f'case_{len(report["cases"])}.pt')
            (output / 'result.json').write_text(json.dumps(report, indent=2))
            thresholds = report['thresholds'][kind]
            torch.testing.assert_close(actual, expected.float(), atol=thresholds['atol'], rtol=thresholds['rtol'])
            assert record['nrmse'] <= thresholds['nrmse']
        report['passed'] = True
    finally:
        ttnn.close_mesh_device(device)
        report['device_session_seconds'] = time.monotonic()-start
        (output / 'result.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
