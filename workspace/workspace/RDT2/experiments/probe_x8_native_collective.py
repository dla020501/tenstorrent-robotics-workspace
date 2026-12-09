"""Small, isolated native collective probe on the explicitly allowed x8 devices."""
import os
os.environ['TT_VISIBLE_DEVICES'] = '13,21'
os.environ['TT_METAL_RUNTIME_ROOT'] = '/workspace/repos/tt-metal'

from pathlib import Path
import json
import time
import torch
import ttnn
import ttml


def main():
    root = Path('/data/s2/minseok/rdt2-assets/evidence/rdt2_x8_parallel_20261118')
    torch.set_num_threads(2)
    for physical in [13, 21]:
        pci = (Path('/sys/class/tenstorrent') / f'tenstorrent!{physical}').resolve().parent.parent
        assert int((pci / 'current_link_width').read_text()) == 8
    print('opening x8-only mesh [13,21]', flush=True)
    ttml.open_device_mesh(ttml.Mesh((1, 2), ('unused', 'dp')), (0, 1))
    device = ttml.autograd.AutoContext.get_instance().get_device()
    opened = sorted({int(Path(os.path.realpath(fd)).name) for fd in Path('/proc/self/fd').iterdir()
        if os.path.realpath(fd).startswith('/dev/tenstorrent/')})
    assert opened == [13, 21], opened
    print('opened', opened, flush=True)
    mapper = ttml.core.distributed.shard_tensor_to_mesh_mapper(device, 0, 1)
    values = torch.stack([torch.ones(1, 32, 32), torch.full((1, 32, 32), 3.)])
    tensor = ttml.autograd.Tensor.from_numpy(values.numpy(), ttnn.TILE_LAYOUT, ttnn.float32, mapper)
    native = tensor.get_value(ttml.autograd.PreferredPrecision.NATIVE)
    print('distributed shape', native.shape, flush=True)
    started = time.monotonic()
    total = ttml.core.distributed.all_reduce(native, 1)
    ttnn.synchronize_device(device)
    outputs = [ttnn.to_torch(value).float() for value in ttnn.get_device_tensors(total)]
    assert len(outputs) == 2 and all(torch.equal(value, torch.full_like(value, 4.)) for value in outputs)
    report = {'success': True, 'opened_PCI': opened, 'seconds': time.monotonic()-started,
        'input_per_device': [1., 3.], 'all_reduce_sum_per_device': [float(value.flatten()[0]) for value in outputs]}
    (root / 'native_collective_probe.json').write_text(json.dumps(report, indent=2))
    ttml.close_device_mesh()
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
