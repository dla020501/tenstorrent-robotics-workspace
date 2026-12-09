"""Actual RDT2-VQ patch projection on NPU 5 through the patched SDK method.

Only this operator/layout stage is constructed: no 32-block native vision or
language model qualification is implied. The CPU Conv3d is an independent
oracle; raw pixel reordering/padding remains host preprocessing.
"""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ['TT_VISIBLE_DEVICES'] = '5'
os.environ['TT_METAL_RUNTIME_ROOT'] = '/workspace/repos/tt-metal'

import torch
import ttnn
import ttml
from safetensors import safe_open
from transformers import Qwen2_5_VLConfig
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VisionPatchEmbed

# The SDK and RDT2 both use a top-level models package. This verifier does not
# import RDT2 models; isolate the SDK's package resolution in this process.
sys.path.insert(0, '/workspace/repos/tt-metal')
from models.demos.qwen25_vl.tt.model import VisionTransformer
from models.demos.qwen25_vl.tt.model_config import VisionModelArgs
from models.demos.qwen25_vl.reference.functional import qwen2_5_vl_get_window_index


def device_handles():
    result = set()
    for fd in Path('/proc/self/fd').iterdir():
        if fd.exists():
            target = os.readlink(fd)
            if target.startswith('/dev/tenstorrent/'):
                result.add(int(Path(target).name))
    return sorted(result)


def main():
    torch.set_num_threads(4)
    root = Path('/data/s2/minseok/rdt2-assets/rdt2_vq')
    cfg = Qwen2_5_VLConfig.from_pretrained(root, local_files_only=True)
    vcfg = cfg.vision_config
    e = torch.load('outputs/tenstorrent/real_fixture/qwen_inputs.pt', weights_only=True)['samples'][0]
    pixels, grid = e['inputs']['pixel_values'], e['inputs']['image_grid_thw']
    with safe_open(root / 'model-00001-of-00004.safetensors', framework='pt', device='cpu') as file:
        weight = file.get_tensor('visual.patch_embed.proj.weight')
    reference = Qwen2_5_VisionPatchEmbed(patch_size=vcfg.patch_size, temporal_patch_size=vcfg.temporal_patch_size,
                    in_channels=vcfg.in_channels, embed_dim=vcfg.hidden_size).to(torch.bfloat16)
    reference.load_state_dict({'proj.weight': weight}, strict=True, assign=True)
    window, _ = qwen2_5_vl_get_window_index(grid, vcfg.window_size, vcfg.spatial_merge_size, vcfg.patch_size)
    merge = vcfg.spatial_merge_size**2
    padded = 2048 * ((pixels.shape[0] // 2048) + 1)
    with torch.no_grad():
        expected = reference(pixels).reshape(-1, merge, vcfg.hidden_size)[window].reshape(-1, vcfg.hidden_size)
        expected = torch.nn.functional.pad(expected, (0, 0, 0, padded - pixels.shape[0]))
    output = Path('outputs/tenstorrent/qwen_patch_device')
    output.mkdir(exist_ok=True)
    report = {'passed': False, 'pid': os.getpid(), 'restricted_pci_device': 5, 'sample_key': e['key'],
              'scope': 'Isolated real-checkpoint native patch projection and window layout; full native Qwen unqualified',
              'cpu_reference': 'Original Transformers Conv3d with BF16 trained weights',
              'thresholds': {'nrmse': 0.003, 'atol': 1e-3, 'rtol': 1/128},
              'sdk_source_sha256': hashlib.sha256(Path('/workspace/repos/tt-metal/models/demos/qwen25_vl/tt/model.py').read_bytes()).hexdigest(),
              'sdk_patch_sha256': hashlib.sha256(Path('tenstorrent/patches/qwen_native_patch_embed.patch').read_bytes()).hexdigest()}
    (output / 'result.json').write_text(json.dumps(report, indent=2))
    assert not device_handles(), device_handles()
    context = ttml.autograd.AutoContext.get_instance()
    start = time.monotonic()
    context.open_device([1, 1], [0])
    try:
        device = context.get_device()
        report['opened_device_files'] = device_handles()
        assert report['opened_device_files'] == [5]
        # Exercise only the actual SDK preparation methods to avoid allocating
        # the 32 unrelated vision blocks during an isolated projection check.
        args = object.__new__(VisionModelArgs)
        args.mesh_device, args.hf_config = device, cfg
        model = object.__new__(VisionTransformer)
        model.args = args
        native_weight = ttnn.from_torch(weight.reshape(vcfg.hidden_size, -1), dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(device))
        actual = model.prepare_pixel_input(pixels, window, native_weight, padded)
        observed = ttnn.to_torch(actual).float().reshape_as(expected)
        report['nrmse'] = ((observed-expected.float()).norm() / expected.float().norm()).item()
        report['max_abs'] = (observed-expected.float()).abs().max().item()
        report['shape'] = list(actual.shape)
        torch.save({'actual': observed, 'expected': expected, 'window_index': window}, output / 'evidence.pt')
        torch.testing.assert_close(observed, expected.float(), atol=1e-3, rtol=1/128)
        assert report['nrmse'] <= 0.003 and torch.count_nonzero(observed[pixels.shape[0]:]) == 0
        report['passed'] = True
    finally:
        context.reset_graph()
        ttml.close_device_mesh()
        report['device_session_seconds'] = time.monotonic() - start
        (output / 'result.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
