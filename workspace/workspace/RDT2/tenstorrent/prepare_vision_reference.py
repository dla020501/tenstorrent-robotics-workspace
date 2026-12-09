"""Pinned RDT2-VQ full vision forward/VJP and nonlearned image metadata.

CPU reference/preparation only. The native vision graph does not call this
model, transfer its learned activations, or use its outputs as a fallback.
"""
import hashlib
import json
from pathlib import Path

from tenstorrent.offline_devices import deny_npu_access

deny_npu_access()

import torch
from safetensors import safe_open
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import Qwen2_5_VLConfig
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VisionTransformerPretrainedModel
from transformers.vision_utils import get_vision_attention_seqlens, get_vision_position_ids, get_vision_window_index


def capture_block(module, inputs, output):
    module.observed = output
    output.retain_grad()


def main(dtype=torch.bfloat16):
    torch.set_num_threads(4)
    torch.manual_seed(20261104)
    root = Path('/data/s2/minseok/rdt2-assets/rdt2_vq')
    assert dtype in (torch.bfloat16,torch.float32)
    output = Path('/data/s2/minseok/rdt2-assets/evidence')/('qwen_vision_reference_original' if dtype==torch.bfloat16 else 'qwen_vision_reference_fp32')
    output.mkdir(exist_ok=True)
    cfg = Qwen2_5_VLConfig.from_pretrained(root, local_files_only=True).vision_config
    cfg._attn_implementation = 'sdpa'
    index = json.loads((root/'model.safetensors.index.json').read_text())['weight_map']
    weights = {}
    for shard in sorted({v for k,v in index.items() if k.startswith('visual.')}):
        with safe_open(root/shard,framework='pt',device='cpu') as stream:
            for key in stream.keys():
                if key.startswith('visual.'):
                    weights[key.removeprefix('visual.')] = stream.get_tensor(key)
    model = Qwen2_5_VisionTransformerPretrainedModel(cfg).to(dtype).eval()
    model.load_state_dict({name:value.to(dtype) for name,value in weights.items()},strict=True,assign=True)
    # from_pretrained(dtype=BF16) retains this nonpersistent buffer in FP32.
    # Module.bfloat16() alone rounded it, changing the original RoPE angles.
    model.rotary_pos_emb = type(model.rotary_pos_emb)(cfg)
    for block in model.blocks:
        block.register_forward_hook(capture_block)
    e = torch.load('outputs/tenstorrent/real_fixture/qwen_inputs.pt',weights_only=True,map_location='cpu')['samples'][0]
    pixels = e['inputs']['pixel_values'].bfloat16().to(dtype).requires_grad_()
    grid = e['inputs']['image_grid_thw']
    window,cu_window = get_vision_window_index(grid,cfg.spatial_merge_size,cfg.window_size,cfg.patch_size)
    cu_full,_ = get_vision_attention_seqlens(grid,cfg)
    positions = get_vision_position_ids(grid,cfg.spatial_merge_size)
    cos,sin = model.rotary_pos_emb(pixels,positions)
    cos,sin = [model.permute_input_for_window_attn(x,window,pixels.shape[0]) for x in [cos,sin]]
    with sdpa_kernel(SDPBackend.MATH):
        expected = model(pixels,grid).pooler_output
        seed = (torch.randn_like(expected.float())/expected.numel()**0.5).bfloat16().to(dtype)
        expected.backward(seed)
    gradients = {name:p.grad for name,p in model.named_parameters()}
    assert all(value is not None and torch.isfinite(value).all() for value in gradients.values())
    assert expected.shape == (378,3584) and len(model.blocks) == 32
    torch.save({'sample_key':e['key'],'pixel_values':pixels.detach(),'grid_thw':grid,
                'window_index':window,'cu_window_seqlens':cu_window,'cu_seqlens':cu_full,
                'cos':cos,'sin':sin,'expected':expected.detach(),'seed':seed,
                'pixel_grad':pixels.grad,'gradients':gradients,
                'block_outputs':[block.observed.detach() for block in model.blocks],
                'block_seeds':[block.observed.grad for block in model.blocks]},output/'evidence.pt')
    report = {'npu_executions':0,'passed':True,'sample_key':e['key'],'checkpoint_revision':'ec7e7f3aa4259224481c3cbd5816cc3f35354bec',
              'reference':f'Original full 32-block Transformers {dtype} vision model; SDPA Math',
              'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'rotary_inv_freq_dtype':str(model.rotary_pos_emb.inv_freq.dtype),
              'gradient_tensors':len(gradients),'parameters':sum(p.numel() for p in model.parameters()),
              'expected_shape':list(expected.shape),'torch_version':torch.__version__,
              'evidence_path':str(output/'evidence.pt'),
              'evidence_sha256':hashlib.file_digest((output/'evidence.pt').open('rb'),'sha256').hexdigest()}
    (output/'result.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    main()
