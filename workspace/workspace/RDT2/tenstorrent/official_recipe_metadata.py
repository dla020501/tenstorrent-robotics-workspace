"""Match the pinned trainer's Qwen buffers after model.to(BF16).

Transformers4.51.3 rounds the vision inverse frequencies, position products
and sin/cos to BF16. Language frequencies round BF16 before FP32 products.
These nonlearned host metadata calculations differ from the inference setup
that leaves loaded rotary buffers in FP32.
"""
import torch
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLRotaryEmbedding, Qwen2_5_VLVisionRotaryEmbedding
from transformers.vision_utils import get_vision_position_ids
from tenstorrent.qwen_metadata import prepare_metadata


def prepare_official_metadata(config,raw):
    text,vision=prepare_metadata(config,raw)
    rotary=Qwen2_5_VLRotaryEmbedding(config.text_config).to(dtype=torch.bfloat16)
    text['cos'],text['sin']=rotary(torch.empty((),dtype=torch.bfloat16),text['position_ids'])
    cfg=config.vision_config
    inv_freq=Qwen2_5_VLVisionRotaryEmbedding(cfg).inv_freq.bfloat16()
    positions=get_vision_position_ids(raw['image_grid_thw'],cfg.spatial_merge_size)
    angles=positions.bfloat16()[...,None]*inv_freq
    assert angles.dtype==torch.bfloat16
    for name,value in [('cos',angles.cos()),('sin',angles.sin())]:
        half=torch.cat([value[:,0],value[:,1]],dim=-1)
        value=torch.cat([half,half],dim=-1)
        vision[name]=value.reshape(-1,cfg.spatial_merge_size**2,value.shape[-1])[vision['window_index']].reshape_as(value)
    return text,vision
