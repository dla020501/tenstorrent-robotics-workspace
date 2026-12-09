"""Nonlearned host metadata for the fixed RDT2 single-image input shape."""
import torch
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
    Qwen2_5_VLRotaryEmbedding, Qwen2_5_VLVisionRotaryEmbedding,
)
from transformers.vision_utils import get_vision_attention_seqlens, get_vision_position_ids, get_vision_window_index


def prepare_metadata(config,raw,language_dtype=torch.bfloat16,vision_dtype=torch.bfloat16):
    assert language_dtype in (torch.bfloat16,torch.float32)
    ids,grid = raw['input_ids'],raw['image_grid_thw']
    assert ids.ndim == 2 and ids.shape[0] == 1 and 384 < ids.shape[1] <= 448
    assert tuple(grid.shape) == (1,3)
    assert int(grid[0,0]) == 1 and bool(raw['attention_mask'].all())
    cfg = config.vision_config
    locations = (ids[0] == config.image_token_id).nonzero().flatten()
    start,end = int(locations[0]),int(locations[-1])+1
    height,width = (grid[0,1:]//cfg.spatial_merge_size).tolist()
    assert locations.numel() == end-start == height*width
    assert torch.equal(raw['mm_token_type_ids'],(ids == config.image_token_id).long())
    positions = torch.zeros(3,1,ids.shape[-1],dtype=torch.long)
    positions[:,:, :start] = torch.arange(start)
    positions[0,0,start:end] = start
    positions[1,0,start:end] = torch.arange(height).repeat_interleave(width)+start
    positions[2,0,start:end] = torch.arange(width).repeat(height)+start
    positions[:,:,end:] = torch.arange(ids.shape[-1]-end)+start+max(height,width)
    dummy = torch.empty((),dtype=language_dtype)
    cos,sin = Qwen2_5_VLRotaryEmbedding(config.text_config)(dummy,positions)
    text = {'raw_inputs':raw,'position_ids':positions,'cos':cos,'sin':sin}
    window,cu_window = get_vision_window_index(grid,cfg.spatial_merge_size,cfg.window_size,cfg.patch_size)
    cu_full,_ = get_vision_attention_seqlens(grid,cfg)
    vision_positions = get_vision_position_ids(grid,cfg.spatial_merge_size)
    rotations = Qwen2_5_VLVisionRotaryEmbedding(cfg)(torch.empty((),dtype=vision_dtype),vision_positions)
    cos,sin = [value.reshape(-1,cfg.spatial_merge_size**2,value.shape[-1])[window].reshape_as(value)
               for value in rotations]
    vision = {'window_index':window,'cu_window_seqlens':cu_window,'cu_seqlens':cu_full,'cos':cos,'sin':sin}
    return text,vision
