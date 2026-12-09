"""Capture exact Transformers4.51.3 rotary metadata, CPU only."""
from tenstorrent.offline_devices import deny_npu_access
deny_npu_access()

import torch
from pathlib import Path
from types import SimpleNamespace
from transformers import Qwen2_5_VLConfig
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
    Qwen2_5_VLForConditionalGeneration,Qwen2_5_VLRotaryEmbedding,
    Qwen2_5_VisionRotaryEmbedding,Qwen2_5_VisionTransformerPretrainedModel,
)


def main():
    torch.set_num_threads(4)
    root=Path('/data/s2/minseok/rdt2-assets/evidence/official_recipe_20261116')
    config=Qwen2_5_VLConfig.from_pretrained('/data/s2/minseok/rdt2-assets/rdt2_vq',local_files_only=True)
    cfg=config.vision_config;raw=torch.load(root/'inputs/batch_000000001.pt',weights_only=True,mmap=True)['raw']
    vision=SimpleNamespace(spatial_merge_size=cfg.spatial_merge_size,spatial_merge_unit=cfg.spatial_merge_size**2,
        patch_size=cfg.patch_size,window_size=cfg.window_size,
        rotary_pos_emb=Qwen2_5_VisionRotaryEmbedding(cfg.hidden_size//cfg.num_heads//2).to(dtype=torch.bfloat16))
    rotary=Qwen2_5_VLRotaryEmbedding(config).to(dtype=torch.bfloat16);cases=[]
    for sample in [0,17,63]:
        ids=raw['input_ids'][sample:sample+1,raw['attention_mask'][sample].bool()]
        grid=raw['image_grid_thw'][sample:sample+1]
        positions,_=Qwen2_5_VLForConditionalGeneration.get_rope_index(SimpleNamespace(config=config),ids,grid,attention_mask=torch.ones_like(ids))
        cos,sin=rotary(torch.empty((),dtype=torch.bfloat16),positions)
        sections=config.rope_scaling['mrope_section']*2
        cos,sin=[torch.cat([m[i%3] for i,m in enumerate(v.split(sections,dim=-1))],dim=-1) for v in [cos,sin]]
        angles=Qwen2_5_VisionTransformerPretrainedModel.rot_pos_emb(vision,grid)
        window,cu=Qwen2_5_VisionTransformerPretrainedModel.get_window_index(vision,grid)
        window=torch.tensor(window);angles=angles.reshape(-1,vision.spatial_merge_unit,angles.shape[-1])[window].reshape_as(angles)
        angles=torch.cat([angles,angles],dim=-1)
        cases.append({'sample':sample,'raw':{'input_ids':ids,'attention_mask':torch.ones_like(ids),'image_grid_thw':grid,'mm_token_type_ids':(ids==config.image_token_id).long()},
            'positions':positions,'text_cos':cos,'text_sin':sin,'vision_cos':angles.cos(),'vision_sin':angles.sin(),
            'window':window,'cu_window':torch.unique_consecutive(torch.tensor(cu,dtype=torch.int32))})
    torch.save(cases,root/'official_rotary_reference.pt')
    print('saved three actual-input CPU4.51.3 BF16-buffer rotary references',flush=True)


if __name__=='__main__':main()
