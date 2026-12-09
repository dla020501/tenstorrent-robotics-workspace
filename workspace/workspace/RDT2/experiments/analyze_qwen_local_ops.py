"""Evaluate CPU operators on recorded native inputs, excluding propagated drift."""
from tenstorrent.offline_devices import deny_npu_access
deny_npu_access()
import json
from pathlib import Path
import torch
from transformers import Qwen2_5_VLForConditionalGeneration


def compare(rows,name,actual,expected):
    a,b=actual.float().reshape(-1),expected.float().reshape(-1)
    rows.append({'name':name,'nrmse':float((a.double()-b.double()).norm()/b.double().norm()),
        'max_abs':float((a-b).abs().max()),'exact_fraction':float((a==b).float().mean())})


def main():
    torch.set_num_threads(16)
    assets=Path('/data/s2/minseok/rdt2-assets');root=assets/'evidence/qwen_repair_20261112'
    d=torch.load(root/'native_trace.pt',weights_only=True);c=torch.load(root/'cpu_trace.pt',weights_only=True)
    model=Qwen2_5_VLForConditionalGeneration.from_pretrained(assets/'rdt2_vq',local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='sdpa').eval().requires_grad_(False)
    rows=[]
    with torch.inference_mode():
        for prefix,module in [('visual.blocks.0',model.visual.blocks[0])]:
            x=d['visual.patch_embed'].bfloat16()
            compare(rows,prefix+'.norm1',d[prefix+'.norm1'],module.norm1(x))
            y=d[prefix+'.norm1'].bfloat16().reshape(-1,1280)
            compare(rows,prefix+'.attn.qkv',d[prefix+'.attn.qkv'],module.attn.qkv(y))
            residual=(x+d[prefix+'.attn.proj'].reshape_as(x).bfloat16())
            compare(rows,prefix+'.norm2',d[prefix+'.norm2'],module.norm2(residual))
            y=d[prefix+'.norm2'].bfloat16().reshape(-1,1280)
            for name in ['gate_proj','up_proj']:compare(rows,prefix+'.mlp.'+name,d[prefix+'.mlp.'+name],getattr(module.mlp,name)(y))
            gate=d[prefix+'.mlp.gate_proj'].bfloat16().reshape(-1,module.mlp.gate_proj.out_features)
            up=d[prefix+'.mlp.up_proj'].bfloat16().reshape_as(gate)
            compare(rows,prefix+'.mlp.down_proj',d[prefix+'.mlp.down_proj'],module.mlp.down_proj(torch.nn.functional.silu(gate)*up))
        fixture=torch.load(assets/'evidence/real_training_math_20261112/failure_cpu.pt',weights_only=True)
        ids=fixture['item']['raw_inputs']['input_ids'];x=model.model.embed_tokens(ids)
        features=d['visual.merger'].bfloat16();locations=(ids[0]==model.config.image_token_id).nonzero().flatten()
        x[0,locations]=features[:len(locations)]
        mod=model.model.layers[0];prefix='model.layers.0'
        length=x.shape[1]
        compare(rows,prefix+'.input_layernorm',d[prefix+'.input_layernorm'][:,:,:length],mod.input_layernorm(x))
        y=d[prefix+'.input_layernorm'][:,:,:length].bfloat16().reshape(1,length,-1)
        for name in ['q_proj','k_proj','v_proj']:compare(rows,prefix+'.self_attn.'+name,d[prefix+'.self_attn.'+name][:,:,:length],getattr(mod.self_attn,name)(y))
        residual=x+d[prefix+'.self_attn.o_proj'][:,:,:length].bfloat16().reshape_as(x)
        compare(rows,prefix+'.post_attention_layernorm',d[prefix+'.post_attention_layernorm'][:,:,:length],mod.post_attention_layernorm(residual))
        window=model.visual.get_window_index(fixture['item']['raw_inputs']['image_grid_thw'])[0]
        expected=c['visual.merger'][torch.argsort(window)]
        compare(rows,'visual.merger_raster_aligned_propagated',d['visual.merger'],expected)
    (root/'local_operator_comparison.json').write_text(json.dumps(rows,indent=2)+'\n');print(json.dumps(rows,indent=2))


if __name__=='__main__':main()
