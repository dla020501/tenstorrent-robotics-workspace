"""Fixed-robot native RDT2 VQ policy: RGB image/instruction -> 24x20 actions.

Open a PCI-5 TTML context before construction. Input preprocessing is the
original Qwen chat/image processor; learned inference and action decoding stay
on device. Returned actions retain the upstream unnormalized 6D-rotation layout.
"""
import hashlib
import json
from pathlib import Path

import torch
import ttnn
from safetensors import safe_open
from safetensors.torch import load_file
from transformers import AutoProcessor,Qwen2_5_VLConfig
from tenstorrent.qwen_decode import NativeQwenDecode
from tenstorrent.rvq_decode import NativeRVQDecoder
from tenstorrent.ttml_qwen_conditioner import TTMLQwenConditioner


class NativeVQPolicy:
    def __init__(self,device,vq_weights=None):
        assets=Path('/data/s2/minseok/rdt2-assets')
        self.asset_sha256={}
        for manifest in ['outputs/tenstorrent/real_assets.json','outputs/tenstorrent/vlm_assets.json']:
            for source in json.loads(Path(manifest).read_text())['sources']:
                if source['directory'] not in ['rvq','qwen_processor','rdt2_vq']:continue
                for item in source['files']:
                    path=Path(item['path'])
                    with path.open('rb') as stream:digest=hashlib.file_digest(stream,'sha256').hexdigest()
                    assert digest==item['sha256'],path
                    self.asset_sha256[str(path)]=digest
        source=assets/'rdt2_vq'
        config=Qwen2_5_VLConfig.from_pretrained(source,local_files_only=True)
        index=json.loads((source/'model.safetensors.index.json').read_text())['weight_map']
        weights={} if vq_weights is None else vq_weights
        if vq_weights is not None:assert set(weights)==set(index) and len(weights)==729
        for shard in sorted(set(index.values())):
            with safe_open(source/shard,framework='pt',device='cpu') as stream:
                for name in stream.keys():
                    if vq_weights is None:weights[name]=stream.get_tensor(name)
                    else:
                        value=weights[name]
                        assert isinstance(value,torch.Tensor) and value.device.type=='cpu'
                        assert tuple(value.shape)==tuple(stream.get_slice(name).get_shape()),name
                        assert value.dtype==(torch.float32 if name.startswith('visual.') else torch.bfloat16),name
        assert set(weights)==set(index) and len(weights)==729
        if vq_weights is None:self.conditioner=TTMLQwenConditioner(config,weights)
        else:self.conditioner=TTMLQwenConditioner(config,weights,vision_dtype=ttnn.float32,language_compute_dtype=ttnn.float32)
        self.precision_recipe={'vision':'float32' if vq_weights is not None else 'bfloat16',
            'language_visible':'bfloat16','language_compute':'float32' if vq_weights is not None else 'bfloat16'}
        del weights
        for p in self.conditioner.parameters.values():p.set_requires_grad(False)
        self.decoder=NativeQwenDecode(self.conditioner)
        source=assets/'rvq'
        with torch.serialization.safe_globals([torch.nn.ParameterDict]):
            normalizer=torch.load(source/'umi_normalizer_wo_downsample_indentity_rot.pt',weights_only=True,map_location='cpu')
        weights=load_file(str(source/'model.safetensors'),device='cpu')
        self.rvq=NativeRVQDecoder(json.loads((source/'config.json').read_text()),weights,
            normalizer['action']['scale'].detach(),normalizer['action']['offset'].detach(),device)
        self.processor=AutoProcessor.from_pretrained(assets/'qwen_processor',padding_side='left',use_fast=True,local_files_only=True)
        assert self.processor.tokenizer.vocab_size==151643

    def prepare_inputs(self,image,instruction):
        assert image.mode=='RGB' and image.size==(768,384)
        assert isinstance(instruction,str) and instruction
        messages=[{'role':'user','content':[{'type':'image'},{'type':'text','text':instruction}]}]
        text=self.processor.apply_chat_template(messages,add_generation_prompt=False)
        text+='<|im_start|>assistant\n<|quad_start|>'
        return dict(self.processor(text=[text],images=[[image]],return_tensors='pt',padding=True))

    def predict(self,image,instruction):
        raw=self.prepare_inputs(image,instruction)
        ids,host_ids=self.decoder.greedy(raw,27)
        actions,normalized,tokens=self.rvq.from_language_ids(ids,self.processor.tokenizer.vocab_size)
        return {'actions':actions,'normalized_actions':normalized,'action_ids':ids,
            'rvq_tokens':tokens,'generated_ids':host_ids}
