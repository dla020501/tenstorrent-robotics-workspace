"""Fixed-robot native FM policy: RGB/instruction/state -> physical 24x20 actions.

Construct inside an open PCI-5 TTML context. Image/token preprocessing runs on
host; learned conditioning, five Euler steps and action unnormalization run on
device. An optional original-layout FM state dict accepts fine-tuned exports.
"""
import hashlib
import json
from pathlib import Path

import torch
import numpy as np
from PIL import Image
import ttnn
import ttml
from safetensors import safe_open
from transformers import AutoProcessor,Qwen2_5_VLConfig
from ttml.common.utils import no_grad
from tenstorrent.ttml_fm import TTMLFMExpert
from tenstorrent.ttml_qwen_conditioner import TTMLQwenConditioner


class NativeFMPolicy:
    def __init__(self,device,weights=None,*,fm_prefix=False):
        assets=Path('/data/s2/minseok/rdt2-assets');source=assets/'rdt2_vq'
        self.asset_sha256={}
        config=Qwen2_5_VLConfig.from_pretrained(source,local_files_only=True)
        index=json.loads((source/'model.safetensors.index.json').read_text())['weight_map'];conditioner_weights={}
        for shard in sorted(set(index.values())):
            path=source/shard
            with path.open('rb') as stream:self.asset_sha256[str(path)]=hashlib.file_digest(stream,'sha256').hexdigest()
            with safe_open(path,framework='pt',device='cpu') as stream:
                for name in stream.keys():conditioner_weights[name]=stream.get_tensor(name)
        assert set(conditioner_weights)==set(index) and len(conditioner_weights)==729
        checkpoint=Path('outputs/tenstorrent/checkpoint')
        self.config=json.loads((checkpoint/'source.json').read_text())['config']
        if fm_prefix:
            from tenstorrent.fm_conditioner import FrozenFMConditioner
            self.conditioner = FrozenFMConditioner(config, conditioner_weights, self.config['selected_layers'])
        else:
            self.conditioner = TTMLQwenConditioner(config, conditioner_weights)
        del conditioner_weights
        assert (self.config['state_dim'],self.config['pred_horizon'],self.config['action_dim'])==(20,24,20)
        assert self.config['noise_scheduler']['num_inference_timesteps']==5
        if weights is None:
            path=Path((checkpoint/'weights_path.txt').read_text().strip())
            with path.open('rb') as stream:self.asset_sha256[str(path)]=hashlib.file_digest(stream,'sha256').hexdigest()
            weights=torch.load(path,weights_only=True,mmap=True,map_location='cpu')
        self.expert=TTMLFMExpert(self.config,weights,dtype=ttnn.float32)
        assert len(self.expert.parameters)==292
        for parameters in [self.conditioner.parameters,self.expert.parameters]:
            for p in parameters.values():p.set_requires_grad(False)
        normalizer_path=assets/'rvq/umi_normalizer_wo_downsample_indentity_rot.pt'
        with torch.serialization.safe_globals([torch.nn.ParameterDict]):
            normalizer=torch.load(normalizer_path,weights_only=True,map_location='cpu')
        scale,offset=[normalizer['action'][name].detach().reshape(1,1,1,20).float() for name in ['scale','offset']]
        assert torch.isfinite(scale).all() and torch.isfinite(offset).all() and (scale!=0).all()
        self.scale,self.offset=[ttnn.from_torch(value,dtype=ttnn.float32,layout=ttnn.TILE_LAYOUT,device=device) for value in [scale,offset]]
        self.processor=AutoProcessor.from_pretrained(assets/'qwen_processor',padding_side='left',use_fast=True,local_files_only=True)
        for path in [normalizer_path,source/'config.json',source/'model.safetensors.index.json',checkpoint/'source.json',
                     *sorted(p for p in (assets/'qwen_processor').iterdir() if p.is_file())]:
            with path.open('rb') as stream:self.asset_sha256[str(path)]=hashlib.file_digest(stream,'sha256').hexdigest()
        self.device=device;self.requests=0

    def prepare_inputs(self,image,instruction):
        assert image.mode=='RGB' and image.size==(768,384)
        assert isinstance(instruction,str) and instruction
        messages=[{'role':'user','content':[{'type':'image'},{'type':'text','text':instruction}]}]
        text=self.processor.apply_chat_template(messages,add_generation_prompt=False)
        text+='<|im_start|>assistant\n<|quad_start|>'
        return dict(self.processor(text=[text],images=[[image]],return_tensors='pt',padding=True))

    def step(self, observations, instruction, *, noise=None):
        """RDTInferencer-compatible bimanual input and CPU float32 physical actions."""
        cameras = observations['images']
        assert set(cameras) == {'left_stereo', 'right_stereo'}
        frames = [cameras[name] for name in ('left_stereo', 'right_stereo')]
        assert all(frame.shape == (384, 384, 3) and frame.dtype == np.uint8 for frame in frames)
        image = Image.fromarray(np.concatenate(frames, axis=1))
        state = torch.as_tensor(observations['state'])
        result = self.predict(image, instruction, state, noise)
        return ttnn.to_torch(result['actions']).reshape(24, 20).float()

    def predict(self,image,instruction,state,noise=None):
        assert isinstance(state,torch.Tensor) and state.device.type=='cpu' and state.numel()==20
        assert torch.isfinite(state).all()
        raw=self.prepare_inputs(image,instruction)
        state=ttml.autograd.Tensor.from_numpy(state.float().reshape(1,1,1,20).numpy(),ttnn.TILE_LAYOUT,ttnn.float32)
        state.set_requires_grad(False)
        if noise is None:
            noise=ttnn.randn((1,1,24,20),self.device,dtype=ttnn.float32,seed=20261105+self.requests)
        else:
            assert isinstance(noise,torch.Tensor) and noise.device.type=='cpu' and noise.numel()==480
            assert torch.isfinite(noise).all()
            noise=ttnn.from_torch(noise.float().reshape(1,1,24,20),dtype=ttnn.float32,layout=ttnn.TILE_LAYOUT,device=self.device)
        noise=ttml.autograd.create_tensor(noise,False)
        with no_grad():
            _,cache,_,length=self.conditioner.forward(raw,return_cache=True)
            selected=[tuple(ttml.autograd.create_tensor(ttnn.typecast(value.get_value(ttml.autograd.PreferredPrecision.NATIVE),ttnn.float32),False)
                for value in cache[layer]) for layer in self.config['selected_layers']]
            assert len(selected)==self.expert.depth
            padded=selected[0][0].get_value(ttml.autograd.PreferredPrecision.NATIVE).shape[-2]
            mask=torch.nn.functional.pad(raw['attention_mask'].float(),(0,padded-length))
            mask=mask.reshape(1,1,1,padded).expand(1,1,self.expert.padded_tokens,padded).contiguous()
            mask=ttml.autograd.Tensor.from_numpy(mask.numpy(),ttnn.TILE_LAYOUT,ttnn.float32)
            mask.set_requires_grad(False)
            normalized=self.expert.predict_action(state,noise,selected,mask).get_value(ttml.autograd.PreferredPrecision.NATIVE)
            actions=ttnn.div(ttnn.subtract(normalized,self.offset),self.scale)
        self.conditioner.vision.trace.clear();self.conditioner.language.trace.clear();self.expert.trace.clear()
        self.requests+=1
        return {'actions':ttnn.reshape(actions,(1,24,20)),
            'normalized_actions':ttnn.reshape(normalized,(1,24,20))}
