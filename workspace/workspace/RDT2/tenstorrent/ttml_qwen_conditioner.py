"""RDT2's complete pretrained vision/language conditioner on the device."""
from tenstorrent.qwen_metadata import prepare_metadata
from tenstorrent.ttml_qwen_language import TTMLQwenLanguage
from tenstorrent.ttml_qwen_vision import TTMLQwenVision
from tenstorrent.ttml_lora import LoraAdapters
import ttml
import ttnn
import torch


class TTMLQwenConditioner:
    vision_type = TTMLQwenVision
    language_type = TTMLQwenLanguage
    pixel_dtype = torch.bfloat16

    def __init__(self,config,weights,vision_dtype=ttnn.bfloat16,language_compute_dtype=ttnn.bfloat16):
        self.config = config
        self.vision = self.vision_type(config.vision_config,
            {name.removeprefix('visual.'):value for name,value in weights.items() if name.startswith('visual.')},dtype=vision_dtype)
        self.language = self.language_type(config,
            {name:value for name,value in weights.items() if not name.startswith('visual.')},compute_dtype=language_compute_dtype)
        self.parameters = ttml.NamedParameters()
        for prefix,component in [('visual.',self.vision),('',self.language)]:
            for name,value in component.parameters.items():self.parameters[prefix+name]=value

    def enable_full_training(self,gradient_store):
        assert self.vision.adapters is None and self.language.adapters is None
        assert set(gradient_store.parameters)==set(self.parameters)
        for value in self.parameters.values():value.set_requires_grad(True)
        self.vision.gradient_store=gradient_store
        self.language.gradient_store=gradient_store

    def enable_lora(self,weights):
        self.vision.adapters = LoraAdapters(self.vision,
            {name.removeprefix('visual.'):value for name,value in weights.items() if name.startswith('visual.')})
        self.language.adapters = LoraAdapters(self.language,
            {name:value for name,value in weights.items() if not name.startswith('visual.')})
        parameters = ttml.NamedParameters()
        for prefix,component in [('visual.',self.vision),('',self.language)]:
            for name,value in component.adapters.parameters.items():
                parameters[prefix+name] = value
        assert len(parameters) == 584
        return parameters

    def set_lora_step(self,step,training=True):
        assert isinstance(step,int) and step >= 0
        for offset,component in enumerate([self.vision,self.language]):
            component.adapters.seed = 20261104+4096*step+1024*offset
            component.adapters.training = training

    def forward(self,raw,return_cache=False):
        text_metadata,vision_metadata = prepare_metadata(self.config,raw,
            language_dtype=torch.float32 if self.language.compute_dtype==ttnn.float32 else torch.bfloat16,
            vision_dtype=self.pixel_dtype)
        vision_inputs = self.vision.prepare_inputs(raw['pixel_values'].to(self.pixel_dtype),vision_metadata)
        features = self.vision.forward(*vision_inputs)
        tokens,rotations,mask,image_metadata,length = self.language.prepare_inputs(text_metadata)
        embedded = self.language.embed(tokens,features,image_metadata)
        hidden,cache = self.language.forward(embedded,rotations,mask,return_cache)
        return hidden,cache,features,length
