"""Native Qwen with the pinned official trainer's BF16 rotary buffers."""
import ttnn
from tenstorrent.official_recipe_metadata import prepare_official_metadata
from tenstorrent.ttml_qwen_conditioner import TTMLQwenConditioner


class OfficialRecipeQwenConditioner(TTMLQwenConditioner):
    def forward(self,raw,return_cache=False):
        assert self.language.compute_dtype==ttnn.bfloat16
        text,vision=prepare_official_metadata(self.config,raw)
        vision_inputs=self.vision.prepare_inputs(raw['pixel_values'].bfloat16(),vision)
        features=self.vision.forward(*vision_inputs)
        tokens,rotations,mask,image_metadata,length=self.language.prepare_inputs(text)
        embedded=self.language.embed(tokens,features,image_metadata)
        hidden,cache=self.language.forward(embedded,rotations,mask,return_cache)
        return hidden,cache,features,length
