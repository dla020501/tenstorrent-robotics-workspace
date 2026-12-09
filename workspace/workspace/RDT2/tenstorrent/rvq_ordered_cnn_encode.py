"""Full native frozen encoder experiment with qualified original CNN arithmetic."""
import torch
import ttnn
from tenstorrent.rvq_ordered_encode import NativePSTOrderedRVQCodec
from tenstorrent.rvq_ordered_conv_zen import conv_large


class NativeOrderedCNNRVQCodec(NativePSTOrderedRVQCodec):
    def __init__(self,config,weights,action_scale,action_offset,device):
        super().__init__(config,weights,action_scale,action_offset,device)
        self.large_convolutions={}
        for name,value in weights.items():
            if '.encoder.' not in name or value.ndim!=3:continue
            prefix=name.removesuffix('.weight')
            if prefix in self.ordered_convolutions or prefix in self.pst_convolutions:continue
            n,channels,width=value.shape
            packed=torch.nn.functional.pad(value.reshape(n,-1),(0,(-channels*width)%32))
            self.large_convolutions[prefix]=(
                ttnn.from_torch(packed.reshape(1,1,n,-1).contiguous(),dtype=ttnn.float32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device),
                ttnn.from_torch(weights[prefix+'.bias'].reshape(1,1,1,n).contiguous(),dtype=ttnn.float32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device),width)
        assert len(self.large_convolutions)==30

    def conv(self,x,name):
        if name not in self.large_convolutions:return super().conv(x,name)
        stride,left=(2,0) if name.endswith('.downsample.conv') else (1,0) if name.endswith('.nin_shortcut') else (1,1)
        result=conv_large(ttnn.to_layout(x,ttnn.ROW_MAJOR_LAYOUT),*self.large_convolutions[name],stride,left)
        result=ttnn.to_layout(result,ttnn.TILE_LAYOUT);self.trace[name]=result
        return result
