"""Full-codec experiment replacing encoder GroupNorm with qualified CPU order."""
import ttnn
from tenstorrent.rvq_encode_base import NativeRVQCodecBase
from tenstorrent.rvq_ordered_norm import group_norm
from tenstorrent.rvq_ordered_silu import silu
from tenstorrent.rvq_ordered_conv import conv3
from tenstorrent.rvq_ordered_linear import project
from tenstorrent.rvq_ordered_distance import ordered_distance
from tenstorrent.rvq_ordered_conv_pst import conv6


class NativeOrderedNormRVQCodec(NativeRVQCodecBase):
    def __init__(self,config,weights,action_scale,action_offset,device):
        super().__init__(config,weights,action_scale,action_offset,device)
        self.ordered_norm_weights={name:ttnn.to_layout(value,ttnn.ROW_MAJOR_LAYOUT)
            for name,value in self.weights.items() if '.encoder.' in name and '.norm' in name}

    def norm(self,x,name):
        if '.encoder.' not in name:return super().norm(x,name)
        value,statistics=group_norm(ttnn.to_layout(x,ttnn.ROW_MAJOR_LAYOUT),
            self.ordered_norm_weights[name+'.weight'],self.ordered_norm_weights[name+'.bias'])
        result=ttnn.to_layout(value,ttnn.TILE_LAYOUT)
        self.trace[name]=result
        return result


class NativeOrderedRVQCodec(NativeOrderedNormRVQCodec):
    def __init__(self,config,weights,action_scale,action_offset,device):
        super().__init__(config,weights,action_scale,action_offset,device)
        self.ordered_convolutions={}
        for name,value in weights.items():
            if not name.endswith(('.down_3.downsample.conv.weight','.down_3.block_2.conv1.weight',
                '.down_3.block_2.conv2.weight','.encoder.conv_out.weight')):continue
            prefix=name.removesuffix('.weight');width=value.shape[0]
            self.ordered_convolutions[prefix]=(
                ttnn.from_torch(value.reshape(1,1,width,-1).contiguous(),dtype=ttnn.float32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device),
                ttnn.from_torch(weights[prefix+'.bias'].reshape(1,1,1,width).contiguous(),dtype=ttnn.float32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device))
        assert len(self.ordered_convolutions)==12

    def activate(self,x,name):
        if '.encoder.' not in name:return super().activate(x,name)
        return ttnn.to_layout(silu(ttnn.to_layout(x,ttnn.ROW_MAJOR_LAYOUT)),ttnn.TILE_LAYOUT)

    def conv(self,x,name):
        if name not in self.ordered_convolutions:return super().conv(x,name)
        stride,left=(2,0) if name.endswith('.downsample.conv') else (1,1)
        result=conv3(ttnn.to_layout(x,ttnn.ROW_MAJOR_LAYOUT),*self.ordered_convolutions[name],stride,left)
        result=ttnn.to_layout(result,ttnn.TILE_LAYOUT);self.trace[name]=result
        return result


class NativeOrderedQuantizerRVQCodec(NativeOrderedRVQCodec):
    def __init__(self,config,weights,action_scale,action_offset,device):
        super().__init__(config,weights,action_scale,action_offset,device)
        self.ordered_projections={}
        for name,value in weights.items():
            if '.vq.quantizers.' not in name or not name.endswith(('.in_proj.weight','.out_proj.weight')):continue
            prefix=name.removesuffix('.weight');n,k=value.shape
            self.ordered_projections[prefix]=(
                ttnn.from_torch(value.reshape(1,1,n,k).contiguous(),dtype=ttnn.float32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device),
                ttnn.from_torch(weights[prefix+'.bias'].reshape(1,1,1,n).contiguous(),dtype=ttnn.float32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device))
        assert len(self.ordered_projections)==18
        self.ordered_books={name:ttnn.to_layout(self.weights[name+'.codebook.weight'],ttnn.ROW_MAJOR_LAYOUT)
            for name in self.normalized_books}

    def quantizer_project(self,x,name):
        result=project(ttnn.to_layout(x,ttnn.ROW_MAJOR_LAYOUT),*self.ordered_projections[name])
        return ttnn.to_layout(result,ttnn.TILE_LAYOUT)

    def quantizer_distances(self,projected,name):
        return ordered_distance(projected,self.ordered_books[name])['distances']


class NativePSTOrderedRVQCodec(NativeOrderedQuantizerRVQCodec):
    def __init__(self,config,weights,action_scale,action_offset,device):
        super().__init__(config,weights,action_scale,action_offset,device)
        self.pst_convolutions={}
        for name,value in weights.items():
            if not name.endswith(('.encoder.down_2.downsample.conv.weight',
                '.encoder.down_2.block_2.conv1.weight','.encoder.down_2.block_2.conv2.weight',
                '.encoder.down_3.block_1.conv1.weight','.encoder.down_3.block_1.conv2.weight',
                '.encoder.down_3.block_1.nin_shortcut.weight')):continue
            prefix=name.removesuffix('.weight');n=value.shape[0]
            self.pst_convolutions[prefix]=(
                ttnn.from_torch(value.reshape(1,1,n,-1).contiguous(),dtype=ttnn.float32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device),
                ttnn.from_torch(weights[prefix+'.bias'].reshape(1,1,1,n).contiguous(),dtype=ttnn.float32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device))
        assert len(self.pst_convolutions)==18

    def conv(self,x,name):
        if name not in self.pst_convolutions:return super().conv(x,name)
        stride,left=(2,0) if name.endswith('.downsample.conv') else (1,0) if name.endswith('.nin_shortcut') else (1,1)
        result=conv6(ttnn.to_layout(x,ttnn.ROW_MAJOR_LAYOUT),*self.pst_convolutions[name],stride,left)
        result=ttnn.to_layout(result,ttnn.TILE_LAYOUT);self.trace[name]=result
        return result
