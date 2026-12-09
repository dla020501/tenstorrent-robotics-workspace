"""Frozen native FP32 RVQ codec with qualified original-CPU encoder arithmetic.

All learned operations execute on NPU. CPU work here only arranges checkpoint
weights; the original encoder and token gates are unchanged.
"""
import torch
import ttnn
from tenstorrent.rvq_encode_base import NativeRVQCodecBase
from tenstorrent.rvq_ordered_norm import group_norm
from tenstorrent.rvq_ordered_silu import silu
from tenstorrent.rvq_ordered_conv import conv3
from tenstorrent.rvq_ordered_conv_pst import conv6
from tenstorrent.rvq_ordered_conv_zen import conv_large
from tenstorrent.rvq_ordered_linear import project
from tenstorrent.rvq_ordered_distance import ordered_distance


class NativeRVQCodec(NativeRVQCodecBase):
    def __init__(self,config,weights,action_scale,action_offset,device):
        super().__init__(config,weights,action_scale,action_offset,device)
        self.encoder_norm_weights={name:ttnn.to_layout(value,ttnn.ROW_MAJOR_LAYOUT)
            for name,value in self.weights.items() if '.encoder.' in name and '.norm' in name}
        self.encoder_convolutions={}
        self.encoder_projections={}
        for name,value in weights.items():
            if not name.endswith('.weight'):continue
            prefix=name.removesuffix('.weight')
            if '.encoder.' in name and value.ndim==3:
                n,channels,width=value.shape
                packed=torch.nn.functional.pad(value.reshape(n,-1),(0,(-channels*width)%32))
                self.encoder_convolutions[prefix]=(
                    ttnn.from_torch(packed.reshape(1,1,n,-1).contiguous(),dtype=ttnn.float32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device),
                    ttnn.from_torch(weights[prefix+'.bias'].reshape(1,1,1,n).contiguous(),dtype=ttnn.float32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device),width)
            elif '.vq.quantizers.' in name and name.endswith(('.in_proj.weight','.out_proj.weight')):
                n,k=value.shape
                self.encoder_projections[prefix]=(
                    ttnn.from_torch(value.reshape(1,1,n,k).contiguous(),dtype=ttnn.float32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device),
                    ttnn.from_torch(weights[prefix+'.bias'].reshape(1,1,1,n).contiguous(),dtype=ttnn.float32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device))
        assert len(self.encoder_convolutions)==60 and len(self.encoder_projections)==18
        self.encoder_books={name:ttnn.to_layout(self.weights[name+'.codebook.weight'],ttnn.ROW_MAJOR_LAYOUT)
            for name in self.normalized_books}

    def norm(self,x,name):
        if '.encoder.' not in name:return super().norm(x,name)
        value,statistics=group_norm(ttnn.to_layout(x,ttnn.ROW_MAJOR_LAYOUT),
            self.encoder_norm_weights[name+'.weight'],self.encoder_norm_weights[name+'.bias'])
        result=ttnn.to_layout(value,ttnn.TILE_LAYOUT);self.trace[name]=result
        return result

    def activate(self,x,name):
        if '.encoder.' not in name:return super().activate(x,name)
        return ttnn.to_layout(silu(ttnn.to_layout(x,ttnn.ROW_MAJOR_LAYOUT)),ttnn.TILE_LAYOUT)

    def conv(self,x,name):
        if name not in self.encoder_convolutions:return super().conv(x,name)
        stride,left=(2,0) if name.endswith('.downsample.conv') else (1,0) if name.endswith('.nin_shortcut') else (1,1)
        weight,bias,width=self.encoder_convolutions[name]
        value=ttnn.to_layout(x,ttnn.ROW_MAJOR_LAYOUT);rows=tuple(x.shape)[-2]//stride
        if rows>=12:result=conv_large(value,weight,bias,width,stride,left)
        elif rows==6:result=conv6(value,weight,bias,stride,left)
        else:
            assert rows==3 and width==3
            result=conv3(value,weight,bias,stride,left)
        result=ttnn.to_layout(result,ttnn.TILE_LAYOUT);self.trace[name]=result
        return result

    def quantizer_project(self,x,name):
        result=project(ttnn.to_layout(x,ttnn.ROW_MAJOR_LAYOUT),*self.encoder_projections[name])
        return ttnn.to_layout(result,ttnn.TILE_LAYOUT)

    def quantizer_distances(self,projected,name):
        return ordered_distance(projected,self.encoder_books[name])['distances']
