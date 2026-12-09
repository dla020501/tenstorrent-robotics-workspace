"""Frozen native FP32 RVQ encoder plus the existing action decoder.

Raw/normalized 24x20 actions -> three CNN towers -> nine residual quantizers
-> 27 UInt32 IDs. No learned encoding or nearest-code selection runs on host.
"""
import torch
import ttnn

from tenstorrent.rvq_decode import NativeRVQDecoder
from tenstorrent.sfpu_linear import linear


class NativeRVQCodecBase(NativeRVQDecoder):
    def __init__(self,config,weights,action_scale,action_offset,device):
        super().__init__(config,weights,action_scale,action_offset,device)
        self.decoder_parameter_count=self.parameter_count
        for name,value in weights.items():
            if '.encoder.' not in name and not ('.vq.quantizers.' in name and '.in_proj.' in name):continue
            self.parameter_count+=value.numel()
            if value.ndim==3:
                self.kernel_widths[name.removesuffix('.weight')]=value.shape[-1]
                value=value.permute(0,2,1).reshape(value.shape[0],-1)
                value=torch.nn.functional.pad(value,(0,(-value.shape[-1])%32))
            shape=(1,1,1,value.shape[0]) if value.ndim==1 else (1,1,*value.shape)
            self.weights[name]=ttnn.from_torch(value.float().reshape(shape).contiguous(),dtype=ttnn.float32,
                layout=ttnn.TILE_LAYOUT,device=device)
        assert self.parameter_count==435460916
        self.downsample_indices={}
        for time,channels in [(24,512),(12,1024),(6,2048)]:
            self.downsample_indices[time,channels]=[
                ttnn.from_torch((2*torch.arange(time//2)+offset).reshape(1,1,-1,1).expand(1,1,-1,channels).contiguous(),
                    dtype=ttnn.uint32,layout=ttnn.TILE_LAYOUT,device=device) for offset in range(3)]
        self.vector_ones=ttnn.from_torch(torch.ones(1,1,1,32),dtype=ttnn.float32,layout=ttnn.TILE_LAYOUT,device=device)
        self.normalized_books={}
        for kind,count in [('pos',6),('rot',2),('grip',1)]:
            for book in range(count):
                name=f'{kind}_vqvae.vq.quantizers.{book}'
                self.normalized_books[name]=self.normalize_vectors(self.weights[name+'.codebook.weight'])

    def conv(self,x,name):
        time,channels=tuple(x.shape)[-2:]
        downsample=name.endswith('.downsample.conv')
        if not downsample and channels%32==0:return super().conv(x,name)
        assert self.kernel_widths[name]==3
        padded=ttnn.pad(ttnn.to_layout(x,ttnn.ROW_MAJOR_LAYOUT),
            [(0,0),(0,0),(0 if downsample else 1,1),(0,0)],value=0.0)
        if downsample:
            padded=ttnn.to_layout(padded,ttnn.TILE_LAYOUT)
            windows=[ttnn.to_layout(ttnn.gather(padded,dim=2,index=indices),ttnn.ROW_MAJOR_LAYOUT)
                for indices in self.downsample_indices[time,channels]]
        else:
            windows=[ttnn.slice(padded,(0,0,index,0),(1,1,index+time,channels)) for index in range(3)]
        packed=ttnn.concat(windows,dim=3)
        # Explicit logical zeros exclude partial-K physical padding from sums.
        if packed.shape[-1]%32:
            packed=ttnn.pad(packed,[(0,0),(0,0),(0,0),(0,(-packed.shape[-1])%32)],value=0.0)
        result=linear(ttnn.to_layout(packed,ttnn.TILE_LAYOUT),self.weights[name+'.weight'],self.weights[name+'.bias'])
        self.trace[name]=result
        return result

    def normalize_vectors(self,x):
        squared=linear(ttnn.multiply(x,x),self.vector_ones)
        length=ttnn.sqrt(squared,fast_and_approximate_mode=False)
        return ttnn.div(x,ttnn.clamp(length,min=1e-12))

    def norm(self,x,name):
        if '.encoder.' not in name:return super().norm(x,name)
        time,channels=tuple(x.shape)[-2:];size=time*channels
        flat=ttnn.to_layout(ttnn.reshape(ttnn.to_layout(x,ttnn.ROW_MAJOR_LAYOUT),(1,1,1,size)),ttnn.TILE_LAYOUT)
        mean=ttnn.multiply(linear(flat,self.norm_sums[size]),1/size)
        centered=ttnn.subtract(x,mean)
        squared=ttnn.multiply(centered,centered)
        flat=ttnn.to_layout(ttnn.reshape(ttnn.to_layout(squared,ttnn.ROW_MAJOR_LAYOUT),(1,1,1,size)),ttnn.TILE_LAYOUT)
        variance=ttnn.multiply(linear(flat,self.norm_sums[size]),1/size)
        inverse=ttnn.rsqrt(ttnn.add(variance,1e-6),fast_and_approximate_mode=False)
        # The pinned CPU GroupNorm forms channel scale/bias before applying
        # the affine transform; avoid an extra normalized-output rounding.
        scale=ttnn.multiply(inverse,self.weights[name+'.weight'])
        bias=ttnn.addcmul(self.weights[name+'.bias'],ttnn.neg(scale),mean,value=1.0)
        result=ttnn.addcmul(bias,x,scale,value=1.0)
        self.trace[name]=result
        return result

    def quantizer_project(self,x,name):
        return linear(x,self.weights[name+'.weight'],self.weights[name+'.bias'])

    def quantizer_distances(self,projected,name):
        normalized=self.normalize_vectors(projected)
        weights=self.normalized_books[name];rows=[]
        # Retain the existing stable-distance arithmetic in the default codec.
        for time in range(3):
            query=ttnn.slice(normalized,(0,0,time,0),(1,1,time+1,32))
            difference=ttnn.subtract(weights,query)
            squared=linear(ttnn.multiply(difference,difference),self.vector_ones)
            rows.append(ttnn.to_layout(ttnn.transpose(squared,-1,-2),ttnn.ROW_MAJOR_LAYOUT))
        return ttnn.to_layout(ttnn.concat(rows,dim=2),ttnn.TILE_LAYOUT)

    def encode_component(self,x,kind,count):
        prefix=kind+'_vqvae';name=prefix+'.encoder'
        hidden=self.conv(x,name+'.conv_in')
        for stage in range(1,4):
            down=f'{name}.down_{stage}'
            hidden=self.block(hidden,down+'.block_1')
            hidden=self.conv(hidden,down+'.downsample.conv')
            hidden=self.block(hidden,down+'.block_2')
        normalized=self.norm(hidden,name+'.norm_out')
        residual=self.conv(self.activate(normalized,name+'.norm_out'),name+'.conv_out')
        tokens=[]
        for book in range(count):
            name=f'{prefix}.vq.quantizers.{book}'
            projected=self.quantizer_project(residual,name+'.in_proj')
            self.trace[name+'.in_proj']=projected
            distances=self.quantizer_distances(projected,name)
            self.trace[name+'.distances']=distances
            chosen=ttnn.argmax(ttnn.to_layout(ttnn.neg(distances),ttnn.ROW_MAJOR_LAYOUT),dim=-1,keepdim=True)
            tokens.append(chosen)
            indices=ttnn.to_layout(ttnn.repeat(chosen,(1,1,1,32)),ttnn.TILE_LAYOUT)
            embedded=ttnn.gather(self.weights[name+'.codebook.weight'],dim=2,index=indices)
            decoded=self.quantizer_project(embedded,name+'.out_proj')
            residual=ttnn.subtract(residual,decoded)
            self.trace[name+'.residual']=residual
        return ttnn.reshape(ttnn.concat(tokens,dim=3),(1,1,1,3*count))

    def encode(self,normalized_actions):
        assert normalized_actions.device()==self.device and normalized_actions.dtype==ttnn.float32
        assert tuple(normalized_actions.shape)==(1,1,24,20)
        values=ttnn.to_layout(normalized_actions,ttnn.ROW_MAJOR_LAYOUT);self.trace={}
        tokens=[]
        for kind,count,slices in [('pos',6,[(0,3),(10,13)]),('rot',2,[(3,9),(13,19)]),('grip',1,[(9,10),(19,20)])]:
            component=ttnn.concat([ttnn.slice(values,(0,0,0,start),(1,1,24,end)) for start,end in slices],dim=3)
            tokens.append(self.encode_component(ttnn.to_layout(component,ttnn.TILE_LAYOUT),kind,count))
        return ttnn.concat(tokens,dim=3)

    def encode_actions(self,actions):
        normalized=ttnn.add(ttnn.multiply(actions,self.scale),self.offset)
        return self.encode(normalized)
