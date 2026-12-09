"""FP32 native decoder for RDT2's fixed 27-token, 24x20 action RVQ.

Checkpoint packing and static layout indices are host setup. Learned codebook
lookups, projections, CNNs, GroupNorm, SiLU and unnormalization run on NPU.
Convolutions use device im2col and the existing FP32 SFPU linear primitive.
The frozen action tokenizer is not part of RDT2's VQ/FM optimizer parameter set.
"""
import torch
import ttnn

from tenstorrent.sfpu_linear import linear


class NativeRVQDecoder:
    def __init__(self,config,weights,action_scale,action_offset,device):
        assert config['action_horizon']==24 and config['num_embeddings']==1024
        assert config['input_dim']=={'pos':6,'rot':12,'grip':2}
        assert config['n_codebooks']=={'pos':6,'rot':2,'grip':1}
        assert config['cnn_config']=={'hidden_size':256,'output_size':256,'dropout':0.0}
        self.device=device;self.weights={};self.kernel_widths={};self.trace={}
        self.parameter_count=0
        for name,value in weights.items():
            if '.decoder.' not in name and not ('.vq.quantizers.' in name and
                (name.endswith('.codebook.weight') or '.out_proj.' in name)):
                continue
            self.parameter_count+=value.numel()
            if value.ndim==3:
                self.kernel_widths[name.removesuffix('.weight')]=value.shape[-1]
                if '.conv_transpose.' in name:
                    value=value.permute(1,2,0).flip(1)
                else:
                    value=value.permute(0,2,1)
                value=value.reshape(value.shape[0],-1)
            shape=(1,1,1,value.shape[0]) if value.ndim==1 else (1,1,*value.shape)
            self.weights[name]=ttnn.from_torch(value.float().reshape(shape).contiguous(),
                dtype=ttnn.float32,layout=ttnn.TILE_LAYOUT,device=device)
        self.norm_sums={};self.upsample_indices={}
        for time,channels in [(3,256),(3,2048),(6,2048),(6,1024),(12,1024),(12,512),(24,512),(24,256)]:
            size=time*channels
            if size not in self.norm_sums:
                self.norm_sums[size]=ttnn.from_torch(torch.ones(1,1,1,size),
                    dtype=ttnn.float32,layout=ttnn.TILE_LAYOUT,device=device)
        for time,channels in [(3,2048),(6,1024),(12,512)]:
            indices=(torch.arange(2*time)//2).reshape(1,1,-1,1).expand(1,1,-1,channels).contiguous()
            parity=(torch.arange(2*time)%2==0).float().reshape(1,1,-1,1)
            self.upsample_indices[time,channels]=(
                ttnn.from_torch(indices,dtype=ttnn.uint32,layout=ttnn.TILE_LAYOUT,device=device),
                ttnn.from_torch(parity,dtype=ttnn.float32,layout=ttnn.TILE_LAYOUT,device=device))
        self.scale=ttnn.from_torch(action_scale.reshape(1,1,1,20).float(),dtype=ttnn.float32,layout=ttnn.TILE_LAYOUT,device=device)
        self.offset=ttnn.from_torch(action_offset.reshape(1,1,1,20).float(),dtype=ttnn.float32,layout=ttnn.TILE_LAYOUT,device=device)
        assert bool(torch.isfinite(action_scale).all() and (action_scale!=0).all())

    def conv(self,x,name):
        time,channels=tuple(x.shape)[-2:];width=self.kernel_widths[name]
        if width==3:
            padded=ttnn.pad(ttnn.to_layout(x,ttnn.ROW_MAJOR_LAYOUT),[(0,0),(0,0),(1,1),(0,0)],value=0.0)
            windows=[ttnn.slice(padded,(0,0,index,0),(1,1,index+time,channels)) for index in range(3)]
            x=ttnn.to_layout(ttnn.concat(windows,dim=3),ttnn.TILE_LAYOUT)
        else:
            assert width==1
        result=linear(x,self.weights[name+'.weight'],self.weights[name+'.bias'])
        self.trace[name]=result
        return result

    def norm(self,x,name):
        time,channels=tuple(x.shape)[-2:];size=time*channels
        flat=ttnn.to_layout(ttnn.reshape(ttnn.to_layout(x,ttnn.ROW_MAJOR_LAYOUT),(1,1,1,size)),ttnn.TILE_LAYOUT)
        mean=ttnn.multiply(linear(flat,self.norm_sums[size]),1/size)
        centered=ttnn.subtract(x,mean)
        squared=ttnn.multiply(centered,centered)
        flat=ttnn.to_layout(ttnn.reshape(ttnn.to_layout(squared,ttnn.ROW_MAJOR_LAYOUT),(1,1,1,size)),ttnn.TILE_LAYOUT)
        variance=ttnn.multiply(linear(flat,self.norm_sums[size]),1/size)
        inverse=ttnn.rsqrt(ttnn.add(variance,1e-6),fast_and_approximate_mode=False)
        result=ttnn.add(ttnn.multiply(ttnn.multiply(centered,inverse),self.weights[name+'.weight']),self.weights[name+'.bias'])
        self.trace[name]=result
        return result

    def activate(self,x,name):
        return ttnn.multiply(x,ttnn.sigmoid(x))

    def block(self,x,name):
        normalized=self.norm(x,name+'.norm1')
        hidden=self.conv(self.activate(normalized,name+'.norm1'),name+'.conv1')
        normalized=self.norm(hidden,name+'.norm2')
        hidden=self.conv(self.activate(normalized,name+'.norm2'),name+'.conv2')
        shortcut=self.conv(x,name+'.nin_shortcut') if name+'.nin_shortcut.weight' in self.weights else x
        result=ttnn.add(shortcut,hidden);self.trace[name]=result
        return result

    def component(self,ids,kind,start,count):
        prefix=kind+'_vqvae'
        tokens=ttnn.slice(ids,(0,0,0,start),(1,1,1,start+3*count))
        tokens=ttnn.reshape(tokens,(1,1,3,count))
        latent=None
        for book in range(count):
            token=ttnn.slice(tokens,(0,0,0,book),(1,1,3,book+1))
            indices=ttnn.to_layout(ttnn.repeat(token,(1,1,1,32)),ttnn.TILE_LAYOUT)
            name=f'{prefix}.vq.quantizers.{book}'
            embedded=ttnn.gather(self.weights[name+'.codebook.weight'],dim=2,index=indices)
            value=linear(embedded,self.weights[name+'.out_proj.weight'],self.weights[name+'.out_proj.bias'])
            latent=value if latent is None else ttnn.add(latent,value)
        self.trace[prefix+'.vq']=latent
        name=prefix+'.decoder'
        normalized=self.norm(latent,name+'.norm_in')
        hidden=self.conv(self.activate(normalized,name+'.norm_in'),name+'.conv_in')
        for stage in range(1,4):
            up=f'{name}.up_{stage}'
            hidden=self.block(hidden,up+'.block_1')
            indices,parity=self.upsample_indices[tuple(hidden.shape)[-2:]]
            expanded=ttnn.multiply(ttnn.gather(hidden,dim=2,index=indices),parity)
            hidden=self.conv(expanded,up+'.upsample.conv_transpose')
            hidden=self.block(hidden,up+'.block_2')
        return self.conv(hidden,name+'.conv_out')

    def decode(self,ids):
        assert ids.device()==self.device and ids.dtype==ttnn.uint32
        assert tuple(ids.shape)==(1,1,1,27)
        ids=ttnn.to_layout(ids,ttnn.ROW_MAJOR_LAYOUT);self.trace={}
        pos=self.component(ids,'pos',0,6)
        rot=self.component(ids,'rot',18,2)
        grip=self.component(ids,'grip',24,1)
        ordered=[]
        for value,start,end in [(pos,0,3),(rot,0,6),(grip,0,1),(pos,3,6),(rot,6,12),(grip,1,2)]:
            ordered.append(ttnn.slice(ttnn.to_layout(value,ttnn.ROW_MAJOR_LAYOUT),(0,0,0,start),(1,1,24,end)))
        return ttnn.to_layout(ttnn.concat(ordered,dim=3),ttnn.TILE_LAYOUT)

    def from_language_ids(self,ids,vocab_size=151643):
        assert isinstance(vocab_size,int) and vocab_size==151643
        values=ttnn.typecast(ttnn.to_layout(ids,ttnn.TILE_LAYOUT),ttnn.float32)
        tokens=ttnn.typecast(ttnn.clamp(ttnn.subtract(float(vocab_size-1),values),min=0,max=1023),ttnn.uint32)
        normalized=self.decode(tokens)
        actions=ttnn.div(ttnn.subtract(normalized,self.offset),self.scale)
        return actions,normalized,tokens
