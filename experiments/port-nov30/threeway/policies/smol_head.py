"""Explicit FP32 tree contraction on Blackhole for the SmolVLA action output projection."""
from collections import Counter
import torch
import torch_xla
from torch.nn.functional import pad
from torch_xla.core.xla_model import get_stablehlo

class HeadBackend:
    def __init__(self):
        self.enabled=True
        self.counts=Counter()
        torch_xla.set_custom_compile_options({'optimization_level':'0','math_fidelity':'hifi4','fp32_dest_acc_en':'true'})
        self.device=torch_xla.device()

    def mm(self, left, right, *, transpose_left=False, transpose_right=False, phase='forward',weight=None):
        a=left.detach().T if transpose_left else left.detach()
        b=right.detach().T if transpose_right else right.detach()
        assert a.dtype==b.dtype==torch.float32 and a.shape[1]==b.shape[0]
        output=torch.empty(len(a),b.size(1),dtype=torch.float32)
        for i in range(0,len(a),64):
            for j in range(0,b.size(1),64):
                x=a[i:i+64].contiguous().to(self.device)
                y=b[:,j:j+64].contiguous().to(self.device)
                terms=(x[:,:,None]*y[None]).movedim(1,-1)
                k=terms.size(-1)
                size=1<<(k-1).bit_length()
                if size!=k:terms=pad(terms,(0,size-k))
                while terms.size(-1)>1:terms=terms[...,::2]+terms[...,1::2]
                v=terms.squeeze(-1)
                if i==j==0:
                    h=get_stablehlo([v]);assert all(op not in h for op in ('bf16','stablehlo.dot','stablehlo.reduce'))
                out=v.cpu();output[i:i+len(out),j:j+out.size(1)]=out
        self.counts[phase]+=1
        return output
