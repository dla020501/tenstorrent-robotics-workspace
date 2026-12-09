"""Experimental FP32 matrix products with an exact narrow BF16 high split."""
import ttnn
from tenstorrent.split_matmul import components
from tenstorrent.mantissa_split import split


def matmul(first,second):
    assert tuple(first.shape)[:2]==tuple(second.shape)[:2]==(1,1)
    assert first.shape[-1]==second.shape[-2] and first.shape[-1]%32==0
    a,b=components(first),components(second)
    config=ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,fp32_dest_acc_en=True,packer_l1_acc=False)
    output=None
    for degree in [2,1,0]:
        for left in range(len(a)):
            right=degree-left
            if not 0<=right<len(b):continue
            parts=split(a[left])[::-1] if degree==0 else [a[left]]
            for part in parts:
                term=ttnn.matmul(part,b[right],dtype=ttnn.float32,compute_kernel_config=config,
                                 core_grid=ttnn.CoreGrid(x=8,y=8))
                output=term if output is None else ttnn.add(output,term)
    return output
