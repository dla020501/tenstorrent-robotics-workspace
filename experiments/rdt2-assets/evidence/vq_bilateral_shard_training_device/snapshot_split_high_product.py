"""Experimental matrix product with a low-bit high-component decomposition.

Each high operand has two BFP4 coarse terms and a final BF16 residual.
Their nine cross products retain shared-exponent precision on both operands.
Production decoder projections use this path; the full-vocabulary head keeps
its resident implementation. Precision gates and checkpoints are unchanged.
"""
import ttnn
from tenstorrent.split_matmul import components


def high_product(first,second,config):
    assert first.dtype==second.dtype==ttnn.bfloat16
    operands=[]
    for value in [first,second]:
        parts=[];residual=value
        for index in range(2):
            coarse=ttnn.typecast(ttnn.typecast(residual,ttnn.bfloat4_b),ttnn.bfloat16)
            residual=ttnn.typecast(ttnn.subtract(ttnn.typecast(residual,ttnn.float32),
                                               ttnn.typecast(coarse,ttnn.float32)),ttnn.bfloat16)
            parts.append(coarse)
        operands.append([*parts,residual])
    output=None
    for degree in [4,3,2,1,0]:
        for left in range(3):
            right=degree-left
            if not 0<=right<3:continue
            term=ttnn.matmul(operands[0][left],operands[1][right],dtype=ttnn.float32,compute_kernel_config=config,
                             core_grid=ttnn.CoreGrid(x=8,y=8))
            output=term if output is None else ttnn.add(output,term)
    return output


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
            term=high_product(a[left],b[right],config) if degree==0 else ttnn.matmul(
                a[left],b[right],dtype=ttnn.float32,compute_kernel_config=config,
                core_grid=ttnn.CoreGrid(x=8,y=8))
            output=term if output is None else ttnn.add(output,term)
    return output
