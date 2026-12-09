"""Experimental FP32 products from three BF16 components and matrix cores.

This is not wired into the qualified training path. Six products retain the
terms through degree two in component size; a BF16 operand needs no split.
"""
import ttnn


def components(value):
    assert value.dtype in (ttnn.float32,ttnn.bfloat16)
    if value.dtype==ttnn.bfloat16:return [value]
    pieces=[];residual=value
    for index in range(3):
        part=ttnn.typecast(residual,ttnn.bfloat16);pieces.append(part)
        if index<2:residual=ttnn.subtract(residual,ttnn.typecast(part,ttnn.float32))
    return pieces


def matmul(first,second):
    assert tuple(first.shape)[:2]==tuple(second.shape)[:2]==(1,1)
    assert first.shape[-1]==second.shape[-2] and first.shape[-1]%32==0
    assert first.device()==second.device()
    a,b=components(first),components(second)
    config=ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,fp32_dest_acc_en=True,packer_l1_acc=False)
    output=None
    # Add smaller terms first, retaining FP32 between matrix products.
    for degree in [2,1,0]:
        for left in range(len(a)):
            right=degree-left
            if 0<=right<len(b):
                term=ttnn.matmul(a[left],b[right],dtype=ttnn.float32,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,compute_kernel_config=config,
                    core_grid=ttnn.CoreGrid(x=8,y=8))
                output=term if output is None else ttnn.add(output,term)
    return output
