"""Experimental six-product BF16 decomposition with FP32 Tensix accumulation.

This is an accuracy/performance candidate, not an approved physics replacement.
"""


def config():
    import ttnn as tt
    return tt.WormholeComputeKernelConfig(math_fidelity=tt.MathFidelity.HiFi4,math_approx_mode=False,fp32_dest_acc_en=True,packer_l1_acc=False)


def plain(left,right):
    import ttnn as tt
    return tt.matmul(left,right,dtype=tt.float32,compute_kernel_config=config())


def compensated(left,right):
    import ttnn as tt
    def parts(value):
        high=tt.typecast(value,tt.bfloat16)
        residual=tt.subtract(value,tt.typecast(high,tt.float32),dtype=tt.float32)
        middle=tt.typecast(residual,tt.bfloat16)
        low=tt.typecast(tt.subtract(residual,tt.typecast(middle,tt.float32),dtype=tt.float32),tt.bfloat16)
        return high,middle,low
    a,b=parts(left),parts(right);result=None
    for i,j in ((2,0),(1,1),(0,2),(1,0),(0,1),(0,0)):
        product=plain(a[i],b[j]);result=product if result is None else tt.add(result,product,dtype=tt.float32)
    return result
