"""Full-FP32 SFPU sum via the installed accurate-mean path."""

def sfpu_reduce(value):
    import ttnn as tt
    if len(value.shape)!=2 or value.dtype!=tt.float32:raise ValueError('Two-dimensional FP32 input required')
    width=int(value.shape[1])
    config=tt.WormholeComputeKernelConfig(math_fidelity=tt.MathFidelity.HiFi4,math_approx_mode=False,fp32_dest_acc_en=True,packer_l1_acc=False)
    return tt.mean(value,dim=1,keepdim=True,scalar=float(width),compute_kernel_config=config,fast_and_approximate_mode=False)
