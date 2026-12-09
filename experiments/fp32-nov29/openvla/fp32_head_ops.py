"""Genuine device FP32 multiply + FP32 pairwise add reduction and native matrix control."""
import torch
import ttnn

def metric(a,b):
    assert a.dtype==b.dtype==torch.float32
    delta=torch.sub(a,b).abs()
    return dict(mae=delta.mean(dtype=torch.float32).item(),max_abs=delta.max().item(),
                exact_elements=(delta==0).sum().item(),elements=delta.numel())
def cpu_tree(h,w):
    p=h.T[:,:,None]*w.T[:,None,:]
    while len(p)>1:
        mid=len(p)//2
        p=p[:mid]+p[mid:]
    return p[0]
def device_tensor(x,device):
    return ttnn.from_torch(x.contiguous(),dtype=ttnn.float32,layout=ttnn.TILE_LAYOUT,device=device)
def vector(h,w,device):
    partial=ttnn.multiply(device_tensor(h.T[:,:,None],device),device_tensor(w.T[:,None,:],device))
    width=h.shape[1]
    while width>1:
        half=width//2
        left=ttnn.slice(partial,[0,0,0],[half,h.shape[0],w.shape[0]],[1,1,1])
        right=ttnn.slice(partial,[half,0,0],[width,h.shape[0],w.shape[0]],[1,1,1])
        partial=ttnn.add(left,right)
        assert partial.dtype==ttnn.float32
        width=half
    return ttnn.to_torch(partial)[0]
def matrix(h,w,device):
    config=ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,fp32_dest_acc_en=True,packer_l1_acc=True)
    return ttnn.to_torch(ttnn.matmul(device_tensor(h,device),device_tensor(w.T,device),
                         dtype=ttnn.float32,compute_kernel_config=config))
