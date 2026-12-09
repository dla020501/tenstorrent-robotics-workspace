"""Candidate Hessian outer products using the tensor matrix-multiply engine."""
def outer_dot(left,right):
 import ttnn as tt
 assert len(left.shape)==len(right.shape)==3 and left.dtype==right.dtype==tt.float32
 b,m,k=map(int,left.shape);br,n,kr=map(int,right.shape);assert b==br and k==kr
 def tiles(value):
  value=tt.to_layout(value,tt.ROW_MAJOR_LAYOUT)
  if k%32:value=tt.pad(value,[(0,0),(0,0),(0,32-k%32)],0.)
  return tt.to_layout(value,tt.TILE_LAYOUT)
 config=tt.WormholeComputeKernelConfig(math_fidelity=tt.MathFidelity.HiFi4,math_approx_mode=False,fp32_dest_acc_en=True,packer_l1_acc=True)
 result=tt.matmul(tiles(left),tiles(right),transpose_b=True,dtype=tt.float32,memory_config=tt.DRAM_MEMORY_CONFIG,compute_kernel_config=config)
 assert tuple(result.shape)==(b,m,n)
 return tt.reshape(result,(b*m*n,1))
