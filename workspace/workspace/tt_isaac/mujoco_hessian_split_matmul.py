"""Candidate FP32 Hessian products via three BF16 residual parts and nine MMAs."""
def outer_dot(left,right):
 import ttnn as tt
 assert len(left.shape)==len(right.shape)==3 and left.dtype==right.dtype==tt.float32
 b,m,k=map(int,left.shape);br,n,kr=map(int,right.shape);assert b==br and k==kr
 def parts(value):
  value=tt.to_layout(value,tt.ROW_MAJOR_LAYOUT)
  if k%32:value=tt.pad(value,[(0,0),(0,0),(0,32-k%32)],0.)
  value=tt.to_layout(value,tt.TILE_LAYOUT);out=[]
  for index in range(3):
   part=tt.typecast(value,tt.bfloat16);out.append(part)
   if index<2:value=tt.subtract(value,tt.typecast(part,tt.float32),dtype=tt.float32)
  return out
 a,c=parts(left),parts(right)
 config=tt.WormholeComputeKernelConfig(math_fidelity=tt.MathFidelity.HiFi4,math_approx_mode=False,fp32_dest_acc_en=True,packer_l1_acc=True)
 result=None
 for i,j in sorted(((i,j) for i in range(3) for j in range(3)),key=lambda pair:-(pair[0]+pair[1])):
  product=tt.matmul(a[i],c[j],transpose_b=True,dtype=tt.float32,memory_config=tt.DRAM_MEMORY_CONFIG,compute_kernel_config=config)
  result=product if result is None else tt.add(result,product,dtype=tt.float32)
 assert tuple(result.shape)==(b,m,n)
 return tt.reshape(result,(b*m*n,1))
