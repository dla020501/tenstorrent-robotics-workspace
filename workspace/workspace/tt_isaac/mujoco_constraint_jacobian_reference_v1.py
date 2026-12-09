from pathlib import Path
import re,ast,numpy as np
from .storage import ROOT,DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed
p=DATA/'decplm/mujoco-adaptive'
k=ROOT/'tt_isaac/kernels'
roots=np.array([int(x) for x in re.search(r'roots\[118\]=\{([^}]+)\}',(k/'mujoco_constraint_root_com_reader_v1.cpp').read_text()).group(1).split(',')])
s=re.search(r'masks\[118\]\[2\]=(\{.*?\});',(k/'mujoco_constraint_ancestry_reader_v1.cpp').read_text(),re.S).group(1)
masks=np.array(ast.literal_eval(s.replace('{','[').replace('}',']').replace('u','')),np.uint32)
def clean(a):
 a=a.astype(np.float32);a[(a.view(np.uint32)&0x7f800000)==0]=0;return a
def jac(x):
 ids=x[12].copy();ids=np.where(ids<0,ids+118,ids);ids=np.clip(ids,0,117)
 sides=[]
 for side in range(2):
  pos=clean(x[5]-x[2][np.arange(16)[:,None],roots[ids[:,:,side]]])
  w=x[3][:,None,:,:3];v=x[3][:,None,:,3:]
  cross=np.stack([clean(clean(w[...,j]*pos[:,:,None,l])-clean(w[...,l]*pos[:,:,None,j])) for j,l in ((1,2),(2,0),(0,1))],axis=-1)
  flags=((masks[ids[:,:,side],:][:,:,np.arange(54)//32]>>(np.arange(54)%32))&1).astype(np.float32)
  sides.append(clean(clean(v+cross)*flags[:,:,:,None]))
 diff=clean(sides[1]-sides[0]);prod=clean(x[6][:,:,:,None,:]*diff[:,:,None,:,:]);summed=clean(clean(prod[...,0]+prod[...,2])+clean(prod[...,1]+np.float32(0)))
 active=(x[4]-x[7]<0)&(np.arange(64)[None,:]<x[13][:,None]);return clean(summed*active[:,:,None,None]).reshape(16,192,54)

def main():
 folder=p/'constraint-jacobian-reference-v1';folder.mkdir(exist_ok=True);path=folder/'reference.json'
 if path.exists():raise FileExistsError(path)
 proof_path=p/'constraint-weight-lookup-v1/native.json';proof=read_json(proof_path);assert proof['passed'] and closed(proof['sources_sha256'])
 hashes={**proof['sources_sha256'],str(proof_path):digest(proof_path),str(Path(__file__)):digest(__file__)};rows=[]
 for start in (0,16,32,1000,1001,2000):
  original=start if start<1000 else (16 if start==1001 else 0)
  fixture=p/f'batch16-constraints-v1/batch-{original}-inputs.npz';hashes[str(fixture)]=digest(fixture)
  with np.load(fixture) as z:x=[z[str(i)].copy() for i in range(14)]
  if start in (1000,1001):x[12]=((np.arange(16*64*2).reshape(16,64,2)+start-1000)%118).astype(np.int32)
  if start==2000:x[12]=np.resize(np.array([-236,-119,-118,-117,-1,0,1,116,117,118,236],np.int32),(16,64,2))
  if start>=1000:x[4].fill(-.001);x[13].fill(64)
  evidence=p/f'constraint-weight-lookup-v1/batch-{start}.npz';hashes[str(evidence)]=digest(evidence)
  with np.load(evidence) as z:b=z['baseline_0'][:,36:,:].copy()
  a=jac(x);exact=a.tobytes()==b.tobytes();assert exact,(start,float(np.max(abs(a-b))))
  file=folder/f'batch-{start}.npz';np.savez_compressed(file,jacobian=a);hashes[str(file)]=digest(file)
  rows.append(dict(start=start,bit_exact=exact,elements=int(a.size)))
 write_json(path,dict(passed=True,sources_sha256=hashes,records=rows,environments=96,scope='Offline FP32 formula reconstruction of final contact Jacobian rows against NPU graph on recorded, all-geometry and boundary-ID fixtures. No custom Jacobian NPU kernel or speedup claim. Canonicalizes exponent-zero after each arithmetic operation; broader nonfinite/subnormal behavior requires native verification.',replacement_target='ttnn_reshape_157',shape=[16,192,54],sum_order='(product0 + product2) + (product1 + zero)',checked_at=now()))
 print('JACOBIAN_REFERENCE_PASS',sum(r['elements'] for r in rows))
if __name__=='__main__':main()
