import numpy as np
from pathlib import Path
from .storage import DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed
p=DATA/'decplm/mujoco-adaptive/velocity-body-force-fixtures-v1'
def clean(x):
 x=x.astype(np.float32);x[(x.view('u4')&0x7f800000)==0]=0;return x
def cross(a,b):return np.stack([clean(clean(a[...,j]*b[...,k])-clean(a[...,k]*b[...,j])) for j,k in ((1,2),(2,0),(0,1))],axis=-1)
def product(I,v):
 w,lin=v[...,:3],v[...,3:];h=I[...,6:9];mass=I[...,9,None];matrix=I[...,[0,3,4,3,1,5,4,5,2]].reshape(*I.shape[:2],3,3)
 prods=clean(matrix*w[...,None,:]);rot=clean(clean(prods[...,0]+prods[...,2])+prods[...,1])
 return np.concatenate([clean(rot+cross(h,lin)),clean(clean(mass*lin)-cross(h,w))],axis=-1)

def main():
 folder=p.parent/'velocity-body-force-reference-v1';folder.mkdir(exist_ok=True);path=folder/'reference.json'
 if path.exists():raise FileExistsError(path)
 proof=read_json(p/'native.json');assert proof['passed'] and closed(proof['sources_sha256'])
 hashes={**proof['sources_sha256'],str(p/'native.json'):digest(p/'native.json'),str(Path(__file__)):digest(__file__)};records=[]
 for row in proof['records']:
  src=p/row['file'];assert digest(src)==row['sha256'];hashes[str(src)]=digest(src)
  with np.load(src) as z:I=z['inertia'];v=z['velocity'].transpose(1,0,2);acc=z['acceleration'].transpose(1,0,2);expected=z['force'].transpose(1,0,2)
  f=product(I,v);c=np.concatenate([clean(cross(v[...,:3],f[...,:3])+cross(v[...,3:],f[...,3:])),cross(v[...,:3],f[...,3:])],axis=-1);out=clean(product(I,acc)+c)
  assert out.tobytes()==expected.tobytes()
  dest=folder/row['file'];np.savez_compressed(dest,force=out);hashes[str(dest)]=digest(dest);records.append(dict(fixture=row['fixture'],bit_exact=True,elements=int(out.size)))
 write_json(path,dict(passed=True,sources_sha256=hashes,records=records,environments=80,target='ttnn_add_297',shape=[54,16,6],input_names=['activation_2','ttnn_reshape_100','ttnn_reshape_174'],scope='Offline FP32 body force formula matches extracted NPU intermediate on physical fixtures; not a fused native kernel or speedup proof. Native broader-edge validation required.',checked_at=now()))
 print('BODY_FORCE_REFERENCE_PASS',sum(r['elements'] for r in records))
if __name__=='__main__':main()
