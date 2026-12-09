"""Portable right-looking DD Cholesky feasibility on exact device-assembled matrices."""
import ctypes,subprocess
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed

def main():
 root=DATA/'decplm/mujoco-adaptive';folder=root/'dd-cholesky-host-v3';folder.mkdir(exist_ok=True);path=folder/'audit.json'
 if path.exists():raise FileExistsError(path)
 proof_path=root/'newton-fp64-v1/native-split-assembly-v2.json';proof=read_json(proof_path);assert proof['passed'] and closed(proof['sources_sha256']);hashes={**proof['sources_sha256'],str(proof_path):digest(proof_path)}
 source=folder/'compute.cpp';source.write_text('''#include "mujoco_dd_cholesky_v1.hpp"
extern "C" int compute(const double* input,const double* gradient,double* direction,double* factor,double* numerators,double* diagonals){
 using mujoco_dd::Number;Number m[54*54],x[54];
 for(unsigned i=0;i<54;i++){x[i]=-Number(gradient[i]);for(unsigned j=0;j<54;j++)m[i*54+j]=(Number(input[i*54+j])+Number(input[j*54+i]))*Number(.5);}
 int rank=54;
 for(unsigned k=0;k<54*54;k++){numerators[k]=0.;diagonals[k]=1.;}
 for(int j=0;j<54;j++){
  Number diagonal=m[j*55];
  if(diagonal<Number(1e-15)){diagonal=Number(1e-15);rank--;}
  m[j*55]=mujoco_dd::sqrt(diagonal);Number inverse=Number(1)/m[j*55];
  numerators[j*54+j]=double(diagonal);diagonals[j*54+j]=double(diagonal);
  for(int i=j+1;i<54;i++){Number num=m[i*54+j];numerators[i*54+j]=double(num);diagonals[i*54+j]=double(diagonal);m[i*54+j]=num*inverse;}
  for(int i=j+1;i<54;i++)for(int k=j+1;k<=i;k++)m[i*54+k]-=m[i*54+j]*m[k*54+j];
 }
 if(rank==54)mujoco_dd_cholesky::mju_cholSolve(x,m,x,54);
 for(unsigned i=0;i<54;i++)direction[i]=double(x[i]);for(unsigned i=0;i<54*54;i++)factor[i]=double(m[i]);return rank;
}
''')
 binary=folder/'compute.so';subprocess.run(['g++','-std=c++17','-O2','-ffp-contract=off','-fno-fast-math','-shared','-fPIC','-I'+str(ROOT/'tt_isaac/kernels'),str(source),'-o',str(binary)],check=True)
 fn=ctypes.CDLL(str(binary)).compute;d=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS');fn.argtypes=[d]*6;fn.restype=ctypes.c_int
 for p in (source,binary,Path(__file__),ROOT/'tt_isaac/kernels/mujoco_dd_cholesky_v1.hpp',ROOT/'tt_isaac/kernels/mujoco_dd_number_v2.hpp'):hashes[str(p)]=digest(p)
 report=dict(passed=False,sources_sha256=hashes,records=[],scope='Host right-looking two-FP32 arithmetic feasibility only; no NPU direction or speedup claim.')
 try:
  for row in proof['records']:
   p=root/'newton-fp64-v1'/f"native-split-assembly-v2-{row['step']}-{row['state']}.npz"
   with np.load(p) as z:matrices=z['matrix'].copy();gradients=z['gradient'].copy()
   hashes[str(p)]=digest(p);outputs=[];factors=[];nums=[];diags=[];errors=[];residuals=[];conditions=[]
   for m,g in zip(matrices,gradients):
    out=np.zeros(54,np.float64);factor=np.zeros((54,54),np.float64);num=np.zeros_like(factor);diag=np.zeros_like(factor);assert fn(np.ascontiguousarray(m),np.ascontiguousarray(g),out,factor,num,diag)==54
    a=(m+m.T)*.5;expected=np.linalg.solve(a,-g);np.testing.assert_allclose(out,expected,rtol=1e-8,atol=1e-7)
    error=float(abs(out-expected).max());residual=float(np.linalg.norm(a@out+g,np.inf)/(np.linalg.norm(a,np.inf)*np.linalg.norm(out,np.inf)+np.linalg.norm(g,np.inf)))
    assert residual<1e-11;errors.append(error);residuals.append(residual);conditions.append(float(np.linalg.cond(a)));outputs.append(out);factors.append(factor);nums.append(num);diags.append(diag)
   p=folder/f"case-{row['step']}-{row['state']}.npz";np.savez_compressed(p,matrix=matrices,gradient=gradients,direction=np.stack(outputs),factor=np.stack(factors),numerator=np.stack(nums),diagonal=np.stack(diags));hashes[str(p)]=digest(p)
   report['records'].append(dict(step=row['step'],state=row['state'],maximum_direction_error=max(errors),maximum_backward_error=max(residuals),maximum_condition_number=max(conditions)))
  report.update(passed=True,environments=160,rank_exact=True,maximum_direction_error=max(x['maximum_direction_error'] for x in report['records']),maximum_backward_error=max(x['maximum_backward_error'] for x in report['records']))
 finally:write_json(path,{**report,'checked_at':now()})
 print('DD_CHOLESKY_HOST_PASS',report['maximum_direction_error'],report['maximum_backward_error'],flush=True)
if __name__=='__main__':main()
