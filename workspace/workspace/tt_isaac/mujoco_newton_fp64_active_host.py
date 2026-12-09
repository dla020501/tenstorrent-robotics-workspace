"""Portable C++ implementation compared with independent JAX FP64 oracle."""
import ctypes,subprocess
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed

def main():
 folder=DATA/'decplm/mujoco-adaptive/newton-fp64-v1';path=folder/'host-active-v1.json'
 if path.exists():raise FileExistsError('Preserve host check')
 r=read_json(folder/'reference.json');assert r['passed'] and closed(r['sources_sha256'])
 source=folder/'host-active-v1.cpp';source.write_text('#include "mujoco_newton_fp64_active_v1.hpp"\nextern "C" void compute(const float* a,const float* m,const float* s,const float* f,const float* j,const float* d,const float* t,double impratio,double* out){double force[256]={},active[228],curvature[576],product[228*54];mujoco_newton_fp64::cone(a,j,d,t,f,impratio,force,active,curvature);mujoco_newton_fp64::weighted_jacobian(j,active,curvature,product);for(unsigned i=0;i<54;i++)mujoco_newton_fp64::matrix_row(i,m,j,product,out+i*64);mujoco_newton_fp64::gradient(a,m,s,j,force,out+54*64,out+55*64);for(unsigned i=0;i<256;i++)out[56*64+i]=force[i];}\n')
 binary=folder/'host-active-v1.so';subprocess.run(['g++','-std=c++17','-O2','-ffp-contract=off','-shared','-fPIC','-I'+str(ROOT/'tt_isaac/kernels'),str(source),'-o',str(binary)],check=True)
 fn=ctypes.CDLL(str(binary)).compute;ptr=np.ctypeslib.ndpointer(dtype=np.float32,flags='C_CONTIGUOUS');fn.argtypes=[ptr]*7+[ctypes.c_double,np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')];fn.restype=None
 previous=ctypes.CDLL(str(folder/'host-v2.so')).compute;previous.argtypes=fn.argtypes;previous.restype=None
 sources={**r['sources_sha256'],str(folder/'reference.json'):digest(folder/'reference.json')}
 for p in (folder/'host-v2.so',Path(__file__),source,binary,ROOT/'tt_isaac/kernels/mujoco_newton_fp64_active_v1.hpp'):sources[str(p)]=digest(p)
 report=dict(passed=False,sources_sha256=sources,records=[],scope='Portable implementation only; device execution is separate')
 try:
  for row in r['records']:
   with np.load(folder/row['file']) as z:v={k:z[k].copy() for k in z.files}
   maximum={name:0. for name in ('matrix','gradient','reaction','force')}
   for lane in range(16):
    values=[v[f'input_{i}'][lane] for i in range(7)]
    values=[np.ascontiguousarray(np.pad(x,[(0,0)]*(x.ndim-1)+[(0,width-x.shape[-1])]),dtype=np.float32) for x,width in zip(values,(64,64,64,16,64,256,256))]
    out=np.zeros(56*64+256,np.float64);fn(*values,r['impratio'],out)
    before=np.zeros_like(out);previous(*values,r['impratio'],before);assert before.tobytes()==out.tobytes()
    actual={'matrix':out[:54*64].reshape(54,64)[:,:54],'gradient':out[54*64:54*64+54],'reaction':out[55*64:55*64+54],'force':out[56*64:56*64+228]}
    for name,value in actual.items():
     np.testing.assert_allclose(value,v[name][lane],rtol=1e-10,atol=1e-9);maximum[name]=max(maximum[name],float(abs(value-v[name][lane]).max()))
   report['records'].append(dict(**row,max_errors=maximum))
  report.update(passed=True,environments=160,bit_exact_previous_host=True)
 finally:write_json(path,{**report,'checked_at':now()})
 print('FP64_HOST_PASS',report['records'],flush=True)

if __name__=='__main__':main()
