"""Portable FP64 search and stopping compared with JAX CPU oracle."""
import ctypes,subprocess
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed

def main():
 folder=DATA/'decplm/mujoco-adaptive/newton-fp64-search-v1';path=folder/'host-affine-diagnostic-v1.json'
 if path.exists():raise FileExistsError('Preserve host check')
 r=read_json(folder/'reference.json');assert r['passed'] and closed(r['sources_sha256'])
 source=folder/'host-affine-diagnostic-v1.cpp';source.write_text('#include "mujoco_newton_fp64_search_affine_v1.hpp"\nextern "C" void compute(const float* a,const float* m,const float* s,const float* f,const float* j,const float* d,const float* t,const float* free,const double* direction,const double* metadata,double* out,double* scratch){mujoco_newton_fp64_search::advance(a,direction,m,s,free,j,d,t,f,metadata,out,scratch);}\n')
 binary=folder/'host-affine-diagnostic-v1.so';subprocess.run(['g++','-std=c++17','-O2','-Wall','-Wextra','-Werror','-ffp-contract=off','-shared','-fPIC','-I'+str(ROOT/'tt_isaac/kernels'),str(source),'-o',str(binary)],check=True)
 fn=ctypes.CDLL(str(binary)).compute;f=np.ctypeslib.ndpointer(dtype=np.float32,flags='C_CONTIGUOUS');d=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS');fn.argtypes=[f]*8+[d]*4;fn.restype=None
 previous=ctypes.CDLL(str(folder/'host-v3.so')).compute;previous.argtypes=fn.argtypes;previous.restype=None
 sources={**r['sources_sha256'],str(folder/'reference.json'):digest(folder/'reference.json')}
 for p in (folder/'host-v3.so',Path(__file__),source,binary,ROOT/'tt_isaac/kernels/mujoco_newton_fp64_search_affine_v1.hpp'):sources[str(p)]=digest(p)
 report=dict(passed=False,sources_sha256=sources,records=[],scope='CPU-only affine-search numerical diagnostic, not a device or trajectory accuracy gate',differences=[],trajectory_accuracy_verified=False)
 try:
  for row in r['records']:
   with np.load(folder/row['file']) as z:v={k:z[k].copy() for k in z.files}
   maximum={name:0. for name in ('acceleration','force','reaction','cost','norm')};outputs=[]
   for lane in range(16):
    values=[v[f'input_{i}'][lane] for i in range(7)]+[v['free'][lane]]
    values=[np.ascontiguousarray(np.pad(x,[(0,0)]*(x.ndim-1)+[(0,width-x.shape[-1])]),dtype=np.float32) for x,width in zip(values,(64,64,64,16,64,256,256,64))]
    out=np.zeros(400,np.float64);fn(*values,v['direction'][lane],v['metadata'],out,np.zeros(1024,np.float64));outputs.append(out)
    before=np.zeros_like(out);previous(*values,v['direction'][lane],v['metadata'],before,np.zeros(1024,np.float64));assert np.isfinite(out).all();report['differences'].append(dict(step=row['step'],state=row['state'],lane=lane,acceleration_error=float(abs(out[:54]-before[:54]).max()),reaction_error=float(abs(out[320:374]-before[320:374]).max()),force_error=float(abs(out[64:292]-before[64:292]).max()),done_equal=bool(out[389]==before[389]),alpha_equal=bool(out[388]==before[388]),acceleration_fp32_equal=bool(np.array_equal(out[:54].astype('float32'),before[:54].astype('float32')))))
    actual=dict(acceleration=out[:54],force=out[64:292],reaction=out[320:374],cost=out[384],norm=out[385])
    for name,value in actual.items():maximum[name]=max(maximum[name],float(abs(value-v[name][lane]).max()))
   p=folder/f"host-affine-diagnostic-v1-{row['step']}-{row['state']}.npz";np.savez_compressed(p,raw=np.stack(outputs));sources[str(p)]=digest(p);report['records'].append(dict(**row,max_errors=maximum))
  report.update(passed=True,environments=160,diagnostic_completed=True,objective_change_reassociated=True)
 finally:write_json(path,{**report,'checked_at':now()})
 print('FP64_SEARCH_HOST_PASS',report['records'],flush=True)

if __name__=='__main__':main()
