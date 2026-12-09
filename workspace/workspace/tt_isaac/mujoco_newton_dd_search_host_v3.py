"""Portable FP64 search and stopping compared with JAX CPU oracle."""
import ctypes,subprocess
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed

def main():
 folder=DATA/'decplm/mujoco-adaptive/newton-fp64-search-v1';path=folder/'host-dd-v3.json'
 if path.exists():raise FileExistsError('Preserve host check')
 r=read_json(folder/'reference.json');assert r['passed'] and closed(r['sources_sha256'])
 source=folder/'host-dd-v3.cpp';source.write_text('#include "mujoco_newton_dd_parallel_search_v2.hpp"\nextern "C" void compute(const float* a,const float* m,const float* s,const float* f,const float* j,const float* d,const float* t,const float* free,const double* direction,const double* metadata,double* out,double*){\n using mujoco_dd::Number;Number dir[54],meta[8],parts[64],scratch[4096],raw[400];\n for(unsigned i=0;i<54;i++){dir[i]=Number(direction[i]);}for(unsigned i=0;i<8;i++){meta[i]=Number(metadata[i]);}\n for(unsigned lane=0;lane<4;lane++)mujoco_newton_dd_parallel_search::partial(a,dir,m,free,j,d,t,f,meta,parts+lane*16,scratch,lane,4);\n Number best,alpha;unsigned index=0;\n if(!mujoco_newton_dd_parallel_search::select(parts,4,best,index,alpha)){out[0]=NAN;return;}\n mujoco_newton_dd_parallel_search::finish(a,dir,m,s,free,j,d,t,f,meta,best,index,alpha,raw,scratch);\n for(unsigned i=0;i<400;i++)out[i]=double(raw[i]);\n}\n\n#include <limits>\nextern "C" int special_values(){\n using mujoco_dd::Number;Number nan(std::numeric_limits<double>::quiet_NaN()),inf(std::numeric_limits<double>::infinity()),one(1.);\n return !(nan<=one)&&!(nan>=one)&&!(nan<one)&&!(nan>one)&&!(nan==one)&&(nan!=one)&&(inf>one)&&(inf>=inf)&&(inf==inf);\n}\n')
 binary=folder/'host-dd-v3.so';subprocess.run(['g++','-std=c++17','-O2','-Wall','-Wextra','-Werror','-ffp-contract=off','-shared','-fPIC','-I'+str(ROOT/'tt_isaac/kernels'),str(source),'-o',str(binary)],check=True)
 assert ctypes.CDLL(str(binary)).special_values()==1
 fn=ctypes.CDLL(str(binary)).compute;f=np.ctypeslib.ndpointer(dtype=np.float32,flags='C_CONTIGUOUS');d=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS');fn.argtypes=[f]*8+[d]*4;fn.restype=None
 previous=ctypes.CDLL(str(folder/'host-affine-v3.so')).compute;previous.argtypes=fn.argtypes;previous.restype=None
 h=read_json(folder/'host-affine-v3.json');assert h['passed'] and closed(h['sources_sha256'])
 sources={**h['sources_sha256'],str(folder/'host-affine-v3.json'):digest(folder/'host-affine-v3.json'),**r['sources_sha256'],str(folder/'reference.json'):digest(folder/'reference.json')}
 for p in (folder/'host-affine-v3.so',Path(__file__),source,binary,ROOT/'tt_isaac/kernels/mujoco_newton_dd_parallel_search_v2.hpp',ROOT/'tt_isaac/kernels/mujoco_newton_dd_search_affine_v2.hpp',ROOT/'tt_isaac/kernels/mujoco_dd_number_v2.hpp'):sources[str(p)]=digest(p)
 report=dict(passed=False,sources_sha256=sources,records=[],scope='Portable search only; device execution separate')
 try:
  for row in r['records']:
   with np.load(folder/row['file']) as z:v={k:z[k].copy() for k in z.files}
   maximum={name:0. for name in ('acceleration','force','reaction','cost','norm')};outputs=[]
   for lane in range(16):
    values=[v[f'input_{i}'][lane] for i in range(7)]+[v['free'][lane]]
    values=[np.ascontiguousarray(np.pad(x,[(0,0)]*(x.ndim-1)+[(0,width-x.shape[-1])]),dtype=np.float32) for x,width in zip(values,(64,64,64,16,64,256,256,64))]
    out=np.zeros(400,np.float64);fn(*values,v['direction'][lane],v['metadata'],out,np.zeros(4096,np.float64));outputs.append(out)
    before=np.zeros_like(out);previous(*values,v['direction'][lane],v['metadata'],before,np.zeros(4096,np.float64));np.testing.assert_allclose(out[:386],before[:386],rtol=1e-9,atol=1e-8);assert out[389]==before[389]
    actual=dict(acceleration=out[:54],force=out[64:292],reaction=out[320:374],cost=out[384],norm=out[385]);assert int(out[389])==int(v['done'][lane])
    for name,value in actual.items():np.testing.assert_allclose(value,v[name][lane],rtol=1e-9,atol=1e-8);maximum[name]=max(maximum[name],float(abs(value-v[name][lane]).max()))
   p=folder/f"host-dd-v3-{row['step']}-{row['state']}.npz";np.savez_compressed(p,raw=np.stack(outputs));sources[str(p)]=digest(p);report['records'].append(dict(**row,max_errors=maximum))
  report.update(passed=True,environments=160,done_exact=True,matches_fp64_oracle=True,special_value_ordering_verified=True)
 finally:write_json(path,{**report,'checked_at':now()})
 print('FP64_SEARCH_HOST_PASS',report['records'],flush=True)

if __name__=='__main__':main()
