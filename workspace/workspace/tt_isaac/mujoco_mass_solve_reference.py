"""Host-compiled triangular solve check over actual full-scene mass systems."""
import ctypes,subprocess
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now
from .decplm_parameter_world import digest


def prepare():
    folder=DATA/'decplm/mujoco-adaptive/mass-solve-v1';folder.mkdir(parents=True,exist_ok=True)
    path=folder/'reference.json'
    if path.exists():raise FileExistsError('Preserve mass solve reference')
    header=ROOT/'tt_isaac/kernels/mujoco_mass_solve.h'
    wrapper=folder/'wrapper.cpp';wrapper.write_text('#include "mujoco_mass_solve.h"\nextern "C" int solve(const float* a,const float* b,double* x){return mujoco_mass_solve::solve(a,54,b,x);}\n')
    subprocess.run(['c++','-O2','-shared','-fPIC','-I',str(header.parent),str(wrapper),'-o',str(folder/'solve.so')],check=True)
    fn=ctypes.CDLL(str(folder/'solve.so')).solve
    fn.argtypes=[np.ctypeslib.ndpointer(dtype=np.float32,flags='C_CONTIGUOUS'),np.ctypeslib.ndpointer(dtype=np.float32,flags='C_CONTIGUOUS'),np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')];fn.restype=ctypes.c_int
    report=dict(passed=False,cases=[],boundaries=[],sources_sha256={str(p):digest(p) for p in (Path(__file__),header,wrapper)},native_verified=False,connected_physics_verified=False,speedup_verified=False)
    try:
        source=DATA/'decplm/mujoco-adaptive/allrows-solver-v2'
        for i in range(33):
            p=source/f'case-{i}-newton-inputs.npz';report['sources_sha256'][str(p)]=digest(p)
            with np.load(p) as a:mass=a['1'].copy();rhs=a['2'].copy()
            upper=np.ascontiguousarray(np.linalg.cholesky(mass.astype(np.float64)).T,dtype=np.float32)
            expected=np.linalg.solve(upper.astype(np.float64),np.linalg.solve(upper.astype(np.float64).T,rhs.astype(np.float64)))
            actual=np.zeros(54,np.float64);assert fn(upper,rhs,actual)==1
            np.testing.assert_allclose(actual,expected,rtol=1e-11,atol=1e-10)
            # Lower factor is semantically unused, including nonfinite values.
            ignored=upper.copy();ignored[np.tril_indices(54,-1)]=np.nan
            lower=np.zeros(54,np.float64);assert fn(ignored,rhs,lower)==1;np.testing.assert_array_equal(lower,actual)
            np.savez_compressed(folder/f'case-{i}.npz',upper=upper,rhs=rhs,expected=expected,actual=actual,mass=mass)
            report['cases'].append(dict(case=i,passed=True,max_error=float(abs(actual-expected).max())))
        for name in ('zero-diagonal','negative-diagonal','nan-upper','inf-rhs'):
            u=upper.copy();b=rhs.copy()
            if name=='zero-diagonal':u[3,3]=0
            elif name=='negative-diagonal':u[3,3]=-1
            elif name=='nan-upper':u[2,3]=np.nan
            else:b[5]=np.inf
            assert fn(u,b,np.zeros(54,np.float64))==0
            np.savez_compressed(folder/f'boundary-{name}.npz',upper=u,rhs=b)
            report['boundaries'].append(dict(name=name,passed=True))
        report.update(passed=True,outputs_sha256={p.name:digest(p) for p in folder.glob('*.npz')})
    except BaseException as error:report['error']=f'{type(error).__name__}: {error}';raise
    finally:write_json(path,{**report,'checked_at':now()})
    print('MASS_SOLVE_HOST_PASS',len(report['cases']),len(report['boundaries']))


if __name__=='__main__':prepare()
