"""Host validation of the shared scalar broadphase candidate; no device credit."""
import ctypes
from pathlib import Path
import subprocess
import tempfile
import numpy as np
from .storage import ROOT,DATA,write_json,now
from .decplm_parameter_world import digest
from .decplm_replay_probe import BroadphaseOracle


def prepare():
    folder=DATA/'decplm/mujoco-broadphase/fused-v1'
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/'reference.json').exists():raise FileExistsError('Preserve broadphase reference')
    root=DATA/'decplm';oracle=BroadphaseOracle(root)
    pairs=np.stack((oracle.first,oracle.second),axis=1).astype(np.uint32)
    groups=np.repeat(np.arange(len(oracle.starts),dtype=np.uint32),np.diff(np.r_[oracle.starts,len(pairs)]))
    bounds=np.ascontiguousarray(oracle.bounds,dtype=np.float64)
    plane=np.ascontiguousarray(oracle.plane,dtype=np.uint32)
    assert bounds.shape==(118,6) and pairs.shape==(2402,2) and len(oracle.starts)==185
    header=ROOT/'tt_isaac/kernels/mujoco_broadphase_math.h'
    sources=[Path(__file__),header,ROOT/'tt_isaac/decplm_replay_probe.py',root/'scene-mjx.mjb',root/'runtime/schema.json',root/'runtime/initial.npz']
    rows=[]
    with tempfile.TemporaryDirectory() as temporary:
        source=Path(temporary)/'wrapper.cpp';library=Path(temporary)/'reference.so'
        source.write_text('#include "'+str(header)+'"\nextern "C" bool evaluate(const float* p,const float* r,const double* b,const unsigned* pl,const unsigned* pairs,const unsigned* groups,unsigned n,unsigned m,unsigned g,double margin,double* c,double* e,unsigned* hit,unsigned* active) { return mujoco_broadphase::evaluate(p,r,b,pl,pairs,groups,n,m,g,margin,c,e,hit,active); }\n')
        subprocess.run(['c++','-shared','-fPIC','-O2','-ffp-contract=off',str(source),'-o',str(library)],check=True)
        fn=ctypes.CDLL(str(library)).evaluate
        fn.argtypes=[ctypes.c_void_p]*6+[ctypes.c_uint]*3+[ctypes.c_double]+[ctypes.c_void_p]*4
        fn.restype=ctypes.c_bool
        def execute(position,rotation):
            position=np.ascontiguousarray(position,dtype=np.float32);rotation=np.ascontiguousarray(rotation,dtype=np.float32)
            assert position.shape==(118,3) and rotation.shape==(118,3,3)
            center=np.empty((118,3),np.float64);extent=np.empty_like(center)
            hit=np.zeros(2402,np.uint32);active=np.zeros(185,np.uint32)
            good=fn(*[x.ctypes.data for x in (position,rotation,bounds,plane,pairs,groups)],118,2402,185,oracle.margin,*[x.ctypes.data for x in (center,extent,hit,active)])
            return good,hit,active
        paths=sorted((root/'mujoco-adaptive/preconstraint-connected-v2').glob('actual-*.npz'))
        for pattern in ('own-state-[0-9]*.npz','continuation-*-*.npz','forced-switch-*.npz'):
            paths+=sorted((root/'mujoco-adaptive/preconstraint-connected-v2').glob(pattern))
        assert len(paths)==362
        paths+=sorted((root/'mujoco-broadphase/dense-v1').glob('case-*.npz'))
        for index,path in enumerate(paths):
            with np.load(path) as a:
                position=a['geom_xpos'] if 'geom_xpos' in a else a['position']
                rotation=a['geom_xmat'] if 'geom_xmat' in a else a['rotation']
            good,*actual=execute(position,rotation)
            if not good:raise ValueError('Finite complete fixture rejected')
            for value,expected in zip(actual,oracle.evaluate(position,rotation),strict=True):np.testing.assert_array_equal(value,expected)
            rows.append(dict(case=index,file=str(path),sha256=digest(path),passed=True))
        boundaries=[]
        for value in (np.nan,np.inf,-np.inf):
            invalid=position.copy();invalid[117,2]=value
            if execute(invalid,rotation)[0]:raise ValueError('Nonfinite geometry accepted')
            boundaries.append(dict(kind=str(value),passed=True))
    np.savez(folder/'metadata.npz',bounds=bounds,plane=plane,pairs=pairs,pair_groups=groups,margin=oracle.margin)
    write_json(folder/'reference.json',dict(passed=True,cases=rows,boundaries=boundaries,pairs=2402,groups=185,
        sources_sha256={str(p):digest(p) for p in sources},metadata_sha256=digest(folder/'metadata.npz'),
        device_verified=False,connected_physics_verified=False,speedup_verified=False,checked_at=now()))
    print('FUSED_BROADPHASE_CPU_PASS',len(rows),flush=True)


if __name__=='__main__':prepare()
