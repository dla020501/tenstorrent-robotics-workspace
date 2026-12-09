"""Original-scene iteration planning against pinned SDK count reduction.

This prepares a missing backend feature; it does not certify the existing
four-substep runtime or the installed Kit's schema version.
"""
import ctypes
import itertools
import os
from pathlib import Path
import subprocess

import numpy as np

from .storage import DATA,ROOT,read_json,write_json,now
from .decplm_parameter_world import digest


def run():
    os.environ['JAX_PLATFORMS']='cpu'
    import jax
    import mujoco
    from .jax_tgs_iteration_plan import function
    directory=DATA/'decplm/tgs-iteration-plan';directory.mkdir(exist_ok=True)
    sdk=ROOT/'third_party/PhysX-5.4.2/physx'
    source=sdk/'source/lowleveldynamics/src/DyTGSDynamics.cpp';text=source.read_text()
    start=text.index('const PxU16 iterWord = core.solverIterationCounts;')
    stop=text.index('//const Cm::SpatialVector',start)
    original=text[start:stop]
    if 'iterWord & 0xff' not in original or 'iterWord >> 8' not in original:raise ValueError('Pinned TGS count source changed')
    cpp=directory/'count-oracle.cpp'
    cpp.write_text('#include "foundation/PxMath.h"\nusing namespace physx;\nextern "C" void counts(const PxU16* words, PxU32 count, PxU32* out) {\n'
        'PxU32 localMaxPosIter=0,localMaxVelIter=0;\nfor (PxU32 i=0;i<count;++i) {\n'+
        original.replace('core.solverIterationCounts','words[i]')+'}\nout[0]=localMaxPosIter;out[1]=localMaxVelIter;\n}\n')
    shared=directory/'count-oracle.so'
    subprocess.run(['c++','-std=c++17','-shared','-fPIC','-O2','-I'+str(sdk/'include'),str(cpp),'-o',str(shared)],check=True,capture_output=True,text=True)
    lib=ctypes.CDLL(str(shared));lib.counts.argtypes=[ctypes.c_void_p,ctypes.c_uint32,ctypes.c_void_p]
    def oracle(requests):
        words=(requests[:,0].astype(np.uint16)|(requests[:,1].astype(np.uint16)<<8)).copy()
        result=np.zeros(2,np.uint32);lib.counts(words.ctypes.data,len(words),result.ctypes.data);return result
    root=DATA/'decplm';m=mujoco.MjModel.from_binary_path(str(root/'tgs-island/connected/properties.mjb'))
    plan,roots,edges=function(m);compiled=jax.jit(plan)
    authoring=read_json(root/'tgs-source-bindings/authoring.json');schema=read_json(root/'tgs-source-bindings/documented-defaults.json')
    actor=authoring['articulation_after'][0]
    requests=np.array([[schema['documented_payload_position_iterations'],schema['documented_payload_velocity_iterations']]
        if root_id==m.body('payload').id else [actor['position_iterations'],actor['velocity_iterations']] for root_id in roots],np.float32)
    report=dict(state='checking',passed=False,graph_cases=[],actual_native_frames=[],actor_roots=roots.tolist(),requests=requests.tolist(),
        source_sha256={str(p):digest(p) for p in (Path(__file__),Path(__file__).with_name('jax_tgs_iteration_plan.py'),source,cpp)},
        inputs_sha256={str(p):digest(p) for p in (root/'tgs-source-bindings/authoring.json',root/'tgs-source-bindings/documented-defaults.json')},
        actual_kit_schema_version_verified=False,native_iteration_runtime_verified=False,complete_physx_tgs_verified=False,
        scope='Full54DoF/57position source-scene component masks and minimum actor iteration requests; actual pinned SDK bitfield/max source, CPU only; not GPU batching/scheduling or native16/1 solver verification')
    def check(flags):
        result={k:np.asarray(v) for k,v in compiled(np.array(flags,np.float32),requests,np.array(.005,np.float32)).items()}
        # Independent host graph walk defines membership; actual SDK reduction
        # supplies count ordering/encoding for each selected actor component.
        adjacency=[set([i]) for i in range(3)]
        for enabled,(a,b) in zip(flags,edges):
            if enabled:adjacency[a].add(int(b));adjacency[b].add(int(a))
        for i in range(3):
            found={i};pending=[i]
            while pending:
                for j in adjacency[pending.pop()]-found:found.add(j);pending.append(j)
            selected=np.array(sorted(found));np.testing.assert_array_equal(result['counts'][i],oracle(requests[selected]))
            np.testing.assert_array_equal(np.flatnonzero(result['reach'][i]),selected)
            assert result['dof_mask'][i].sum()<=m.nv and result['qpos_mask'][i].sum()<=m.nq
            np.testing.assert_allclose(result['sub_dt'][i]*result['counts'][i,0],.005,atol=1e-9,rtol=0)
        return result
    for flags in itertools.product((0,1),repeat=3):
        r=check(flags);report['graph_cases'].append(dict(edges=list(flags),counts=r['counts'].tolist(),component=r['component'].tolist()))
    runtime=read_json(root/'runtime/schema.json')
    with np.load(root/'runtime/initial.npz') as a:pairs=a[str(runtime['names']['contact.geom'])]
    keys=np.unique(pairs,axis=0);geometry_roots=m.body_rootid[m.geom_bodyid[keys]]
    native=read_json(root/'tgs-island/connected/native.json')
    for step in native['steps']:
        file=root/'tgs-island/connected'/step['file']
        if digest(file)!=step['output_sha256']:raise ValueError('Actual native topology recording changed')
        with np.load(file) as a:ids=a['prepared_manager_ids']
        flags=np.zeros(3,np.float32)
        for pair in geometry_roots[ids]:
            if 0 in pair or pair[0]==pair[1]:continue
            a,b=sorted(int(np.flatnonzero(roots==r)[0]) for r in pair)
            flags[np.flatnonzero(np.all(edges==[a,b],axis=1))]=1
        r=check(flags)
        report['actual_native_frames'].append(dict(step=step['index'],file=str(file),sha256=digest(file),
            edges=flags.tolist(),counts=r['counts'].tolist(),sub_dt=r['sub_dt'].tolist(),bias=r['bias'].tolist()))
    stablehlo=str(compiled.lower(np.zeros(3,np.float32),requests,np.array(.005,np.float32)).compiler_ir(dialect='stablehlo'))
    if 'stablehlo.gather' in stablehlo:raise ValueError('Unsupported gather in native iteration planner')
    (directory/'plan.stablehlo.mlir').write_text(stablehlo)
    report.update(state='checked',passed=True,checked_at=now(),minimum_component_iteration_requests_verified=True)
    write_json(directory/'reference.json',report)
    return report


if __name__=='__main__':
    result=run();print(dict(passed=result['passed'],graphs=len(result['graph_cases']),full_scene_frames=len(result['actual_native_frames']),requests=result['requests']))
