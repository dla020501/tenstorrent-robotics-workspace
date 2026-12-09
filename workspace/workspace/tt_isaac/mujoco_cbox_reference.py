"""Compare the complete portable C box detector against installed MuJoCo3.3.2."""
import ctypes
from pathlib import Path
import subprocess
import numpy as np

from .storage import ROOT,DATA,read_json,write_json,now
from .decplm_parameter_world import digest


def run():
    import mujoco
    if mujoco.__version__!='3.3.2':raise ValueError('Pinned C runtime3.3.2 required')
    folder=ROOT/'outputs/tt_isaac/cbox-port-v1';folder.mkdir(exist_ok=True)
    if (folder/'reference.json').exists():raise FileExistsError('Preserve prior detector validation')
    sources=[ROOT/'tt_isaac/kernels'/n for n in ('mujoco_cbox_api.cpp','mujoco_cbox_port.hpp','mujoco_cbox_support.hpp')]
    libraries={}
    for kind,extra in [('double',[]),('float',['-DTT_CBOX_FP32'])]:
        library=folder/(kind+'.so')
        subprocess.run(['g++','-std=c++17','-O2','-ffp-contract=off','-fPIC','-shared',*extra,str(sources[0]),'-o',str(library)],check=True)
        scalar=ctypes.c_double if kind=='double' else ctypes.c_float
        f=ctypes.CDLL(str(library)).cbox_contacts;f.argtypes=[ctypes.POINTER(scalar),ctypes.POINTER(scalar)];f.restype=ctypes.c_int
        libraries[kind]=(f,scalar,np.float64 if kind=='double' else np.float32)
    xml='<mujoco><option gravity="0 0 0"/><worldbody><body><freejoint/><geom name="a" type="box" size="1 1 1"/></body><body><freejoint/><geom name="b" type="box" size="1 1 1"/></body></worldbody><contact><pair geom1="a" geom2="b" condim="3"/></contact></mujoco>'
    model=mujoco.MjModel.from_xml_string(xml);data=mujoco.MjData(model);mujoco.mj_forward(model,data)
    def oracle(x):
        model.geom_size[:]=np.stack((x[12:15],x[27:30]));model.geom_rbound[:]=np.linalg.norm(model.geom_size,axis=1)
        model.pair_margin[0]=x[30]
        data.geom_xpos[:]=np.stack((x[:3],x[15:18]));data.geom_xmat[:]=np.stack((x[3:12],x[18:27]))
        mujoco.mj_collision(model,data)
        return np.concatenate((data.contact.dist[:,None],data.contact.pos,data.contact.frame),axis=1).copy()
    def rotation(q):
        q=np.asarray(q);q=q/np.linalg.norm(q);r=np.empty(9);mujoco.mju_quat2Mat(r,q);return r
    cases=[];inputs=[];expected=[];actuals={k:[] for k in libraries};case_sources=[]
    identity=np.eye(3).reshape(-1)
    for angle in (0.,np.pi/4,1e-7,np.pi/2):
        for height in (1.9,2.,2.001,0.):
            inputs.append(np.r_[np.zeros(3),identity,np.ones(3),[0,0,height],rotation([np.cos(angle/2),0,0,np.sin(angle/2)]),np.ones(3),0.])
            case_sources.append(dict(kind='face/edge/boundary',angle=angle,height=height))
    root=DATA/'decplm';schema=read_json(root/'runtime/schema.json');group=next(g for g in schema['groups'] if g['id']=='g14')
    with np.load(root/'runtime/initial.npz') as a:pairs=a[str(schema['names']['contact.geom'])][group['contact_start']:group['contact_stop']:4]
    original=mujoco.MjModel.from_binary_path(str(root/'scene-mjx.mjb'));trajectory=root/'rollouts/mujoco-policy-ground-01'
    recorded={}
    for step in (1,32,400,450,460,461,462,463,476,526,550,600,800,1000,1200):
        path=trajectory/'physics'/f'step-{step:05d}.npz'
        if not path.is_file():continue
        recorded[str(path)]=digest(path)
        with np.load(path) as a:
            p=a['after_geom_xpos'];r=a['after_geom_xmat'].reshape(-1,9)
            for first,second in pairs:
                inputs.append(np.r_[p[first],r[first],original.geom_size[first],p[second],r[second],original.geom_size[second],0.])
                case_sources.append(dict(kind='actual native geometry',step=step,pair=[int(first),int(second)]))
    rng=np.random.default_rng(13007)
    for i in range(512):
        sizes=np.exp(rng.uniform(np.log(.01),np.log(1.),(2,3)));p=rng.normal(size=3)*.2
        delta=rng.normal(size=3);delta/=np.linalg.norm(delta);delta*=np.linalg.norm(sizes)*rng.uniform(0,1.2)
        inputs.append(np.r_[p,rotation(rng.normal(size=4)),sizes[0],p+delta,rotation(rng.normal(size=4)),sizes[1],0. if i%3 else .01])
        case_sources.append(dict(kind='seeded random pair',case=i))
    report=dict(state='running',passed=False,task_success=False,native_verified=False,
        runtime=mujoco.__version__,capacity=50,cases=[],sources_sha256={str(p):digest(p) for p in sources},
        adapter_sha256=digest(__file__),recorded_sources_sha256=recorded,stats={k:dict(failed=0,max_error=0.,max_contacts=0) for k in libraries})
    try:
        for index,(x,source) in enumerate(zip(inputs,case_sources)):
            reference=oracle(x);out_ref=np.full((50,13),np.nan);out_ref[:len(reference)]=reference;expected.append(out_ref)
            row=dict(index=index,source=source,c_contacts=len(reference),variants={})
            for kind,(f,scalar,dtype) in libraries.items():
                values=x.astype(dtype);out=np.full((50,13),np.nan,dtype=dtype)
                count=f(values.ctypes.data_as(ctypes.POINTER(scalar)),out.ctypes.data_as(ctypes.POINTER(scalar)))
                actuals[kind].append(out.copy())
                tolerance=5e-10 if kind=='double' else 3e-5
                error=float(np.max(abs(out[:count]-reference))) if count==len(reference) and count else 0. if count==0==len(reference) else None
                passed=count==len(reference) and (not count or bool(np.allclose(out[:count],reference,rtol=tolerance,atol=tolerance)))
                row['variants'][kind]=dict(passed=passed,contacts=count,max_error=error)
                stats=report['stats'][kind];stats['failed']+=int(not passed);stats['max_contacts']=max(stats['max_contacts'],count)
                if error is not None:stats['max_error']=max(stats['max_error'],error)
            report['cases'].append(row)
        np.savez(folder/'all-cases.npz',inputs=np.array(inputs),expected=np.array(expected),**{k:np.array(v) for k,v in actuals.items()})
        report.update(state='checked',passed=report['stats']['double']['failed']==0,
            fp32_verified=report['stats']['float']['failed']==0,output_sha256=digest(folder/'all-cases.npz'),checked_at=now(),
            scope='Complete face/edge C detector plus original box-driver filtering/frame construction, CPU comparison only; no native/full-trajectory credit')
    finally:write_json(folder/'reference.json',report)
    print('CBOX_PORT_REFERENCE',len(inputs),report['stats'],flush=True)
    return report


if __name__=='__main__':run()
