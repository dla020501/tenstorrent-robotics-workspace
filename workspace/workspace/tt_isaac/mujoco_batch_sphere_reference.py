"""Pinned original analytic sphere contact ports and independent C fixtures."""
import ctypes,re,subprocess
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_precision_integrator import REVISION


def directory():return DATA/'decplm/mujoco-adaptive/batch-sphere-v1'


def extract(text,name):
    m=re.search(r'^(?:static )?(?:int|void) '+name+r'\(',text,re.M)
    if not m:raise ValueError('Original function missing '+name)
    start=text.index('{',m.start());end=start+1;depth=1
    while depth:depth+=(text[end]=='{')-(text[end]=='}');end+=1
    return text[m.start():end]


def original_oracle(family):
    import mujoco
    first='<geom name="a" type="plane" size="1 1 .1"/>' if family=='plane' else '<body><freejoint/><geom name="a" type="sphere" size="1"/></body>'
    second='sphere' if family=='plane' else 'box'
    m=mujoco.MjModel.from_xml_string('<mujoco><worldbody>'+first+'<body><freejoint/><geom name="b" type="'+second+'" size="1 1 1"/></body></worldbody><contact><pair geom1="a" geom2="b" condim="3"/></contact></mujoco>');d=mujoco.MjData(m);mujoco.mj_forward(m,d)
    return m,d


def evaluate(m,d,metadata,position,rotation):
    import mujoco
    count=[];p=len(metadata);dist=np.ones(p,dtype='float32');pos=np.zeros((p,3),dtype='float32');frame=np.broadcast_to(np.eye(3,dtype='float32'),(p,3,3)).copy()
    for i,(first,second) in enumerate(metadata[:,:2]):
        constants=metadata[i,2:].copy().view('float64');m.geom_size[:]=constants[:6].reshape(2,3);m.geom_rbound[:]=np.linalg.norm(m.geom_size,axis=1);m.pair_margin[0]=constants[6]
        d.geom_xpos[:]=position[[first,second]];d.geom_xmat[:]=rotation[[first,second]].reshape(2,9);mujoco.mj_collision(m,d);n=d.ncon
        if n not in (0,1):raise ValueError('Original single analytic contact required')
        count.append(n)
        if n:dist[i]=d.contact.dist[0];pos[i]=d.contact.pos[0];frame[i]=d.contact.frame[0].reshape(3,3)
    return dict(dist=dist,pos=pos,frame=frame,counts=np.array(count,dtype='uint32'))


def prepare():
    import mujoco
    if mujoco.__version__!='3.3.2':raise ValueError('Pinned C required')
    folder=directory();folder.mkdir(parents=True,exist_ok=True)
    if (folder/'reference.json').exists():raise FileExistsError('Preserve analytic reference')
    raw={}
    for name in ('engine_collision_primitive.c','engine_collision_box.c'):
        raw[name]=subprocess.check_output(['git','-C',str(ROOT/'mujoco'),'show',REVISION+':src/engine/'+name]).decode();(folder/name).write_text(raw[name])
    api=ROOT/'tt_isaac/kernels/mujoco_batch_sphere_api.cpp'
    if api.exists():raise FileExistsError('Preserve analytic port source')
    text=raw['engine_collision_primitive.c'].split('#include',1)[0]+raw['engine_collision_box.c'].split('#include',1)[0]+'\n#include "mujoco_cbox_support.hpp"\nnamespace sphere_contacts {\nusing namespace mujoco_cbox;\n'
    text+='\n'.join([extract(raw['engine_collision_primitive.c'],'mjraw_PlaneSphere'),extract(raw['engine_collision_box.c'],'mju_clampVec'),extract(raw['engine_collision_box.c'],'mjraw_SphereBox')])
    text+='\n}\nextern "C" int analytic_contacts(const double* input,double* output,int family){\nusing namespace mujoco_cbox; mjContact c{}; int n=family?sphere_contacts::mjraw_SphereBox(&c,input[30],input,input+3,input+12,input+15,input+18,input+27):sphere_contacts::mjraw_PlaneSphere(&c,input[30],input,input+3,input+12,input+15,input+18,input+27);\nif(n){make_frame(c.frame);output[0]=c.dist;for(int i=0;i<3;i++)output[1+i]=c.pos[i];for(int i=0;i<9;i++)output[4+i]=c.frame[i];}return n;}\n'
    api.write_text(text);subprocess.run(['g++','-O2','-ffp-contract=off','-shared','-fPIC',str(api),'-o',str(folder/'portable.so')],check=True)
    fn=ctypes.CDLL(str(folder/'portable.so')).analytic_contacts;ptr=ctypes.POINTER(ctypes.c_double);fn.argtypes=[ptr,ptr,ctypes.c_int];fn.restype=ctypes.c_int
    model=mujoco.MjModel.from_binary_path(str(DATA/'decplm/scene-mjx.mjb'));schema=read_json(DATA/'decplm/runtime/schema.json');broad=read_json(DATA/'decplm/mujoco-broadphase/fused-v1/reference.json');hashes={str(p):digest(p) for p in (Path(__file__),api,ROOT/'tt_isaac/kernels/mujoco_cbox_support.hpp',DATA/'decplm/scene-mjx.mjb',DATA/'decplm/runtime/schema.json',DATA/'decplm/runtime/initial.npz',folder/'portable.so',*[folder/n for n in raw])};cases=[]
    with np.load(DATA/'decplm/runtime/initial.npz') as a:geom=a[str(schema['names']['contact.geom'])].copy()
    for family,group in [('plane','g5'),('box','g19')]:
        spec=next(g for g in schema['groups'] if g['id']==group);pairs=geom[spec['contact_start']:spec['contact_stop']];meta=np.zeros((len(pairs),16),dtype='uint32');meta[:,:2]=pairs
        constants=np.c_[model.geom_size[pairs[:,0]],model.geom_size[pairs[:,1]],np.zeros(len(pairs))].astype('float32').astype('float64');meta[:,2:]=constants.view('uint32').reshape(-1,14);np.savez(folder/(family+'-metadata.npz'),metadata=meta)
        m,d=original_oracle(family);inputs=[]
        for row in broad['cases']:
            hashes[row['file']]=digest(row['file'])
            if hashes[row['file']]!=row['sha256']:raise ValueError('Original geometry changed')
            with np.load(row['file']) as a:values=[a[k].copy() for k in (('geom_xpos','geom_xmat') if 'geom_xpos' in a else ('position','rotation'))]
            inputs.append(('original',values))
        first,second=pairs[0];radius=constants[0,3 if family=='plane' else 0];extent=constants[0,3:6]
        for k in range(12):
            p=np.zeros((118,3),dtype='float32');r=np.broadcast_to(np.eye(3,dtype='float32'),(118,3,3)).copy()
            if family=='plane':p[second,2]=radius+(-1.,-.1,-1e-6,0.,1e-6,.1)[k%6];angle=0. if k<6 else .3;c,s=np.cos(angle),np.sin(angle);r[first]=[[c,0,s],[0,1,0],[-s,0,c]]
            else:
                direction=np.array(([1,0,0],[1,1,0],[1,1,1])[k//4],dtype='float64');p[first]=extent*direction+direction/np.linalg.norm(direction)*(radius+(-radius, -1e-6,0.,1e-6)[k%4])
            inputs.append(('boundary', [p,r]))
        for i,(kind,(p,r)) in enumerate(inputs):
            p=p.astype('float32');r=r.astype('float32');wanted=evaluate(m,d,meta,p,r)
            for j,(first,second) in enumerate(pairs):
                x=np.r_[p[first],r[first].ravel(),constants[j,:3],p[second],r[second].ravel(),constants[j,3:6],0.].astype('float64');out=np.zeros(13);count=fn(x.ctypes.data_as(ptr),out.ctypes.data_as(ptr),int(family=='box'))
                if count!=wanted['counts'][j]:raise ValueError('Original analytic contact count mismatch')
                if count:np.testing.assert_allclose(out.astype('float32'),np.r_[wanted['dist'][j],wanted['pos'][j],wanted['frame'][j].ravel()],rtol=1e-6,atol=2e-7)
            file=f'{family}-{i}.npz';np.savez_compressed(folder/file,position=p,rotation=r,**wanted);cases.append(dict(family=family,group=group,index=i,kind=kind,file=file,sha256=digest(folder/file)))
    for family in ('plane','box'):hashes[str(folder/(family+'-metadata.npz'))]=digest(folder/(family+'-metadata.npz'))
    write_json(folder/'reference.json',dict(passed=True,sources_sha256=hashes,cases=cases,original_c_verified=True,checked_at=now()));print('BATCH_SPHERE_REFERENCE_PASS',len(cases),flush=True)

if __name__=='__main__':prepare()
