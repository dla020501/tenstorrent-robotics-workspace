"""Complete supported collision pipeline with device-side original slot assembly."""
import numpy as np
from .storage import ROOT,DATA,read_json
from .mujoco_cbox_layout import expanded_layout
from .mujoco_batch_broadphase_runtime import DeviceBatchBroadphase
from .mujoco_batch_cad_runtime import DeviceBatchCADContacts
from .mujoco_batch_legacy_runtime import DeviceBatchLegacyContacts
from .mujoco_batch_sphere_runtime import DeviceBatchSphereContacts


def route(flags,batch_size,groups,supported):
    if len(flags)!=batch_size*len(groups) or any(v not in (0,1) for v in flags):raise ValueError('Complete binary per-environment group flags required')
    active=[]
    for i,g in enumerate(groups):
        if any(flags[e*len(groups)+i] for e in range(batch_size)):
            if g['id'] not in supported:raise ValueError('Unsupported active collision group '+g['id'])
            active.append(i)
    return active


class BatchCollision:
    def __init__(self,device,utils,batch_size):
        import torch,ttnn
        self.device,self.utils,self.tt,self.b=device,utils,ttnn,batch_size
        self.schema=expanded_layout(read_json(DATA/'decplm/runtime/schema.json'))[0];self.groups=self.schema['groups'];root=DATA/'decplm/mujoco-adaptive'
        if self.schema['shapes'][str(self.schema['names']['contact.dist'])][0]!=12495:raise ValueError('Original expanded contact layout required')
        self.providers={};self.modes={};self.capacities={}
        with np.load(DATA/'decplm/mujoco-broadphase/fused-v1/metadata.npz') as a:self.broadphase=DeviceBatchBroadphase(device,utils,a,batch_size)
        def upload(a,dtype):return ttnn.from_torch(torch.from_numpy(a.copy()),dtype=dtype,layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
        with np.load(root/'cplanemesh-v1/geometry.npz') as a:vertices=a['vertices'].copy()
        shared=upload(vertices.view('uint32'),ttnn.uint32)
        def install(g,provider,mode,capacity):
            if g in self.providers:raise ValueError('Duplicate collision provider '+g)
            spec=next(s for s in self.groups if s['id']==g)
            if provider.pairs!=spec['pair_count'] or provider.slots!=spec['slots_per_pair']:raise ValueError('Original slot geometry mismatch '+g)
            self.providers[g]=provider;self.modes[g]=mode;self.capacities[g]=capacity
        for spec in read_json(root/'cad-extended-scene-v1/contract.json')['groups']:
            family=spec['family']
            with np.load(root/'cad-extended-scene-v1'/(family+'-metadata.npz')) as a:meta=a['packed'][spec['start']:spec['stop']].copy()
            install(spec['group'],DeviceBatchCADContacts(device,utils,meta,vertices,spec['slots'],family,batch_size,shared),2,3 if family=='plane' else 1)
        for name in ('nativeccd-noc-scene-v1','cad-legacy-scene-v1','nativeccd-scene-v1','nativeccd-box-scene-v1'):
            c=read_json(root/name/'contract.json');seen=set()
            with np.load(root/name/'metadata.npz') as a:meta=a['packed'].copy()
            for spec in c['cases']:
                g=spec['group']
                if g in seen:continue
                seen.add(g);part=meta[spec['start']:spec['stop']]
                if name in ('nativeccd-noc-scene-v1','cad-legacy-scene-v1'):p=DeviceBatchCADContacts(device,utils,part,vertices,spec['slots'],'convex',batch_size,shared);mode=2
                else:p=DeviceBatchLegacyContacts(device,utils,part,spec['slots'],'mesh' if name=='nativeccd-scene-v1' else 'boxmesh',batch_size);mode=1
                install(g,p,mode,1)
        for g,family,path,slots in [('g0','plane',root/'cplane-v1/case-0.npz',4),('g14','box',root/'cbox-scene-v1/layout.npz',50),('g5','plane',root/'batch-sphere-v1/plane-metadata.npz',1),('g19','box',root/'batch-sphere-v1/box-metadata.npz',1)]:
            with np.load(path) as a:meta=a['metadata'].copy()
            if slots!=1:meta[:,2:]=meta[:,2:].copy().view('float64').astype('float32').astype('float64').view('uint32')
            cls=DeviceBatchSphereContacts if slots==1 else DeviceBatchLegacyContacts
            install(g,cls(device,utils,meta,slots,family,batch_size),0,slots)
        if len(self.providers)!=46:raise ValueError('All 46 validated providers required')
        b=batch_size;grid=device.compute_with_storage_grid_size()
        if not 1<=b<=grid.x*grid.y:raise ValueError('One assembly core per environment required')
        self.cores=[ttnn.CoreCoord(i%grid.x,i//grid.x) for i in range(b)]
        self.raw=[upload(np.zeros((b*12495,w),dtype='float32'),ttnn.float32) for w in (8,8,16)]
        self.status=upload(np.zeros((b,8),dtype='uint32'),ttnn.uint32)
        self.outputs=[upload(np.zeros(shape,dtype='float32'),ttnn.float32) for shape in ((b,12495),(b,12495,3),(b,12495,3,3))]
        self.calls=0

    def launch(self,name,tensors,extra,size):
        tt=self.tt;cores=tt.CoreRangeSet([tt.CoreRange(c,c) for c in self.cores]);args=tt.RuntimeArgs()
        for env,c in enumerate(self.cores):args[c.x][c.y]=[*[t.buffer_address() for t in tensors],env,*extra]
        accessors=[v for t in tensors for v in tt.TensorAccessorArgs(t).get_compile_time_args()]
        kernel=tt.KernelDescriptor(kernel_source=str(ROOT/'tt_isaac/kernels'/name),core_ranges=cores,compile_time_args=accessors,runtime_args=args,config=tt.ReaderConfigDescriptor())
        cb=tt.CBDescriptor(total_size=size,core_ranges=cores,format_descriptors=[tt.CBFormatDescriptor(buffer_index=0,data_format=tt.uint32,page_size=4096)])
        tt.generic_op(tensors,tt.ProgramDescriptor(kernels=[kernel],cbs=[cb],semaphores=[]))

    def control(self,status):return self.utils.get_control_flags(self.tt.reshape(self.tt.slice(status,[0,0],[self.b,1],[1,1]),(self.b,)))

    def assemble(self,active):
        self.launch('mujoco_batch_collision_reset_reader.cpp',[*self.raw,self.status],[],4096)
        for i in active:
            spec=self.groups[i];g=spec['id'];p=self.providers[g]
            self.launch('mujoco_batch_collision_group_reader.cpp',[*p.outputs,self.broadphase.raw_groups,*self.raw,self.status],[i,spec['contact_start'],p.pairs,p.slots,self.capacities[g],self.modes[g]],16384)
        if any(self.control(self.status)):raise FloatingPointError('Invalid active narrowphase contact output/diagnostic')
        for raw,out,w in zip(self.raw,self.outputs,(1,3,9),strict=True):
            self.tt.copy(self.tt.reshape(self.tt.slice(raw,[0,0],[self.b*12495,w],[1,1]),tuple(out.shape)),out)
        return self.outputs

    def __call__(self,position,rotation):
        self.broadphase(position,rotation)
        if any(self.control(self.broadphase.status)):raise FloatingPointError('Invalid broadphase geometry')
        flags=self.utils.get_control_flags(self.tt.reshape(self.broadphase.groups,(self.b*185,)))
        active=route(flags,self.b,self.groups,self.providers)
        for i in active:
            self.providers[self.groups[i]['id']](position,rotation);self.calls+=1
        return self.assemble(active),flags,active
