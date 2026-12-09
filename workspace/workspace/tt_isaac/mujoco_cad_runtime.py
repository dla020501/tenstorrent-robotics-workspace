"""Full raw CAD device geometry adapter for the two verified kernel families."""
from .storage import ROOT
from .mujoco_nativeccd_noc_runtime import DeviceConvexContacts as RawVertexContacts

KERNELS={'additional':'mujoco_cad_additional_geometry_reader.cpp','plane':'mujoco_cplanemesh_geometry_reader.cpp'}


class DeviceContacts(RawVertexContacts):
    def __init__(self,device,utils,metadata,vertices,slots,family,vertices_tensor=None):
        if family not in KERNELS:raise ValueError('Unsupported verified CAD kernel family')
        if family=='plane' and slots!=4:raise ValueError('Preserve all original4plane/mesh slots')
        self.family=family
        super().__init__(device,utils,metadata,vertices,slots,vertices_tensor)

    def __call__(self,position,rotation):
        tt=self.tt
        if tuple(position.shape)!=(118,3) or tuple(rotation.shape)!=(118,3,3) or position.dtype!=tt.float32 or rotation.dtype!=tt.float32:
            raise ValueError('Preserve complete native FP32 geometry')
        position=tt.to_layout(position,tt.ROW_MAJOR_LAYOUT);rotation=tt.to_layout(rotation,tt.ROW_MAJOR_LAYOUT)
        tensors=[position,rotation,self.metadata,self.vertices,*self.outputs]
        grid=self.device.compute_with_storage_grid_size();n=min(grid.x*grid.y,self.pairs,120)
        coords=[tt.CoreCoord(i%grid.x,i//grid.x) for i in range(n)];cores=tt.CoreRangeSet([tt.CoreRange(p,p) for p in coords]);args=tt.RuntimeArgs()
        for i,p in enumerate(coords):args[p.x][p.y]=[t.buffer_address() for t in tensors]+[i,n,self.pairs,self.slots,self.total]
        accessors=[v for t in tensors for v in tt.TensorAccessorArgs(t).get_compile_time_args()]
        kernel=tt.KernelDescriptor(kernel_source=str(ROOT/'tt_isaac/kernels'/KERNELS[self.family]),core_ranges=cores,
            compiler_include_paths=[str(ROOT/'tt_isaac/kernels')],compile_time_args=accessors,runtime_args=args,config=tt.ReaderConfigDescriptor())
        cb=tt.CBDescriptor(total_size=262144,core_ranges=cores,format_descriptors=[tt.CBFormatDescriptor(buffer_index=0,data_format=tt.uint32,page_size=4096)])
        tt.generic_op(tensors,tt.ProgramDescriptor(kernels=[kernel],cbs=[cb],semaphores=[]))
        values=[tt.slice(t,[0,0],[self.pairs,width],[1,1]) for t,width in zip(self.outputs,(self.slots,self.slots*3,self.slots*9))]
        return [tt.reshape(values[0],(self.pairs*self.slots,)),tt.reshape(values[1],(self.pairs*self.slots,3)),tt.reshape(values[2],(self.pairs*self.slots,3,3))]
