"""Original FP64 kinematics, one device RISC core per nominal-model environment."""
import numpy as np
from .storage import ROOT
from .mujoco_precision_kinematics import OUTPUTS


class DeviceBatchKinematics:
    def __init__(self,device,utils,real,integer,private_state):
        import torch,ttnn
        self.tt,self.device,self.utils=ttnn,device,utils
        grid=device.compute_with_storage_grid_size()
        shape=tuple(private_state.shape)
        if len(shape)!=2 or shape[1]!=224 or private_state.dtype!=ttnn.uint32:
            raise ValueError('Batched private FP64 state requires UINT32 [batch,224]')
        self.batch_size=b=shape[0]
        if not 1<=b<=grid.x*grid.y:raise ValueError('One available core per environment required')
        if real.shape!=(2048,) or real.dtype!=np.float64 or integer.shape!=(1024,) or integer.dtype!=np.int32:
            raise ValueError('Original nominal model metadata required')
        self.state=private_state
        self.cores=[ttnn.CoreCoord(i%grid.x,i//grid.x) for i in range(b)]
        def upload(value,dtype):
            return ttnn.from_torch(torch.from_numpy(value.copy()),dtype=dtype,layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
        self.real=upload(real.view('uint32').reshape(2,2048),ttnn.uint32)
        self.integer=upload(integer.reshape(1,1024),ttnn.int32)
        self.outputs=[upload(np.zeros((b,*shape),dtype='float32'),ttnn.float32) for _,shape in OUTPUTS]
        self.raw=upload(np.zeros((b*26,256),dtype='uint32'),ttnn.uint32)

    def __call__(self):
        tt=self.tt;tensors=[self.state,self.real,self.integer,*self.outputs,self.raw]
        cores=tt.CoreRangeSet([tt.CoreRange(c,c) for c in self.cores]);args=tt.RuntimeArgs()
        for env,c in enumerate(self.cores):args[c.x][c.y]=[*[t.buffer_address() for t in tensors],env]
        accessors=[v for t in tensors for v in tt.TensorAccessorArgs(t).get_compile_time_args()]
        kernel=tt.KernelDescriptor(kernel_source=str(ROOT/'tt_isaac/kernels/mujoco_batch_kinematics_reader.cpp'),core_ranges=cores,
            compiler_include_paths=[str(ROOT/'tt_isaac/kernels')],compile_time_args=accessors,runtime_args=args,config=tt.ReaderConfigDescriptor())
        cb=tt.CBDescriptor(total_size=65536,core_ranges=cores,format_descriptors=[tt.CBFormatDescriptor(buffer_index=0,data_format=tt.uint32,page_size=4096)])
        tt.generic_op(tensors,tt.ProgramDescriptor(kernels=[kernel],cbs=[cb],semaphores=[]))
        return self.outputs
