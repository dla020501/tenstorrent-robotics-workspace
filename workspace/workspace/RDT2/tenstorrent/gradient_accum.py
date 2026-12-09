"""One native program per FP32 gradient accumulation or final batch scaling.

Immutable DRAM descriptors keep runtime arguments bounded for the complete
FM parameter set. All gradient values and sums remain on the device.
"""
import struct
from pathlib import Path

import torch
import ttnn


class Fp32GradientAccumulator:
    def __init__(self,parameters):
        self.parameters=parameters
        self.sums={}
        self.count=0
        self.finished=False
        self.program=None

    def reset(self):
        self.count=0
        self.finished=False

    def add(self):
        assert not self.finished
        gradients=[p.get_grad() for p in self.parameters.values()]
        assert gradients and all(p.is_grad_initialized() for p in self.parameters.values())
        if not self.sums:
            for name,value in zip(self.parameters,gradients):
                self.sums[name]=ttnn.empty(tuple(value.shape),dtype=ttnn.float32,layout=ttnn.TILE_LAYOUT,device=value.device())
        self.dispatch(gradients,0 if self.count==0 else 1,1.0)
        self.count+=1

    def finish(self):
        assert self.count>0 and not self.finished
        self.dispatch(list(self.sums.values()),2,1.0/self.count)
        for name,p in self.parameters.items():p.set_grad(self.sums[name])
        self.finished=True

    def dispatch(self,gradients,mode,scale):
        device=gradients[0].device()
        commands=[]
        for value,total in zip(gradients,self.sums.values()):
            assert tuple(value.shape)==tuple(total.shape) and tuple(value.shape)[:2]==(1,1)
            assert value.layout==ttnn.TILE_LAYOUT and value.dtype in (ttnn.bfloat16,ttnn.float32) and value.device()==device
            rows,cols=tuple(value.shape)[-2:]
            commands.append([value.buffer_address(),total.buffer_address(),((rows+31)//32)*((cols+31)//32),int(value.dtype==ttnn.bfloat16)]+[0]*28)
        table=ttnn.to_device(ttnn.from_torch(torch.tensor(commands,dtype=torch.uint32),dtype=ttnn.uint32,layout=ttnn.ROW_MAJOR_LAYOUT),device)
        accessor=list(ttnn.TensorAccessorArgs(table).get_compile_time_args())
        assert accessor[1]==128
        assert all(list(ttnn.TensorAccessorArgs(t).get_compile_time_args())[0]==accessor[0] for t in [*gradients,*self.sums.values()])
        grid=device.compute_with_storage_grid_size();cores=grid.x*grid.y
        if self.program is None:
            coords=[ttnn.CoreCoord(i%grid.x,i//grid.x) for i in range(cores)]
            ranges=ttnn.CoreRangeSet([ttnn.CoreRange(c,c) for c in coords])
            config=ttnn.ComputeConfigDescriptor()
            config.fp32_dest_acc_en=True;config.dst_full_sync_en=True
            config.math_approx_mode=False;config.math_fidelity=ttnn.MathFidelity.HiFi4
            config.unpack_to_dest_mode=[ttnn.UnpackToDestMode.Default if i in (5,6) else ttnn.UnpackToDestMode.UnpackToDestFp32 for i in range(64)]
            root=Path(__file__).parent/'kernels'
            kernels=[ttnn.KernelDescriptor(kernel_source=str((root/f'gradient_accum_{name}.cpp').resolve()),core_ranges=ranges,
                compile_time_args=[cores]+([] if name=='compute' else accessor),runtime_args=[(c,[i]) for i,c in enumerate(coords)],
                common_runtime_args=[],config=cfg) for name,cfg in [('reader',ttnn.ReaderConfigDescriptor()),('compute',config),('writer',ttnn.WriterConfigDescriptor())]]
            cbs=[ttnn.CBDescriptor(total_size=2*size,core_ranges=ranges,format_descriptors=[ttnn.CBFormatDescriptor(
                buffer_index=i,data_format=dtype,page_size=size)]) for i,size,dtype in
                [(0,2048,ttnn.bfloat16),(1,4096,ttnn.float32),(2,4096,ttnn.float32),(3,4096,ttnn.float32),(5,128,ttnn.uint32),(6,128,ttnn.uint32)]]
            descriptor=ttnn.ProgramDescriptor(kernels=kernels,cbs=cbs,semaphores=[])
            self.program=device,kernels,descriptor
        owner,kernels,descriptor=self.program
        assert owner==device
        bits=struct.unpack('<I',struct.pack('<f',scale))[0]
        for name,kernel in zip(['reader','compute','writer'],kernels):
            kernel.common_runtime_args=[len(commands),mode,bits] if name=='compute' else [table.buffer_address(),len(commands),mode]
        descriptor.kernels=kernels
        ttnn.generic_op([table,*gradients,*self.sums.values()],descriptor)
