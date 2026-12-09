"""Three native programs for batched FP32 L2 gradient clipping.

Shapes and addresses are host metadata. Norms, the coefficient and in-place
gradient scaling stay on device, including logical padding exclusion.
"""
import struct
from pathlib import Path

import ttnn


class Fp32ClipGradNorm:
    def __init__(self,parameters,max_norm=1.0,parallel_tiles=False):
        assert max_norm >= 0
        self.parameters,self.max_norm = parameters,max_norm
        self.specs = None
        self.programs = []
        self.parallel_tiles=parallel_tiles

    def __call__(self,scale=True):
        gradients = [p.get_grad() for p in self.parameters.values()
                     if p.get_requires_grad() and p.is_grad_initialized()]
        assert gradients
        device = gradients[0].device()
        assert all(g.dtype == ttnn.float32 and g.layout == ttnn.TILE_LAYOUT and g.device() == device
                   and tuple(g.shape)[:2] == (1,1) for g in gradients)
        specs = [tuple(g.shape)[-2:] for g in gradients]
        grid = device.compute_with_storage_grid_size()
        work=[]
        for index,(rows,cols) in enumerate(specs):
            tiles=((rows+31)//32)*((cols+31)//32)
            chunks=min(grid.x*grid.y,(tiles+127)//128) if self.parallel_tiles else 1
            width=(tiles+chunks-1)//chunks
            work.extend((index,first,min(width,tiles-first)) for first in range(0,tiles,width))
        assert len({g.buffer_address() for g in gradients}) == len(gradients)
        if self.specs is None:
            self.specs = specs
            self.device = device
            self.partial = ttnn.empty((1,1,32*len(work),32),dtype=ttnn.float32,
                layout=ttnn.TILE_LAYOUT,device=device,memory_config=ttnn.DRAM_MEMORY_CONFIG)
            self.norm,self.coefficient = [ttnn.empty((1,1,1,1),dtype=ttnn.float32,
                layout=ttnn.TILE_LAYOUT,device=device,memory_config=ttnn.DRAM_MEMORY_CONFIG) for _ in range(2)]
        assert self.specs == specs and self.device == device
        tensors = [*gradients,self.partial,self.norm,self.coefficient]
        accessors = ttnn.TensorAccessorArgs(gradients[0]).get_compile_time_args()
        assert all(ttnn.TensorAccessorArgs(t).get_compile_time_args() == accessors for t in tensors)
        common = [self.partial.buffer_address(),self.norm.buffer_address(),self.coefficient.buffer_address()]
        for phase in range(3 if scale else 2):
            count = 1 if phase == 1 else min(len(work),grid.x*grid.y)
            coordinates = [ttnn.CoreCoord(i%grid.x,i//grid.x) for i in range(count)]
            runtime = []
            for core,coord in enumerate(coordinates):
                indices = list(range(core,len(work),count)) if phase != 1 else []
                args = [len(indices)]
                for index in indices:
                    gradient,first,tiles=work[index]
                    args.extend([gradients[gradient].buffer_address(),*specs[gradient],index])
                    if self.parallel_tiles:args.extend([first,tiles])
                runtime.append((coord,args))
            if len(self.programs) <= phase:
                ranges = ttnn.CoreRangeSet([ttnn.CoreRange(c,c) for c in coordinates])
                header = [len(work),struct.unpack('<I',struct.pack('<f',self.max_norm))[0],phase,int(self.parallel_tiles)]
                config = ttnn.ComputeConfigDescriptor()
                config.fp32_dest_acc_en = True
                config.dst_full_sync_en = True
                config.math_approx_mode = False
                config.math_fidelity = ttnn.MathFidelity.HiFi4
                config.unpack_to_dest_mode = [ttnn.UnpackToDestMode.UnpackToDestFp32]*64
                root = Path(__file__).parent/'kernels'
                kernels = [ttnn.KernelDescriptor(kernel_source=str((root/f'clip_grad_{name}.cpp').resolve()),
                    core_ranges=ranges,compile_time_args=header+([] if name=='compute' else accessors),
                    runtime_args=runtime,common_runtime_args=common,config=cfg)
                    for name,cfg in [('reader',ttnn.ReaderConfigDescriptor()),('compute',config),('writer',ttnn.WriterConfigDescriptor())]]
                cbs = [ttnn.CBDescriptor(total_size=pages*size,core_ranges=ranges,
                    format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i,data_format=dtype,page_size=size)])
                    for i,(pages,size,dtype) in enumerate([(2,4096,ttnn.float32),(4,2048,ttnn.bfloat16),
                        (1,4096,ttnn.float32),(1,4096,ttnn.float32),(1,4096,ttnn.float32),(1,4096,ttnn.float32)])]
                descriptor = ttnn.ProgramDescriptor(kernels=kernels,cbs=cbs,semaphores=[])
                self.programs.append((kernels,descriptor))
            kernels,descriptor = self.programs[phase]
            for kernel in kernels:
                kernel.runtime_args = runtime
                kernel.common_runtime_args = common
            descriptor.kernels = kernels
            ttnn.generic_op(tensors,descriptor)
        return self.norm
