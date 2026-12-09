"""Direct device C plane-box detector with all four original slots per pair."""
import numpy as np
from .storage import ROOT

class DevicePlaneContacts:
    """Uncaptured device-only detector returning every contact to TTNN arrays."""
    def __init__(self, device, utils, metadata):
        import torch, ttnn
        self.device, self.utils, self.tt = device, utils, ttnn
        self.pairs = len(metadata)
        self.metadata = ttnn.from_torch(torch.from_numpy(metadata.copy()),dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
        self.outputs = [ttnn.from_torch(torch.zeros((self.pairs,width),dtype=dtype),dtype=tdtype,
            layout=ttnn.ROW_MAJOR_LAYOUT,device=device) for width,dtype,tdtype in
            ((64,torch.float32,ttnn.float32),(160,torch.float32,ttnn.float32),(480,torch.float32,ttnn.float32),(8,torch.uint32,ttnn.uint32))]

    def __call__(self, position, rotation):
        tt = self.tt
        if tuple(position.shape) != (118,3) or tuple(rotation.shape) != (118,3,3):
            raise ValueError('Use complete original native geometry arrays')
        if position.dtype != tt.float32 or rotation.dtype != tt.float32:
            raise ValueError('Native geometry must preserve FP32')
        position = tt.to_layout(position,tt.ROW_MAJOR_LAYOUT)
        rotation = tt.to_layout(rotation,tt.ROW_MAJOR_LAYOUT)
        tensors = [position,rotation,self.metadata,*self.outputs]
        grid = self.device.compute_with_storage_grid_size(); n = min(grid.x*grid.y,self.pairs,120)
        coords = [tt.CoreCoord(i%grid.x,i//grid.x) for i in range(n)]
        cores = tt.CoreRangeSet([tt.CoreRange(p,p) for p in coords]); args = tt.RuntimeArgs()
        for i,p in enumerate(coords): args[p.x][p.y] = [t.buffer_address() for t in tensors]+[i,n,self.pairs]
        accessors = [v for t in tensors for v in tt.TensorAccessorArgs(t).get_compile_time_args()]
        kernel = tt.KernelDescriptor(kernel_source=str(ROOT/'tt_isaac/kernels/mujoco_cplane_geometry_reader.cpp'),core_ranges=cores,
            compiler_include_paths=[str(ROOT/'tt_isaac/kernels')],compile_time_args=accessors,runtime_args=args,config=tt.ReaderConfigDescriptor())
        cb = tt.CBDescriptor(total_size=32768,core_ranges=cores,format_descriptors=[tt.CBFormatDescriptor(buffer_index=0,data_format=tt.uint32,page_size=4096)])
        tt.generic_op(tensors,tt.ProgramDescriptor(kernels=[kernel],cbs=[cb],semaphores=[]))
        # Strip only padding after the full50-point buffers, entirely on device.
        dist,pos,frame = [tt.slice(t,[0,0],[self.pairs,width],[1,1]) for t,width in zip(self.outputs,(4,12,36))]
        return [tt.reshape(dist,(self.pairs*4,)),tt.reshape(pos,(self.pairs*4,3)),tt.reshape(frame,(self.pairs*4,3,3))]

