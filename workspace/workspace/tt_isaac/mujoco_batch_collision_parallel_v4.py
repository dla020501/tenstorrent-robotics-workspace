"""Parallel reset/pack of unchanged original contact slots, with disjoint writes."""
from .storage import ROOT
from .mujoco_batch_collision_runtime_v5 import BatchCollision as PreviousCollision

class BatchCollision(PreviousCollision):
    def launch(self,name,tensors,extra,size):
        mapping={'mujoco_batch_collision_reset_reader.cpp':'mujoco_batch_collision_parallel_reset_reader_v3.cpp','mujoco_batch_collision_pack_reader.cpp':'mujoco_batch_collision_parallel_pack_reader_v2.cpp'}
        if name not in mapping:return super().launch(name,tensors,extra,size)
        tt=self.tt;grid=self.device.compute_with_storage_grid_size();lanes=min(32,(grid.x*grid.y)//self.b)
        if lanes<1 or ((12495+lanes*8-1)//(lanes*8))*32>8192:raise ValueError('Contact partition exceeds distance scratch capacity')
        coords=[tt.CoreCoord(i%grid.x,i//grid.x) for i in range(self.b*lanes)]
        cores=tt.CoreRangeSet([tt.CoreRange(c,c) for c in coords]);args=tt.RuntimeArgs()
        for i,c in enumerate(coords):args[c.x][c.y]=[*[t.buffer_address() for t in tensors],i//lanes,i%lanes,lanes]
        accessors=[v for t in tensors for v in tt.TensorAccessorArgs(t).get_compile_time_args()]
        kernel=tt.KernelDescriptor(kernel_source=str(ROOT/'tt_isaac/kernels'/mapping[name]),core_ranges=cores,compile_time_args=accessors,runtime_args=args,config=tt.ReaderConfigDescriptor())
        cb=tt.CBDescriptor(total_size=16384,core_ranges=cores,format_descriptors=[tt.CBFormatDescriptor(buffer_index=0,data_format=tt.uint32,page_size=4096)])
        tt.generic_op(tensors,tt.ProgramDescriptor(kernels=[kernel],cbs=[cb],semaphores=[]))
