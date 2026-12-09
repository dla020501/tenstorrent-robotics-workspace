"""Streaming native FP32 cross entropy, including an FP32 scalar reduction.

Each core handles a 32-row group with bounded circular buffers. Both logits
and gradients remain FP32, independent of the SDK's BF16 CE implementation.
"""
import struct
from pathlib import Path
import ttnn
import ttml
from tenstorrent.resident_program import ProgramSequence,dispatch_program
from tenstorrent.resident_expert import linear_forward


def cross_entropy(logits,targets,backward=False):
    assert logits.dtype==ttnn.float32 and logits.layout==ttnn.TILE_LAYOUT
    assert tuple(logits.shape)[:2]==(1,1) and targets.dtype==ttnn.uint32
    assert targets.layout==ttnn.ROW_MAJOR_LAYOUT
    rows,vocab=tuple(logits.shape)[-2:]
    assert tuple(targets.shape)==(1,rows) and rows>0 and vocab>0
    device=logits.device();assert targets.device()==device
    groups=(rows+31)//32;tiles=(vocab+31)//32
    grid=device.compute_with_storage_grid_size();cores=min(groups,grid.x*grid.y)
    coordinates=[ttnn.CoreCoord(i%grid.x,i//grid.x) for i in range(cores)]
    ranges=ttnn.CoreRangeSet([ttnn.CoreRange(c,c) for c in coordinates])
    output=ttnn.empty((1,1,rows,vocab if backward else 1),dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,device=device,memory_config=ttnn.DRAM_MEMORY_CONFIG)
    tensors=[logits,targets,output]
    header=[groups,tiles,vocab,rows,cores,int(backward),struct.unpack('<I',struct.pack('<f',1/rows))[0]]
    accessors=[]
    for tensor in tensors:accessors.extend(ttnn.TensorAccessorArgs(tensor).get_compile_time_args())
    config=ttnn.ComputeConfigDescriptor();config.fp32_dest_acc_en=True;config.dst_full_sync_en=True
    config.math_approx_mode=False;config.math_fidelity=ttnn.MathFidelity.HiFi4
    config.unpack_to_dest_mode=[ttnn.UnpackToDestMode.Default if i==1 else ttnn.UnpackToDestMode.UnpackToDestFp32 for i in range(64)]
    root=Path(__file__).parent/'kernels'
    kernels=[ttnn.KernelDescriptor(kernel_source=str((root/f'fp32_ce_{name}.cpp').resolve()),core_ranges=ranges,
        compile_time_args=header+([] if name=='compute' else accessors),runtime_args=[(c,[i]) for i,c in enumerate(coordinates)],
        common_runtime_args=[t.buffer_address() for t in tensors],config=cfg)
        for name,cfg in [('reader',ttnn.ReaderConfigDescriptor()),('compute',config),('writer',ttnn.WriterConfigDescriptor())]]
    cbs=[ttnn.CBDescriptor(total_size=pages*size,core_ranges=ranges,format_descriptors=[
        ttnn.CBFormatDescriptor(buffer_index=i,data_format=dtype,page_size=size)])
        for i,(pages,size,dtype) in enumerate([(2,4096,ttnn.float32),(1,128,ttnn.uint32),
            (1,4096,ttnn.float32),(1,4096,ttnn.float32),(2,4096,ttnn.float32),(1,4096,ttnn.float32),
            (1,4096,ttnn.float32)])]
    ttnn.generic_op(tensors,ttnn.ProgramDescriptor(kernels=kernels,cbs=cbs,semaphores=[]))
    return output


class FP32CrossEntropy(ttml.autograd.Function):
    @staticmethod
    def forward(ctx,logits,targets,programs):
        value=logits.get_value(ttml.autograd.PreferredPrecision.NATIVE)
        labels=targets.get_value(ttml.autograd.PreferredPrecision.NATIVE)
        losses=cross_entropy(value,labels)
        rows=value.shape[-2]
        weights=ttnn.full((1,1,1,rows),1/rows,dtype=ttnn.float32,layout=ttnn.TILE_LAYOUT,device=value.device())
        sequence=ProgramSequence()
        mean,_=linear_forward(weights,ttnn.transpose(losses,-1,-2),None,sequence)
        dispatch_program(sequence.tensors,sequence.phases,programs)
        ctx.save_for_backward(value,labels)
        return mean

    @staticmethod
    def backward(ctx,dy):
        value,labels=ctx.saved_tensors
        # TTML seeds scalar Tensor.backward() with BF16 ones even for an
        # FP32 loss. Promote that exact seed before FP32 gradient arithmetic.
        assert dy.dtype in (ttnn.bfloat16,ttnn.float32)
        dy=ttnn.typecast(dy,ttnn.float32)
        gradient=cross_entropy(value,labels,True)
        return ttnn.multiply(gradient,dy,fast_and_approximate_mode=False),None
