"""Device instruction stream for fixed-shape RDT arithmetic and adjoints.

Only addresses, shapes and opcodes are assembled on the host. Each dispatch
gets an immutable DRAM command table; runtime arguments and compiled code
stay bounded when the number of tensors or phases grows.
"""
from pathlib import Path

import torch
import ttnn


class ProgramSequence:
    """Join native stage instructions and buffer dependencies before dispatch."""
    def __init__(self):
        self.tensors=[]
        self.phases=[]
        self.indices={}

    def append(self,tensors,phases):
        indices=[]
        for tensor in tensors:
            key=(tensor.buffer_address(),tensor.dtype)
            if key not in self.indices:
                self.indices[key]=len(self.tensors)
                self.tensors.append(tensor)
            indices.append(self.indices[key])
        for phase in phases:
            p=list(phase)
            for index in [1,2,3]+([13,14] if len(p) in (15,18) else []):
                p[index]=indices[p[index]]
            self.phases.append(p)


def dispatch_program(tensors,phases,programs):
    if isinstance(programs,ProgramSequence):
        programs.append(tensors,phases)
        return
    device=tensors[0].device()
    formats=[int(t.dtype==ttnn.bfloat16) for t in tensors]
    assert all(t.device()==device and t.layout==ttnn.TILE_LAYOUT and
               t.dtype in (ttnn.bfloat16,ttnn.float32) for t in tensors)
    commands=[]
    for phase in phases:
        p=list(phase)
        assert len(p) in (13,15,16,18) and p[0] in range(15)
        a,b,out=p[1:4]
        if not formats[out]:p[12]=0
        assert formats[out]==bool(p[12])
        seed=p[13] if len(p) in (15,18) else 0
        second=p[14] if len(p) in (15,18) else out
        offsets=p[-3:] if len(p) in (16,18) else [0,0,0]
        assert all(isinstance(v,int) and v>=0 for v in offsets)
        if p[0]==5:
            assert formats[seed]==formats[a] and formats[second]==formats[out]
        command=[p[0],tensors[a].buffer_address(),tensors[b].buffer_address(),tensors[out].buffer_address(),
                 *p[4:13],formats[a],formats[b],tensors[seed].buffer_address(),tensors[second].buffer_address(),*offsets]
        assert len(command)==20
        commands.append(command+[0]*12)
    columns=max([p[5]//32 for p in phases if p[0] in (1,2,7,8)]+
                [p[9]*(p[4]//32) for p in phases if p[0]==12]+[1])
    if columns in programs:
        topology=programs[columns][3]
    else:
        grid=device.compute_with_storage_grid_size()
        coords=[ttnn.CoreCoord(i%grid.x,i//grid.x) for i in range(grid.x*grid.y)]
        physical=[device.worker_core_from_logical_core(c) for c in coords]
        axes=[]
        for values in [sorted({c.x for c in physical}),sorted({c.y for c in physical})]:
            spans=[]
            for value in values:
                if spans and value==spans[-1][1]+1:spans[-1][1]=value
                else:spans.append([value,value])
            axes.append(spans)
        rectangles=[[x0,y0,x1,y1,(x1-x0+1)*(y1-y0+1)]
                    for x0,x1 in axes[0] for y0,y1 in axes[1]]
        assert {(x,y) for x0,y0,x1,y1,_ in rectangles for x in range(x0,x1+1) for y in range(y0,y1+1)}=={(c.x,c.y) for c in physical}
        topology=[len(rectangles),*[v for r in rectangles for v in r]]
        assert len(topology)<=2*len(physical)
        topology += [0]*(2*len(physical)-len(topology))
    padded=topology+[0]*((-len(topology))%32)
    commands += [padded[i:i+32] for i in range(0,len(padded),32)]
    host=ttnn.from_torch(torch.tensor(commands,dtype=torch.uint32),dtype=ttnn.uint32,layout=ttnn.ROW_MAJOR_LAYOUT)
    table=ttnn.to_device(host,device,memory_config=ttnn.DRAM_MEMORY_CONFIG)
    accessor=list(ttnn.TensorAccessorArgs(table).get_compile_time_args())
    assert accessor[1]==128
    assert all(len(a)==2 and a[0]==accessor[0] for a in
               [list(ttnn.TensorAccessorArgs(t).get_compile_time_args()) for t in tensors])
    if columns in programs:
        owner,kernels,program,topology=programs[columns]
        assert owner==device
    else:
        cores=grid.x*grid.y
        ranges=ttnn.CoreRangeSet([ttnn.CoreRange(c,c) for c in coords])
        config=ttnn.ComputeConfigDescriptor()
        config.fp32_dest_acc_en=True
        config.dst_full_sync_en=True
        config.math_approx_mode=False
        config.math_fidelity=ttnn.MathFidelity.HiFi4
        config.unpack_to_dest_mode=[ttnn.UnpackToDestMode.Default if i in (15,16) else
                                   ttnn.UnpackToDestMode.UnpackToDestFp32 for i in range(64)]
        root=Path(__file__).parent/'kernels'
        kernels=[ttnn.KernelDescriptor(kernel_source=str((root/f'resident_program_{name}.cpp').resolve()),
            core_ranges=ranges,compile_time_args=[cores]+([] if name=='compute' else accessor)+[columns],
            runtime_args=[(c,[i,physical[0].x,physical[0].y] if name=='writer' else [i]) for i,c in enumerate(coords)],
            common_runtime_args=[],config=cfg)
            for name,cfg in [('reader',ttnn.ReaderConfigDescriptor()),('compute',config),('writer',ttnn.WriterConfigDescriptor())]]
        pages=[2,8,1,2,8,1,8,1,2,columns,columns,columns,1,1,columns,1,1,1,1,1,2,8,columns,columns,1,1,1]
        cbs=[ttnn.CBDescriptor(total_size=count*(128 if i in (15,16) else 2048 if i in (8,17,18,19,20,21,22,23) else 4096),
            core_ranges=ranges,format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i,
                data_format=ttnn.uint32 if i in (15,16) else ttnn.bfloat16 if i in (8,17,18,19,20,21,22,23) else ttnn.float32,
                page_size=128 if i in (15,16) else 2048 if i in (8,17,18,19,20,21,22,23) else 4096)])
            for i,count in enumerate(pages)]
        semaphores=[ttnn.SemaphoreDescriptor(id=i,core_ranges=ranges,initial_value=0) for i in range(2)]
        program=ttnn.ProgramDescriptor(kernels=kernels,cbs=cbs,semaphores=semaphores)
        programs[columns]=device,kernels,program,topology
    for name,kernel in zip(['reader','compute','writer'],kernels):
        kernel.common_runtime_args=([len(phases)] if name=='compute' else
            [table.buffer_address(),len(phases)])
    program.kernels=kernels
    # Include the command tensor as an input so its lifetime follows the
    # queued operation; a later dispatch never mutates this command buffer.
    ttnn.generic_op([table,*tensors],program)
