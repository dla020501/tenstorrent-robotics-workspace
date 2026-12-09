#include <cstdint>
#include "resident_program_phase.hpp"
#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/endpoints.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"

__attribute__((optimize("Os"))) void write_phase(const ResidentPhase& p,uint32_t phase,const volatile uint32_t* coordinates) {
    const uint32_t cores=get_ct_arg<0>();
    constexpr auto acc=TensorAccessorArgs<1>();
    const uint32_t bytes=p.cast?2048:4096;
    TensorAccessor target(acc,p.out,bytes);
    const uint32_t core=get_arg_val<uint32_t>(0);
    Noc noc(1);
    if (p.op==0) {
        CircularBuffer output(p.cast?8:3);
        const uint32_t nt=p.n/32,slices=(p.m+7)/8;
        for (uint32_t task=core;task<p.heads*nt*slices;task+=cores) {
            const uint32_t head=task/(nt*slices),column=(task/slices)%nt,first=(task%slices)*8;
            const uint32_t tile=p.oo+(head*((p.m+31)/32)+first/32)*nt+column;
            for (uint32_t r=0;r<8 && first+r<p.m;++r) {
                output.wait_front(1);
                const uint32_t src=output.get_read_ptr(),row=(first+r)%32;
                if (p.m==1) {
                    // A logical vector is consumed later as a padded tile.
                    // Initialize its padding here instead of exposing stale L1.
                    volatile uint32_t* data=reinterpret_cast<volatile uint32_t*>(src);
                    for (uint32_t word=0;word<bytes/4;++word)
                        if (word>=bytes/256 && (word<bytes/16 || word>=bytes/16+bytes/256)) data[word]=0;
                    noc.async_write(CoreLocalMem<uint32_t>(src),target,bytes,{}, {.page_id=tile});
                    noc.async_write_barrier();output.pop_front(1);
                    continue;
                }
                const uint32_t offset=(row/16)*(bytes/2)+(row%16)*(bytes/64);
                noc.async_write(CoreLocalMem<uint32_t>(src),target,bytes/64,{}, {.page_id=tile,.offset_bytes=offset});
                noc.async_write(CoreLocalMem<uint32_t>(src+bytes/4),target,bytes/64,{}, {.page_id=tile,.offset_bytes=offset+bytes/4});
                noc.async_write_barrier();output.pop_front(1);
            }
        }
    } else if (p.op==7 || p.op==8) {
        CircularBuffer output(p.cast?8:3);
        const uint32_t columns=p.n/32;
        for (uint32_t row=core;row<p.heads*(p.m/32);row+=cores) {
            for (uint32_t col=0;col<columns;++col) {
                output.wait_front(1);
                noc.async_write(CoreLocalMem<uint32_t>(output.get_read_ptr()),target,bytes,{}, {.page_id=p.oo+row*columns+col});
                noc.async_write_barrier();output.pop_front(1);
            }
        }
    } else if (p.op==12) {
        CircularBuffer output(p.cast?8:3);
        for (uint32_t col=core;col<p.n/32;col+=cores) {
            output.wait_front(1);
            noc.async_write(CoreLocalMem<uint32_t>(output.get_read_ptr()),target,bytes,{}, {.page_id=p.oo+col});
            noc.async_write_barrier();output.pop_front(1);
        }
    } else if (p.op>=3) {
        CircularBuffer output(p.cast?8:3),other_output(p.cast?19:26);
        TensorAccessor other(acc,p.second,bytes);
        for (uint32_t tile=core;tile<p.heads*(p.m/32)*(p.n/32);tile+=cores) {
            output.wait_front(1);
            if (p.op==13 && p.tb) {
                // Row insertion preserves the other rows of the destination.
                const uint32_t source=output.get_read_ptr();
                const uint32_t rows=p.ta?p.ta:1;
                for (uint32_t r=0;r<rows;++r) {
                    const uint32_t src=(r/16)*(bytes/2)+(r%16)*(bytes/64);
                    const uint32_t row=p.tb+r,dst=(row/16)*(bytes/2)+(row%16)*(bytes/64);
                    noc.async_write(CoreLocalMem<uint32_t>(source+src),target,bytes/64,{}, {.page_id=p.oo+tile,.offset_bytes=dst});
                    noc.async_write(CoreLocalMem<uint32_t>(source+src+bytes/4),target,bytes/64,{}, {.page_id=p.oo+tile,.offset_bytes=dst+bytes/4});
                }
                noc.async_write_barrier();output.pop_front(1);
                continue;
            }
            noc.async_write(CoreLocalMem<uint32_t>(output.get_read_ptr()),target,bytes,{}, {.page_id=p.oo+tile});
            noc.async_write_barrier();output.pop_front(1);
            if (p.op==5) {
                other_output.wait_front(1);
                noc.async_write(CoreLocalMem<uint32_t>(other_output.get_read_ptr()),other,bytes,{}, {.page_id=tile});
                noc.async_write_barrier();other_output.pop_front(1);
            }
        }
    } else {
        CircularBuffer output(14);
        const uint32_t columns=p.n/32;
        for (uint32_t head=core;head<p.heads;head+=cores) {
            output.wait_front(columns);
            for (uint32_t col=0;col<columns;++col) {
                noc.async_write(CoreLocalMem<uint32_t>(output.get_read_ptr()+col*4096),target,4096,{}, {.page_id=p.oo+head*columns+col});
            }
            noc.async_write_barrier();output.pop_front(columns);
        }
        const uint32_t capacity=get_ct_arg<3>();
        const uint32_t local=core<p.heads?(p.heads-1-core)/cores+1:0;
        const uint32_t padding=(capacity-(local*columns)%capacity)%capacity;
        if (padding) {output.wait_front(padding);output.pop_front(padding);}
    }
    const uint32_t arrival=get_semaphore(0),release=get_semaphore(1);
    noc_semaphore_inc(get_noc_addr(get_arg_val<uint32_t>(1),get_arg_val<uint32_t>(2),arrival),1);
    noc_async_atomic_barrier();
    if (core==0) {
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(arrival),(phase+1)*cores);
        noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(release),phase+1);
        for (uint32_t r=0;r<coordinates[0];++r) {
            const uint32_t x0=coordinates[1+5*r],y0=coordinates[2+5*r],x1=coordinates[3+5*r],y1=coordinates[4+5*r];
            const bool self=get_arg_val<uint32_t>(1)>=x0 && get_arg_val<uint32_t>(1)<=x1 &&
                            get_arg_val<uint32_t>(2)>=y0 && get_arg_val<uint32_t>(2)<=y1;
            const uint32_t destinations=coordinates[5+5*r]-uint32_t(self);
            // NoC 1 traverses multicast rectangles from high to low XY.
            if (destinations) noc_semaphore_set_multicast(release,get_noc_multicast_addr(x1,y1,x0,y0,release),destinations);
        }
        noc_async_write_barrier();
    }
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(release),phase+1);
}

void kernel_main() {
    const uint32_t phases=get_common_arg_val<uint32_t>(1);
    constexpr auto acc=TensorAccessorArgs<1>();
    TensorAccessor commands(acc,get_common_arg_val<uint32_t>(0),128);
    CircularBuffer metadata(16),topology(7);
    metadata.reserve_back(1);
    topology.reserve_back(1);
    Noc noc(1);
    if (get_arg_val<uint32_t>(0)==0) {
        for (uint32_t page=0;page<(2*get_ct_arg<0>()+31)/32;++page)
            noc.async_read(commands,CoreLocalMem<uint32_t>(topology.get_write_ptr()+page*128),128,{.page_id=phases+page},{});
        noc.async_read_barrier();
    }
    for (uint32_t phase=0;phase<phases;++phase) {
        noc.async_read(commands,CoreLocalMem<uint32_t>(metadata.get_write_ptr()),128,{.page_id=phase},{});
        noc.async_read_barrier();
        const auto p=resident_phase(reinterpret_cast<volatile uint32_t*>(metadata.get_write_ptr()));
        write_phase(p,phase,reinterpret_cast<volatile uint32_t*>(topology.get_write_ptr()));
    }
}
