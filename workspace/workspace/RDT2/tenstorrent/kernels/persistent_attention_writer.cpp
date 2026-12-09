#include <cstdint>
#include "persistent_attention_phase.hpp"
#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/endpoints.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"

template<uint32_t I>
void write_phase() {
    constexpr auto p=attention_phase<I>();
    constexpr uint32_t cores=get_ct_arg<0>(),phases=get_ct_arg<1>(),tensors=get_ct_arg<2>();
    constexpr auto acc=TensorAccessorArgs<3+13*phases+tensors+2*p.out>();
    constexpr uint32_t bytes=p.cast?2048:4096;
    TensorAccessor target(acc,get_common_arg_val<uint32_t>(p.out),bytes);
    const uint32_t core=get_arg_val<uint32_t>(0);
    Noc noc(1);
    if constexpr (p.op==0) {
        CircularBuffer output(p.cast?8:3);
        constexpr uint32_t nt=p.n/32,slices=p.m/8;
        for (uint32_t task=core;task<p.heads*nt*slices;task+=cores) {
            const uint32_t head=task/(nt*slices),column=(task/slices)%nt,first=(task%slices)*8;
            const uint32_t tile=(head*(p.m/32)+first/32)*nt+column;
            for (uint32_t r=0;r<8;++r) {
                output.wait_front(1);
                const uint32_t src=output.get_read_ptr(),row=(first+r)%32;
                const uint32_t offset=(row/16)*(bytes/2)+(row%16)*(bytes/64);
                noc.async_write(CoreLocalMem<uint32_t>(src),target,bytes/64,{}, {.page_id=tile,.offset_bytes=offset});
                noc.async_write(CoreLocalMem<uint32_t>(src+bytes/4),target,bytes/64,{}, {.page_id=tile,.offset_bytes=offset+bytes/4});
                noc.async_write_barrier();output.pop_front(1);
            }
        }
    } else if constexpr (p.op==3) {
        CircularBuffer output(8);
        for (uint32_t tile=core;tile<p.heads*(p.m/32)*(p.n/32);tile+=cores) {
            output.wait_front(1);
            noc.async_write(CoreLocalMem<uint32_t>(output.get_read_ptr()),target,2048,{}, {.page_id=tile});
            noc.async_write_barrier();output.pop_front(1);
        }
    } else {
        CircularBuffer output(14);
        constexpr uint32_t columns=p.n/32;
        for (uint32_t head=core;head<p.heads;head+=cores) {
            output.wait_front(columns);
            for (uint32_t col=0;col<columns;++col) {
                noc.async_write(CoreLocalMem<uint32_t>(output.get_read_ptr()+col*4096),target,4096,{}, {.page_id=head*columns+col});
            }
            noc.async_write_barrier();output.pop_front(columns);
        }
    }
    const uint32_t arrival=get_semaphore(0),release=get_semaphore(1);
    noc_semaphore_inc(get_noc_addr(get_arg_val<uint32_t>(1),get_arg_val<uint32_t>(2),arrival),1);
    noc_async_atomic_barrier();
    if (core==0) {
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(arrival),(I+1)*cores);
        noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(release),I+1);
        for (uint32_t peer=1;peer<cores;++peer) {
            const uint32_t x=get_common_arg_val<uint32_t>(tensors+2*peer),y=get_common_arg_val<uint32_t>(tensors+2*peer+1);
            noc_semaphore_set_remote(release,get_noc_addr(x,y,release));
        }
        noc_async_write_barrier();
    }
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(release),I+1);
    if constexpr (I+1<phases) write_phase<I+1>();
}

void kernel_main() {write_phase<0>();}
