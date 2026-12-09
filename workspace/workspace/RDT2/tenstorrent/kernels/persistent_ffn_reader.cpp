#include <cstdint>
#include "persistent_ffn_phase.hpp"
#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/endpoints.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"

template<uint32_t I>
void read_phase() {
    constexpr auto p=ffn_phase<I>();
    constexpr uint32_t cores=get_ct_arg<0>(),phases=get_ct_arg<1>();
    constexpr auto acc=TensorAccessorArgs<3+11*phases>();
    TensorAccessor x(acc,get_common_arg_val<uint32_t>(p.a),2048);
    TensorAccessor w(acc,get_common_arg_val<uint32_t>(p.b),2048);
    CircularBuffer a(0),b(1),d(2),scratch(6);
    Noc noc(0);
    const uint32_t core=get_arg_val<uint32_t>(0);
    if constexpr (p.op==0) {
        constexpr uint32_t kt=p.k/32,nt=p.n/32,slices=p.m/8,chunk=kt<8?kt:8;
        for (uint32_t task=core;task<nt*slices;task+=cores) {
            const uint32_t column=task/slices,first=(task%slices)*8;
            for (uint32_t k0=0;k0<kt;k0+=chunk) {
                b.reserve_back(chunk);
                const uint32_t cache=scratch.get_write_ptr();
                for (uint32_t k=0;k<chunk;++k) {
                    if (k0+k<kt) {
                        const uint32_t wi=p.tb?(k0+k)*nt+column:column*kt+k0+k;
                        const uint32_t xi=p.ta?(k0+k)*(p.m/32)+first/32:(first/32)*kt+k0+k;
                        noc.async_read(w,CoreLocalMem<uint32_t>(b.get_write_ptr()+k*2048),2048,{.page_id=wi},{});
                        noc.async_read(x,CoreLocalMem<uint32_t>(cache+k*2048),2048,{.page_id=xi},{});
                    } else {
                        volatile uint32_t* wb=reinterpret_cast<volatile uint32_t*>(b.get_write_ptr()+k*2048);
                        volatile uint32_t* xb=reinterpret_cast<volatile uint32_t*>(cache+k*2048);
                        for (uint32_t i=0;i<512;++i) {wb[i]=0;xb[i]=0;}
                    }
                }
                noc.async_read_barrier();b.push_back(chunk);
                for (uint32_t r=0;r<8;++r) {
                    for (uint32_t k=0;k<chunk;++k) {
                        a.reserve_back(1);
                        volatile uint16_t* target=reinterpret_cast<volatile uint16_t*>(a.get_write_ptr());
                        volatile uint16_t* source=reinterpret_cast<volatile uint16_t*>(cache+k*2048);
                        const uint32_t row=(first+r)%32;
                        for (uint32_t col=0;col<32;++col) {
                            const uint32_t sr=p.ta?col:row,sc=p.ta?row:col;
                            const uint32_t index=(sr/16)*512+(sc/16)*256+(sr%16)*16+sc%16;
                            target[(col/16)*256+col%16]=source[index];
                        }
                        a.push_back(1);
                    }
                }
            }
        }
    } else {
        TensorAccessor seed(acc,get_common_arg_val<uint32_t>(p.seed),2048);
        for (uint32_t tile=core;tile<(p.m/32)*(p.n/32);tile+=cores) {
            a.reserve_back(1);b.reserve_back(1);
            noc.async_read(x,CoreLocalMem<uint32_t>(a.get_write_ptr()),2048,{.page_id=tile},{});
            noc.async_read(w,CoreLocalMem<uint32_t>(b.get_write_ptr()),2048,{.page_id=tile},{});
            if constexpr (p.op==2) {
                d.reserve_back(1);
                noc.async_read(seed,CoreLocalMem<uint32_t>(d.get_write_ptr()),2048,{.page_id=tile},{});
            }
            noc.async_read_barrier();a.push_back(1);b.push_back(1);
            if constexpr (p.op==2) d.push_back(1);
        }
    }
    // Mixed matmul/pointwise phases use different push sizes. Drain the
    // weight ring to its base so the next block cannot straddle its end.
    constexpr uint32_t tasks=p.op==0?(p.n/32)*(p.m/8):(p.m/32)*(p.n/32);
    const uint32_t local=core<tasks?(tasks-1-core)/cores+1:0;
    constexpr uint32_t kt=p.k/32,chunk=kt<8?kt:8;
    uint32_t pages=local;
    if constexpr (p.op==0) pages*=((kt+chunk-1)/chunk)*chunk;
    const uint32_t padding=(8-pages%8)%8;
    if (padding) {b.reserve_back(padding);b.push_back(padding);}
    // Writers release this only after every core's DRAM writes complete.
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1)),I+1);
    if constexpr (I+1<phases) read_phase<I+1>();
}

void kernel_main() {
    CircularBuffer scratch(6);
    scratch.reserve_back(8);
    read_phase<0>();
}
