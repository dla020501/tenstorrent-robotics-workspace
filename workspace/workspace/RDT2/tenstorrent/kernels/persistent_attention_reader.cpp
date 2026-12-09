#include <cstdint>
#include "persistent_attention_phase.hpp"
#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/endpoints.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"

inline void expand_bf16_tile(uint32_t ptr) {
    volatile uint16_t* source=reinterpret_cast<volatile uint16_t*>(ptr);
    volatile uint32_t* target=reinterpret_cast<volatile uint32_t*>(ptr);
    for (int i=1023;i>=0;--i) target[i]=uint32_t(source[i])<<16;
}

template<uint32_t I>
void read_phase() {
    constexpr auto p=attention_phase<I>();
    constexpr uint32_t cores=get_ct_arg<0>(),phases=get_ct_arg<1>(),tensors=get_ct_arg<2>();
    constexpr auto ax=TensorAccessorArgs<3+13*phases+tensors+2*p.a>();
    constexpr auto aw=TensorAccessorArgs<3+13*phases+tensors+2*p.b>();
    constexpr bool af=attention_bf16<p.a>(),bf=attention_bf16<p.b>();
    TensorAccessor x(ax,get_common_arg_val<uint32_t>(p.a),af?2048:4096);
    TensorAccessor w(aw,get_common_arg_val<uint32_t>(p.b),bf?2048:4096);
    CircularBuffer a(0),b(1),scratch(6),sx(9),sy(10);
    Noc noc(0);
    const uint32_t core=get_arg_val<uint32_t>(0);
    if constexpr (p.op==0) {
        constexpr uint32_t kt=p.k/32,mt=p.m/32,nt=p.n/32,slices=p.m/8,chunk=kt<8?kt:8;
        for (uint32_t task=core;task<p.heads*nt*slices;task+=cores) {
            const uint32_t head=task/(nt*slices),column=(task/slices)%nt,first=(task%slices)*8;
            const uint32_t ag=head/(p.heads/p.ga),bg=head/(p.heads/p.gb);
            for (uint32_t k0=0;k0<kt;k0+=chunk) {
                b.reserve_back(chunk);
                const uint32_t cache=scratch.get_write_ptr();
                for (uint32_t k=0;k<chunk;++k) {
                    if (k0+k<kt) {
                        const uint32_t wi=bg*(nt*kt)+(p.tb?(k0+k)*nt+column:column*kt+k0+k);
                        const uint32_t xi=ag*(mt*kt)+(p.ta?(k0+k)*mt+first/32:(first/32)*kt+k0+k);
                        noc.async_read(w,CoreLocalMem<uint32_t>(b.get_write_ptr()+k*4096),bf?2048:4096,{.page_id=wi},{});
                        noc.async_read(x,CoreLocalMem<uint32_t>(cache+k*4096),af?2048:4096,{.page_id=xi},{});
                    } else {
                        volatile uint32_t* wb=reinterpret_cast<volatile uint32_t*>(b.get_write_ptr()+k*4096);
                        volatile uint32_t* xb=reinterpret_cast<volatile uint32_t*>(cache+k*4096);
                        for (uint32_t i=0;i<1024;++i) {wb[i]=0;xb[i]=0;}
                    }
                }
                noc.async_read_barrier();
                if constexpr (bf) for (uint32_t k=0;k<chunk;++k) expand_bf16_tile(b.get_write_ptr()+k*4096);
                b.push_back(chunk);
                for (uint32_t r=0;r<8;++r) {
                    for (uint32_t k=0;k<chunk;++k) {
                        a.reserve_back(1);
                        volatile uint32_t* target=reinterpret_cast<volatile uint32_t*>(a.get_write_ptr());
                        volatile uint16_t* source16=reinterpret_cast<volatile uint16_t*>(cache+k*4096);
                        volatile uint32_t* source32=reinterpret_cast<volatile uint32_t*>(cache+k*4096);
                        const uint32_t row=(first+r)%32;
                        for (uint32_t col=0;col<32;++col) {
                            const uint32_t sr=p.ta?col:row,sc=p.ta?row:col;
                            const uint32_t index=(sr/16)*512+(sc/16)*256+(sr%16)*16+sc%16;
                            target[(col/16)*256+col%16]=af?(uint32_t(source16[index])<<16):source32[index];
                        }
                        a.push_back(1);
                    }
                }
            }
        }
    } else if constexpr (p.op==3) {
        constexpr uint32_t tiles=(p.m/32)*(p.n/32);
        for (uint32_t task=core;task<p.heads*tiles;task+=cores) {
            const uint32_t group=task/tiles,tile=task%tiles;
            a.reserve_back(1);b.reserve_back(1);
            noc.async_read(x,CoreLocalMem<uint32_t>(a.get_write_ptr()),2048,{.page_id=(2*group)*tiles+tile},{});
            noc.async_read(w,CoreLocalMem<uint32_t>(b.get_write_ptr()),2048,{.page_id=(2*group+1)*tiles+tile},{});
            noc.async_read_barrier();
            expand_bf16_tile(a.get_write_ptr());expand_bf16_tile(b.get_write_ptr());
            a.push_back(1);b.push_back(1);
        }
    } else {
        constexpr uint32_t columns=p.n/32;
        for (uint32_t head=core;head<p.heads;head+=cores) {
            sx.reserve_back(columns);sy.reserve_back(columns);
            for (uint32_t col=0;col<columns;++col) {
                noc.async_read(x,CoreLocalMem<uint32_t>(sx.get_write_ptr()+col*4096),4096,{.page_id=head*columns+col},{});
                noc.async_read(w,CoreLocalMem<uint32_t>(sy.get_write_ptr()+col*4096),bf?2048:4096,
                    {.page_id=(head/(p.heads/p.gb))*columns+col},{});
            }
            noc.async_read_barrier();
            if constexpr (bf) for (uint32_t col=0;col<columns;++col) expand_bf16_tile(sy.get_write_ptr()+col*4096);
            sx.push_back(columns);sy.push_back(columns);
        }
    }
    if constexpr (p.op==0 || p.op==3) {
        constexpr uint32_t tasks=p.op==0?p.heads*(p.n/32)*(p.m/8):p.heads*(p.m/32)*(p.n/32);
        const uint32_t local=core<tasks?(tasks-1-core)/cores+1:0;
        uint32_t pages=local;
        if constexpr (p.op==0) {
            constexpr uint32_t kt=p.k/32,chunk=kt<8?kt:8;
            pages*=((kt+chunk-1)/chunk)*chunk;
        }
        const uint32_t padding=(8-pages%8)%8;
        if (padding) {b.reserve_back(padding);b.push_back(padding);}
    }
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1)),I+1);
    if constexpr (I+1<phases) read_phase<I+1>();
}

void kernel_main() {
    CircularBuffer scratch(6);
    scratch.reserve_back(8);
    read_phase<0>();
}
