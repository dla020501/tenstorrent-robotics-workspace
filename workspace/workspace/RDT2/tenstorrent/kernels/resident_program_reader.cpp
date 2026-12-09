#include <cstdint>
#include "resident_program_phase.hpp"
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

__attribute__((optimize("Os"))) void read_phase(const ResidentPhase& p) {
    const uint32_t cores=get_ct_arg<0>();
    constexpr auto acc=TensorAccessorArgs<1>();
    const bool af=p.af,bf=p.bf;
    TensorAccessor x(acc,p.a,af?2048:4096);
    TensorAccessor w(acc,p.b,bf?2048:4096);
    const bool native=p.op==0 || p.op==9 || p.op==10 || p.op==11 || p.op==13 || p.op==14;
    CircularBuffer a(native && af?20:0),b(native && bf?21:1),seed(2),scratch(6),sx((p.op==7 || p.op==8 || p.op==12) && af?22:9),sy((p.op==7 || p.op==8) && bf?23:10);
    Noc noc(0);
    const uint32_t core=get_arg_val<uint32_t>(0);
    if (p.op==0) {
        const uint32_t kt=p.k/32,mt=(p.m+31)/32,nt=p.n/32,slices=(p.m+7)/8,chunk=kt<8?kt:8;
        for (uint32_t task=core;task<p.heads*nt*slices;task+=cores) {
            const uint32_t head=task/(nt*slices),column=(task/slices)%nt,first=(task%slices)*8;
            const uint32_t ag=head/(p.heads/p.ga),bg=head/(p.heads/p.gb);
            for (uint32_t k0=0;k0<kt;k0+=chunk) {
                b.reserve_back(chunk);
                const uint32_t cache=scratch.get_write_ptr();
                for (uint32_t k=0;k<chunk;++k) {
                    if (k0+k<kt) {
                        const uint32_t wi=p.bo+bg*(nt*kt)+(p.tb?(k0+k)*nt+column:column*kt+k0+k);
                        const uint32_t xi=p.ao+ag*(mt*kt)+(p.ta?(k0+k)*mt+first/32:(first/32)*kt+k0+k);
                        noc.async_read(w,CoreLocalMem<uint32_t>(b.get_write_ptr()+k*(bf?2048:4096)),bf?2048:4096,{.page_id=wi},{});
                        noc.async_read(x,CoreLocalMem<uint32_t>(cache+k*4096),af?2048:4096,{.page_id=xi},{});
                    } else {
                        volatile uint32_t* wb=reinterpret_cast<volatile uint32_t*>(b.get_write_ptr()+k*(bf?2048:4096));
                        volatile uint32_t* xb=reinterpret_cast<volatile uint32_t*>(cache+k*4096);
                        for (uint32_t i=0;i<1024;++i) xb[i]=0;
                        for (uint32_t i=0;i<(bf?512u:1024u);++i) wb[i]=0;
                    }
                }
                noc.async_read_barrier();
                b.push_back(chunk);
                for (uint32_t r=0;r<8 && first+r<p.m;++r) {
                    for (uint32_t k=0;k<chunk;++k) {
                        a.reserve_back(1);
                        volatile uint32_t* target32=reinterpret_cast<volatile uint32_t*>(a.get_write_ptr());
                        volatile uint16_t* target16=reinterpret_cast<volatile uint16_t*>(a.get_write_ptr());
                        volatile uint16_t* source16=reinterpret_cast<volatile uint16_t*>(cache+k*4096);
                        volatile uint32_t* source32=reinterpret_cast<volatile uint32_t*>(cache+k*4096);
                        const uint32_t row=(first+r)%32;
                        for (uint32_t col=0;col<32;++col) {
                            const uint32_t sr=p.ta?col:row,sc=p.ta?row:col;
                            const uint32_t index=(sr/16)*512+(sc/16)*256+(sr%16)*16+sc%16;
                            if (af) target16[(col/16)*256+col%16]=source16[index];
                            else target32[(col/16)*256+col%16]=source32[index];
                        }
                        a.push_back(1);
                    }
                }
            }
        }
    } else if (p.op==3) {
        const uint32_t tiles=(p.m/32)*(p.n/32);
        for (uint32_t task=core;task<p.heads*tiles;task+=cores) {
            const uint32_t group=task/tiles,tile=task%tiles;
            a.reserve_back(1);b.reserve_back(1);
            noc.async_read(x,CoreLocalMem<uint32_t>(a.get_write_ptr()),af?2048:4096,{.page_id=p.ao+(2*group)*tiles+tile},{});
            noc.async_read(w,CoreLocalMem<uint32_t>(b.get_write_ptr()),bf?2048:4096,{.page_id=p.bo+(2*group+1)*tiles+tile},{});
            noc.async_read_barrier();
            if (af) expand_bf16_tile(a.get_write_ptr());
            if (bf) expand_bf16_tile(b.get_write_ptr());
            a.push_back(1);b.push_back(1);
        }
    } else if (p.op==7 || p.op==8) {
        const uint32_t columns=p.n/32;
        for (uint32_t row=core;row<p.heads*(p.m/32);row+=cores) {
            sx.reserve_back(columns);
            if (p.op==8) sy.reserve_back(columns);
            for (uint32_t col=0;col<columns;++col) {
                noc.async_read(x,CoreLocalMem<uint32_t>(sx.get_write_ptr()+col*(af?2048:4096)),af?2048:4096,{.page_id=p.ao+row*columns+col},{});
                if (p.op==8) noc.async_read(w,CoreLocalMem<uint32_t>(sy.get_write_ptr()+col*(bf?2048:4096)),bf?2048:4096,{.page_id=p.bo+row*columns+col},{});
            }
            noc.async_read_barrier();
            sx.push_back(columns);
            if (p.op==8) sy.push_back(columns);
        }
    } else if (p.op==12) {
        const uint32_t rows=p.heads*(p.m/32),columns=p.n/32;
        for (uint32_t col=core;col<columns;col+=cores) {
            sx.reserve_back(rows);
            for (uint32_t row=0;row<rows;++row)
                noc.async_read(x,CoreLocalMem<uint32_t>(sx.get_write_ptr()+row*(af?2048:4096)),af?2048:4096,{.page_id=p.ao+row*columns+col},{});
            noc.async_read_barrier();
            sx.push_back(rows);
        }
    } else if (p.op==13) {
        // Copy a rectangle, clearing padding. ta=0 preserves the
        // original one-row vector operation; ga-1 selects a source row.
        const uint32_t columns=p.n/32,rows=p.ta?p.ta:1,width=p.k?p.k:p.n;
        for (uint32_t tile=core;tile<p.heads*(p.m/32)*columns;tile+=cores) {
            a.reserve_back(1);
            noc.async_read(x,CoreLocalMem<uint32_t>(a.get_write_ptr()),af?2048:4096,{.page_id=p.ao+tile},{});
            noc.async_read_barrier();
            if (!p.ta && !p.k && p.ga==1 && af) {
                volatile uint32_t* data=reinterpret_cast<volatile uint32_t*>(a.get_write_ptr());
                for (uint32_t word=0;word<512;++word)
                    if (word>=8 && (word<128 || word>=136)) data[word]=0;
            } else {
                volatile uint16_t* data=reinterpret_cast<volatile uint16_t*>(a.get_write_ptr());
                volatile uint32_t* data32=reinterpret_cast<volatile uint32_t*>(a.get_write_ptr());
                for (uint32_t r=0;r<32;++r) for (uint32_t c=0;c<32;++c) {
                    const uint32_t index=(r/16)*512+(c/16)*256+(r%16)*16+c%16;
                    const uint32_t sr=r+p.ga-1;
                    if ((tile/columns)*32+r<rows && (tile%columns)*32+c<width && sr<32) {
                        const uint32_t source=(sr/16)*512+(c/16)*256+(sr%16)*16+c%16;
                        if (af) data[index]=data[source];
                        else data32[index]=data32[source];
                    } else {
                        if (af) data[index]=0;
                        else data32[index]=0;
                    }
                }
            }
            a.push_back(1);
        }
    } else if (p.op>=4) {
        TensorAccessor gradient(acc,p.seed,af?2048:4096);
        for (uint32_t tile=core;tile<p.heads*(p.m/32)*(p.n/32);tile+=cores) {
            a.reserve_back(1);b.reserve_back(1);
            noc.async_read(x,CoreLocalMem<uint32_t>(a.get_write_ptr()),af?2048:4096,{.page_id=p.ao+tile},{});
            noc.async_read(w,CoreLocalMem<uint32_t>(b.get_write_ptr()),bf?2048:4096,
                {.page_id=p.bo+((p.op==9 || p.op==10)?tile%(p.n/32):tile)},{});
            if (p.op==5) {
                seed.reserve_back(1);
                noc.async_read(gradient,CoreLocalMem<uint32_t>(seed.get_write_ptr()),af?2048:4096,{.page_id=tile},{});
            }
            noc.async_read_barrier();
            if (af && !native) expand_bf16_tile(a.get_write_ptr());
            if (bf && !native) expand_bf16_tile(b.get_write_ptr());
            if (p.op==5) {if (af) expand_bf16_tile(seed.get_write_ptr());seed.push_back(1);}
            a.push_back(1);b.push_back(1);
        }
    } else {
        const uint32_t columns=p.n/32;
        for (uint32_t head=core;head<p.heads;head+=cores) {
            sx.reserve_back(columns);sy.reserve_back(columns);
            for (uint32_t col=0;col<columns;++col) {
                noc.async_read(x,CoreLocalMem<uint32_t>(sx.get_write_ptr()+col*4096),4096,{.page_id=p.ao+head*columns+col},{});
                noc.async_read(w,CoreLocalMem<uint32_t>(sy.get_write_ptr()+col*4096),bf?2048:4096,
                    {.page_id=p.bo+(head/(p.heads/p.gb))*columns+col},{});
            }
            noc.async_read_barrier();
            if (bf) for (uint32_t col=0;col<columns;++col) expand_bf16_tile(sy.get_write_ptr()+col*4096);
            sx.push_back(columns);sy.push_back(columns);
        }
    }
    if (p.op==1 || p.op==2 || p.op==7 || p.op==8 || p.op==12) {
        const uint32_t capacity=get_ct_arg<3>();
        const uint32_t chunk=p.op==12?p.heads*(p.m/32):p.n/32;
        const uint32_t tasks=p.op==12?p.n/32:(p.op==7 || p.op==8)?p.heads*(p.m/32):p.heads;
        const uint32_t local=core<tasks?(tasks-1-core)/cores+1:0;
        const uint32_t padding=(capacity-(local*chunk)%capacity)%capacity;
        if (padding) {
            sx.reserve_back(padding);sx.push_back(padding);
            if (p.op==1 || p.op==2 || p.op==8) {sy.reserve_back(padding);sy.push_back(padding);}
        }
    }
    if (p.op==0 || (p.op>=3 && p.op!=7 && p.op!=8 && p.op!=12 && p.op!=13)) {
        const uint32_t tasks=p.op==0?p.heads*(p.n/32)*((p.m+7)/8):p.heads*(p.m/32)*(p.n/32);
        const uint32_t local=core<tasks?(tasks-1-core)/cores+1:0;
        uint32_t pages=local;
        if (p.op==0) {
            const uint32_t kt=p.k/32,chunk=kt<8?kt:8;
            pages*=((kt+chunk-1)/chunk)*chunk;
        }
        const uint32_t padding=(8-pages%8)%8;
        if (padding) {b.reserve_back(padding);b.push_back(padding);}
    }
}

void kernel_main() {
    const uint32_t phases=get_common_arg_val<uint32_t>(1);
    constexpr auto acc=TensorAccessorArgs<1>();
    TensorAccessor commands(acc,get_common_arg_val<uint32_t>(0),128);
    CircularBuffer scratch(6),metadata(15);
    scratch.reserve_back(8);
    Noc noc(0);
    for (uint32_t phase=0;phase<phases;++phase) {
        metadata.reserve_back(1);
        noc.async_read(commands,CoreLocalMem<uint32_t>(metadata.get_write_ptr()),128,{.page_id=phase},{});
        noc.async_read_barrier();
        const auto p=resident_phase(reinterpret_cast<volatile uint32_t*>(metadata.get_write_ptr()));
        metadata.push_back(1);
        read_phase(p);
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1)),phase+1);
    }
}
