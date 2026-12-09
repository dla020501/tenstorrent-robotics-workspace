#include "api/compile_time_args.h"
#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    constexpr uint32_t mt=get_compile_time_arg_val(0),nt=get_compile_time_arg_val(1),kt=get_compile_time_arg_val(2);
    constexpr uint32_t tasks=get_compile_time_arg_val(3),cores=get_compile_time_arg_val(4);
    constexpr uint32_t bm=get_compile_time_arg_val(5),bn=get_compile_time_arg_val(6);
    constexpr bool ta=get_compile_time_arg_val(7),tb=get_compile_time_arg_val(8);
    constexpr uint32_t as=get_compile_time_arg_val(9),bs=get_compile_time_arg_val(10);
    constexpr auto aa=TensorAccessorArgs<12>();
    constexpr auto ab=TensorAccessorArgs<decltype(aa)::next_compile_time_args_offset()>();
    constexpr auto ao=TensorAccessorArgs<decltype(ab)::next_compile_time_args_offset()>();
    constexpr auto ap=TensorAccessorArgs<decltype(ao)::next_compile_time_args_offset()>();
    Noc noc(0);const uint32_t core=get_arg_val<uint32_t>(0);
    TensorAccessor a(aa,get_common_arg_val<uint32_t>(0),as),b(ab,get_common_arg_val<uint32_t>(1),bs);
    CircularBuffer input_a(0),input_b(1);
    for (uint32_t tile=core;tile<mt*kt;tile+=cores) {
        input_a.reserve_back(1);
        const uint32_t page=ta?(tile%kt)*mt+tile/kt:tile;
        noc.async_read(a,CoreLocalMem<uint32_t>(input_a.get_write_ptr()),as,{.page_id=page},{});
        noc.async_read_barrier();input_a.push_back(1);
    }
    for (uint32_t tile=core;tile<kt*nt;tile+=cores) {
        input_b.reserve_back(1);
        const uint32_t page=tb?(tile%nt)*kt+tile/nt:tile;
        noc.async_read(b,CoreLocalMem<uint32_t>(input_b.get_write_ptr()),bs,{.page_id=page},{});
        noc.async_read_barrier();input_b.push_back(1);
    }
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1)),1);
    constexpr uint32_t left[14]={2,1,0,1,0,5,4,5,3,4,5,3,4,3};
    constexpr uint32_t right[14]={0,1,2,0,1,5,5,4,5,4,3,4,3,3};
    CircularBuffer first(2),second(5);
    for (uint32_t task=core;task<tasks;task+=cores) {
        const uint32_t row=(task/((nt+bn-1)/bn))*bm,col=(task%((nt+bn-1)/bn))*bn;
        for (uint32_t term=0;term<14;++term) {
            TensorAccessor pa(ap,get_common_arg_val<uint32_t>(3+left[term]),2048);
            TensorAccessor pb(ap,get_common_arg_val<uint32_t>(9+right[term]),2048);
            constexpr uint32_t chunk=kt<8?kt:8;
            for (uint32_t inner=0;inner<kt;inner+=chunk) {
                first.reserve_back(chunk*bm);second.reserve_back(chunk*bn);
                for (uint32_t local=0;local<chunk;++local) {
                    for (uint32_t i=0;i<bm;++i) {
                        const uint32_t pointer=first.get_write_ptr()+(local*bm+i)*2048;
                        if (inner+local<kt && row+i<mt) noc.async_read(pa,CoreLocalMem<uint32_t>(pointer),2048,{.page_id=(row+i)*kt+inner+local},{});
                        else {auto p=reinterpret_cast<volatile uint32_t*>(pointer);for (uint32_t word=0;word<512;++word) p[word]=0;}
                    }
                    for (uint32_t j=0;j<bn;++j) {
                        const uint32_t pointer=second.get_write_ptr()+(local*bn+j)*2048;
                        if (inner+local<kt && col+j<nt) noc.async_read(pb,CoreLocalMem<uint32_t>(pointer),2048,{.page_id=(inner+local)*nt+col+j},{});
                        else {auto p=reinterpret_cast<volatile uint32_t*>(pointer);for (uint32_t word=0;word<512;++word) p[word]=0;}
                    }
                }
                noc.async_read_barrier();first.push_back(chunk*bm);second.push_back(chunk*bn);
            }
        }
    }
}
