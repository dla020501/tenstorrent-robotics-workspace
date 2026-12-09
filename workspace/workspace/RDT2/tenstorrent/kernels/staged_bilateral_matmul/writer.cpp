#include "api/compile_time_args.h"
#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    constexpr uint32_t mt=get_compile_time_arg_val(0),nt=get_compile_time_arg_val(1),kt=get_compile_time_arg_val(2);
    constexpr uint32_t tasks=get_compile_time_arg_val(3),cores=get_compile_time_arg_val(4);
    constexpr uint32_t bm=get_compile_time_arg_val(5),bn=get_compile_time_arg_val(6),topology_bytes=get_compile_time_arg_val(11);
    constexpr auto aa=TensorAccessorArgs<12>();
    constexpr auto ab=TensorAccessorArgs<decltype(aa)::next_compile_time_args_offset()>();
    constexpr auto ao=TensorAccessorArgs<decltype(ab)::next_compile_time_args_offset()>();
    constexpr auto ap=TensorAccessorArgs<decltype(ao)::next_compile_time_args_offset()>();
    constexpr auto at=TensorAccessorArgs<decltype(ap)::next_compile_time_args_offset()>();
    const uint32_t core=get_arg_val<uint32_t>(0);Noc noc(1);
    CircularBuffer topology(25);topology.reserve_back(1);
    if (core==0) {
        TensorAccessor table(at,get_common_arg_val<uint32_t>(15),topology_bytes);
        noc.async_read(table,CoreLocalMem<uint32_t>(topology.get_write_ptr()),topology_bytes,{.page_id=0},{});
        noc.async_read_barrier();
    }
    for (uint32_t operand=0;operand<2;++operand) {
        const uint32_t pages=operand==0?mt*kt:kt*nt;
        for (uint32_t tile=core;tile<pages;tile+=cores) {
            for (uint32_t part=0;part<6;++part) {CircularBuffer value(26+part);value.wait_front(1);}
            for (uint32_t part=0;part<6;++part) {
                CircularBuffer value(26+part);TensorAccessor target(ap,get_common_arg_val<uint32_t>(3+6*operand+part),2048);
                noc.async_write(CoreLocalMem<uint32_t>(value.get_read_ptr()),target,2048,{}, {.page_id=tile});
            }
            noc.async_write_barrier();
            for (uint32_t part=0;part<6;++part) {CircularBuffer value(26+part);value.pop_front(1);}
        }
    }
    const uint32_t arrival=get_semaphore(0),release=get_semaphore(1);
    noc_semaphore_inc(get_noc_addr(get_arg_val<uint32_t>(1),get_arg_val<uint32_t>(2),arrival),1);
    noc_async_atomic_barrier();
    if (core==0) {
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(arrival),cores);
        noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(release),1);
        const auto coordinates=reinterpret_cast<volatile uint32_t*>(topology.get_write_ptr());
        for (uint32_t r=0;r<coordinates[0];++r) {
            const uint32_t x0=coordinates[1+5*r],y0=coordinates[2+5*r],x1=coordinates[3+5*r],y1=coordinates[4+5*r];
            const bool self=get_arg_val<uint32_t>(1)>=x0 && get_arg_val<uint32_t>(1)<=x1 &&
                            get_arg_val<uint32_t>(2)>=y0 && get_arg_val<uint32_t>(2)<=y1;
            const uint32_t destinations=coordinates[5+5*r]-uint32_t(self);
            if (destinations) noc_semaphore_set_multicast(release,get_noc_multicast_addr(x1,y1,x0,y0,release),destinations);
        }
        noc_async_write_barrier();
    }
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(release),1);
    TensorAccessor target(ao,get_common_arg_val<uint32_t>(2),4096);CircularBuffer output(9);
    for (uint32_t task=core;task<tasks;task+=cores) {
        const uint32_t row=(task/((nt+bn-1)/bn))*bm,col=(task%((nt+bn-1)/bn))*bn;
        for (uint32_t sr=0;sr<bm;sr+=2) for (uint32_t sc=0;sc<bn;sc+=2)
            for (uint32_t i=0;i<2 && sr+i<bm;++i) for (uint32_t j=0;j<2 && sc+j<bn;++j) {
                output.wait_front(1);
                if (row+sr+i<mt && col+sc+j<nt)
                    noc.async_write(CoreLocalMem<uint32_t>(output.get_read_ptr()),target,4096,{}, {.page_id=(row+sr+i)*nt+col+sc+j});
                noc.async_write_barrier();output.pop_front(1);
            }
    }
}
