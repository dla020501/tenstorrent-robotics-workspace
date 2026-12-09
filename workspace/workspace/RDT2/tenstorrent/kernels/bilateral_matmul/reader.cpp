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
    constexpr auto aa=TensorAccessorArgs<11>();
    constexpr auto ab=TensorAccessorArgs<decltype(aa)::next_compile_time_args_offset()>();
    TensorAccessor a(aa,get_common_arg_val<uint32_t>(0),as),b(ab,get_common_arg_val<uint32_t>(1),bs);
    CircularBuffer first(0),second(1);Noc noc(0);
    for (uint32_t task=get_arg_val<uint32_t>(0);task<tasks;task+=cores) {
        const uint32_t row=(task/(nt/bn))*bm,col=(task%(nt/bn))*bn;
        for (uint32_t inner=0;inner<kt;++inner) {
            first.reserve_back(bm);second.reserve_back(bn);
            for (uint32_t i=0;i<bm;++i) {
                const uint32_t page=ta?inner*mt+row+i:(row+i)*kt+inner;
                noc.async_read(a,CoreLocalMem<uint32_t>(first.get_write_ptr()+i*as),as,{.page_id=page},{});
            }
            for (uint32_t j=0;j<bn;++j) {
                const uint32_t page=tb?(col+j)*kt+inner:inner*nt+col+j;
                noc.async_read(b,CoreLocalMem<uint32_t>(second.get_write_ptr()+j*bs),bs,{.page_id=page},{});
            }
            noc.async_read_barrier();first.push_back(bm);second.push_back(bn);
        }
    }
}
