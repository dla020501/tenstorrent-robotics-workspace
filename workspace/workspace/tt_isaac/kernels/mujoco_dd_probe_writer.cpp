#include "api/dataflow/dataflow_api.h"
void kernel_main(){
 constexpr auto a0=TensorAccessorArgs<0>();constexpr auto a1=TensorAccessorArgs<a0.next_compile_time_args_offset()>();
 const auto hi=TensorAccessor(a0,get_arg_val<uint32_t>(0));const auto lo=TensorAccessor(a1,get_arg_val<uint32_t>(1));const unsigned tile=get_arg_val<uint32_t>(2);
 cb_wait_front(16,1);cb_wait_front(17,1);noc_async_write_page(tile,hi,get_read_ptr(16));noc_async_write_page(tile,lo,get_read_ptr(17));noc_async_write_barrier();cb_pop_front(16,1);cb_pop_front(17,1);
}
