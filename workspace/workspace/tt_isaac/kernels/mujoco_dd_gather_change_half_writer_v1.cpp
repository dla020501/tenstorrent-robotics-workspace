#include "api/dataflow/dataflow_api.h"
void kernel_main(){
 constexpr auto a0=TensorAccessorArgs<0>();
 const auto t0=TensorAccessor(a0,get_arg_val<uint32_t>(0));
 constexpr auto a1=TensorAccessorArgs<a0.next_compile_time_args_offset()>();
 const auto t1=TensorAccessor(a1,get_arg_val<uint32_t>(1));
 const unsigned task=get_arg_val<uint32_t>(2),tile=task/2,half=task%2;cb_wait_front(31,1);
 cb_wait_front(1,2);noc_async_write(get_read_ptr(1),get_noc_addr(tile,t0)+half*2048,2048);noc_async_write(get_read_ptr(1)+4096,get_noc_addr(tile,t1)+half*2048,2048);
 noc_async_write_barrier();
 cb_pop_front(1,2);
 cb_pop_front(31,1);
}
