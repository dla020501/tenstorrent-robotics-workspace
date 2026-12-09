#include "api/dataflow/dataflow_api.h"
void kernel_main(){
 constexpr auto a0=TensorAccessorArgs<0>();constexpr auto a1=TensorAccessorArgs<a0.next_compile_time_args_offset()>();
 const auto x=TensorAccessor(a0,get_arg_val<uint32_t>(0));const auto d=TensorAccessor(a1,get_arg_val<uint32_t>(1));
 cb_reserve_back(0,1);cb_reserve_back(1,1);noc_async_read_page(0,x,get_write_ptr(0));noc_async_read_page(0,d,get_write_ptr(1));noc_async_read_barrier();cb_push_back(0,1);cb_push_back(1,1);
}
