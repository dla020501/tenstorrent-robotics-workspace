#include "api/dataflow/dataflow_api.h"
void kernel_main(){
 constexpr auto a0=TensorAccessorArgs<0>();
 const auto t0=TensorAccessor(a0,get_arg_val<uint32_t>(0));
 constexpr auto a1=TensorAccessorArgs<a0.next_compile_time_args_offset()>();
 const auto t1=TensorAccessor(a1,get_arg_val<uint32_t>(1));
 constexpr auto a2=TensorAccessorArgs<a1.next_compile_time_args_offset()>();
 const auto t2=TensorAccessor(a2,get_arg_val<uint32_t>(2));
 constexpr auto a3=TensorAccessorArgs<a2.next_compile_time_args_offset()>();
 const auto t3=TensorAccessor(a3,get_arg_val<uint32_t>(3));
 const unsigned tile=get_arg_val<uint32_t>(4);cb_reserve_back(0,4);
 noc_async_read_page(tile,t0,get_write_ptr(0)+0);
 noc_async_read_page(tile,t1,get_write_ptr(0)+4096);
 noc_async_read_page(tile,t2,get_write_ptr(0)+8192);
 noc_async_read_page(tile,t3,get_write_ptr(0)+12288);
 noc_async_read_barrier();cb_push_back(0,4);
}
