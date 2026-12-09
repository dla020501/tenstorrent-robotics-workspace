#include "api/dataflow/dataflow_api.h"
void kernel_main(){
 constexpr auto a0=TensorAccessorArgs<0>();constexpr auto a1=TensorAccessorArgs<a0.next_compile_time_args_offset()>();constexpr auto a2=TensorAccessorArgs<a1.next_compile_time_args_offset()>();constexpr auto a3=TensorAccessorArgs<a2.next_compile_time_args_offset()>();
 const auto xh=TensorAccessor(a0,get_arg_val<uint32_t>(0));const auto xl=TensorAccessor(a1,get_arg_val<uint32_t>(1));const auto yh=TensorAccessor(a2,get_arg_val<uint32_t>(2));const auto yl=TensorAccessor(a3,get_arg_val<uint32_t>(3));const unsigned tile=get_arg_val<uint32_t>(4);
 cb_reserve_back(0,1);cb_reserve_back(1,1);cb_reserve_back(2,1);cb_reserve_back(3,1);
 noc_async_read_page(tile,xh,get_write_ptr(0));noc_async_read_page(tile,xl,get_write_ptr(1));noc_async_read_page(tile,yh,get_write_ptr(2));noc_async_read_page(tile,yl,get_write_ptr(3));noc_async_read_barrier();
 cb_push_back(0,1);cb_push_back(1,1);cb_push_back(2,1);cb_push_back(3,1);
}
