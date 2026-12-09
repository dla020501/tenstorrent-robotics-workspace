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
 constexpr auto a4=TensorAccessorArgs<a3.next_compile_time_args_offset()>();
 const auto t4=TensorAccessor(a4,get_arg_val<uint32_t>(4));
 constexpr auto a5=TensorAccessorArgs<a4.next_compile_time_args_offset()>();
 const auto t5=TensorAccessor(a5,get_arg_val<uint32_t>(5));
 constexpr auto a6=TensorAccessorArgs<a5.next_compile_time_args_offset()>();
 const auto t6=TensorAccessor(a6,get_arg_val<uint32_t>(6));
 constexpr auto a7=TensorAccessorArgs<a6.next_compile_time_args_offset()>();
 const auto t7=TensorAccessor(a7,get_arg_val<uint32_t>(7));
 const unsigned tile=get_arg_val<uint32_t>(8);
 cb_reserve_back(0,1);noc_async_read_page(tile,t0,get_write_ptr(0));
 cb_reserve_back(1,1);noc_async_read_page(tile,t1,get_write_ptr(1));
 cb_reserve_back(2,1);noc_async_read_page(tile,t2,get_write_ptr(2));
 cb_reserve_back(3,1);noc_async_read_page(tile,t3,get_write_ptr(3));
 cb_reserve_back(4,1);noc_async_read_page(tile,t4,get_write_ptr(4));
 cb_reserve_back(5,1);noc_async_read_page(tile,t5,get_write_ptr(5));
 cb_reserve_back(6,1);noc_async_read_page(tile,t6,get_write_ptr(6));
 cb_reserve_back(7,1);noc_async_read_page(tile,t7,get_write_ptr(7));
 noc_async_read_barrier();
 cb_push_back(0,1);
 cb_push_back(1,1);
 cb_push_back(2,1);
 cb_push_back(3,1);
 cb_push_back(4,1);
 cb_push_back(5,1);
 cb_push_back(6,1);
 cb_push_back(7,1);
}
