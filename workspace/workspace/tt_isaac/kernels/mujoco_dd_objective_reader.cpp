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
 constexpr auto a8=TensorAccessorArgs<a7.next_compile_time_args_offset()>();
 const auto t8=TensorAccessor(a8,get_arg_val<uint32_t>(8));
 constexpr auto a9=TensorAccessorArgs<a8.next_compile_time_args_offset()>();
 const auto t9=TensorAccessor(a9,get_arg_val<uint32_t>(9));
 const unsigned tile=get_arg_val<uint32_t>(10);cb_reserve_back(0,10);
 noc_async_read_page(tile,t0,get_write_ptr(0)+0);
 noc_async_read_page(tile,t1,get_write_ptr(0)+4096);
 noc_async_read_page(tile,t2,get_write_ptr(0)+8192);
 noc_async_read_page(tile,t3,get_write_ptr(0)+12288);
 noc_async_read_page(tile,t4,get_write_ptr(0)+16384);
 noc_async_read_page(tile,t5,get_write_ptr(0)+20480);
 noc_async_read_page(tile,t6,get_write_ptr(0)+24576);
 noc_async_read_page(tile,t7,get_write_ptr(0)+28672);
 noc_async_read_page(tile,t8,get_write_ptr(0)+32768);
 noc_async_read_page(tile,t9,get_write_ptr(0)+36864);
 noc_async_read_barrier();cb_push_back(0,10);
}
