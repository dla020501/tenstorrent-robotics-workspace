#include "api/dataflow/dataflow_api.h"
void kernel_main(){
 constexpr auto a0=TensorAccessorArgs<0>();constexpr auto a1=TensorAccessorArgs<a0.next_compile_time_args_offset()>();
 const auto hi=TensorAccessor(a0,get_arg_val<uint32_t>(0));const auto lo=TensorAccessor(a1,get_arg_val<uint32_t>(1));const unsigned row=get_arg_val<uint32_t>(2);
 cb_reserve_back(0,2);cb_reserve_back(1,2);
 for(unsigned i=0;i<2;i++){noc_async_read_page(row*2+i,hi,get_write_ptr(0)+i*4096);noc_async_read_page(row*2+i,lo,get_write_ptr(1)+i*4096);}
 noc_async_read_barrier();cb_push_back(0,2);cb_push_back(1,2);
}
