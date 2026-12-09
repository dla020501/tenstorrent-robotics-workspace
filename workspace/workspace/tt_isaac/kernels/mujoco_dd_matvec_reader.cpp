#include "api/dataflow/dataflow_api.h"
void kernel_main(){
 constexpr auto a0=TensorAccessorArgs<0>();const auto t0=TensorAccessor(a0,get_arg_val<uint32_t>(0));
 constexpr auto a1=TensorAccessorArgs<a0.next_compile_time_args_offset()>();const auto t1=TensorAccessor(a1,get_arg_val<uint32_t>(1));
 constexpr auto a2=TensorAccessorArgs<a1.next_compile_time_args_offset()>();const auto t2=TensorAccessor(a2,get_arg_val<uint32_t>(2));
 constexpr auto a3=TensorAccessorArgs<a2.next_compile_time_args_offset()>();const auto t3=TensorAccessor(a3,get_arg_val<uint32_t>(3));
 const unsigned block=get_arg_val<uint32_t>(4),rows_per_env=get_arg_val<uint32_t>(5);
 cb_reserve_back(0,2);for(unsigned tile=0;tile<2;tile++)noc_async_read_page(block*2+tile,t0,get_write_ptr(0)+tile*4096);
 cb_reserve_back(1,2);for(unsigned tile=0;tile<2;tile++)noc_async_read_page(block*2+tile,t1,get_write_ptr(1)+tile*4096);
 cb_reserve_back(4,2);for(unsigned tile=0;tile<2;tile++)noc_async_read_page(tile,t2,get_write_ptr(4)+tile*4096);
 cb_reserve_back(5,2);for(unsigned tile=0;tile<2;tile++)noc_async_read_page(tile,t3,get_write_ptr(5)+tile*4096);
 noc_async_read_barrier();cb_push_back(0,2);cb_push_back(1,2);cb_reserve_back(2,2);cb_reserve_back(3,2);
 for(unsigned part=0;part<2;part++){
  const volatile uint32_t* source=reinterpret_cast<const volatile uint32_t*>(get_write_ptr(4+part));volatile uint32_t* target=reinterpret_cast<volatile uint32_t*>(get_write_ptr(2+part));
  for(unsigned row=0;row<32;row++){
   const unsigned env=(block*32+row)/rows_per_env;
   for(unsigned tile=0;tile<2;tile++)for(unsigned col=0;col<32;col++){
    const unsigned src=tile*1024+(env/16)*512+(col/16)*256+(env%16)*16+col%16;
    const unsigned dst=tile*1024+(row/16)*512+(col/16)*256+(row%16)*16+col%16;
    target[dst]=source[src];
   }
  }
 }
 cb_push_back(2,2);cb_push_back(3,2);
}
