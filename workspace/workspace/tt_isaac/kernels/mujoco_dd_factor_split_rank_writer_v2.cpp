#include "api/dataflow/dataflow_api.h"
void kernel_main(){
 constexpr auto a0=TensorAccessorArgs<0>();
 const auto t0=TensorAccessor(a0,get_arg_val<uint32_t>(0));
 constexpr auto a1=TensorAccessorArgs<a0.next_compile_time_args_offset()>();
 const auto t1=TensorAccessor(a1,get_arg_val<uint32_t>(1));
 const unsigned tile=get_arg_val<uint32_t>(2),pivot=get_arg_val<uint32_t>(3),block=tile%4;
 cb_wait_front(31,1);cb_wait_front(2,2);cb_wait_front(30,3);const unsigned scratch=get_read_ptr(30);auto* out=reinterpret_cast<uint32_t*>(scratch);const auto* computed=reinterpret_cast<const uint32_t*>(get_read_ptr(2));
 for(unsigned r=0;r<32;r++)for(unsigned c=0;c<32;c++){
  unsigned row=block/2*32+r,col=block%2*32+c,index=r/16*512+c/16*256+r%16*16+c%16;
  if(row>pivot&&col>pivot&&row>=col&&row<54&&col<54){out[index]=computed[index];out[1024+index]=computed[1024+index];}
  else if(col==pivot&&row>=pivot&&row<54){out[index]=out[2048+row];out[1024+index]=out[2112+row];}
 }
 noc_async_write_page(tile,t0,scratch);noc_async_write_page(tile,t1,scratch+4096);noc_async_write_barrier();cb_pop_front(2,2);cb_pop_front(31,1);cb_pop_front(30,3);
}
