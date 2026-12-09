#include "api/dataflow/dataflow_api.h"
void kernel_main(){
 constexpr auto a0=TensorAccessorArgs<0>();const auto hi=TensorAccessor(a0,get_arg_val<uint32_t>(0));constexpr auto a1=TensorAccessorArgs<a0.next_compile_time_args_offset()>();const auto lo=TensorAccessor(a1,get_arg_val<uint32_t>(1));constexpr auto a2=TensorAccessorArgs<a1.next_compile_time_args_offset()>();const auto ch=TensorAccessor(a2,get_arg_val<uint32_t>(2));constexpr auto a3=TensorAccessorArgs<a2.next_compile_time_args_offset()>();const auto cl=TensorAccessor(a3,get_arg_val<uint32_t>(3));const unsigned tile=get_arg_val<uint32_t>(4),pivot=get_arg_val<uint32_t>(5),env=tile/4,block=tile%4;
 cb_reserve_back(30,3);const unsigned scratch=get_write_ptr(30);noc_async_read_page(tile,hi,scratch);noc_async_read_page(tile,lo,scratch+4096);noc_async_read_page(env,ch,scratch+8192);noc_async_read_page(env,cl,scratch+8448);noc_async_read_barrier();
 const auto* src=reinterpret_cast<const uint32_t*>(scratch);cb_reserve_back(0,10);auto* out=reinterpret_cast<uint32_t*>(get_write_ptr(0));
 for(unsigned r=0;r<32;r++)for(unsigned c=0;c<32;c++){
  unsigned row=block/2*32+r,col=block%2*32+c,index=r/16*512+c/16*256+r%16*16+c%16;
  out[index]=src[index];out[1024+index]=src[1024+index];out[2048+index]=src[2048+row];out[3072+index]=src[2112+row];out[4096+index]=src[2048+col];out[5120+index]=src[2112+col];
  out[6144+index]=(row>pivot&&col>pivot&&row>=col&&row<54&&col<54)?0x3f800000:0;out[7168+index]=0;out[8192+index]=(col==pivot&&row>=pivot&&row<54)?0x3f800000:0;out[9216+index]=0;
 }
 cb_push_back(0,10);
}
