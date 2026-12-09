#include "api/dataflow/dataflow_api.h"
void kernel_main(){
 constexpr auto a0=TensorAccessorArgs<0>();constexpr auto a1=TensorAccessorArgs<a0.next_compile_time_args_offset()>();constexpr auto a2=TensorAccessorArgs<a1.next_compile_time_args_offset()>();
 const auto hi=TensorAccessor(a0,get_arg_val<uint32_t>(0));const auto lo=TensorAccessor(a1,get_arg_val<uint32_t>(1));const auto output=TensorAccessor(a2,get_arg_val<uint32_t>(2));const unsigned env=get_arg_val<uint32_t>(3);
 cb_reserve_back(0,3);const unsigned base=get_write_ptr(0);noc_async_read_page(0,hi,base);noc_async_read_page(0,lo,base+4096);noc_async_read_barrier();
 const auto* high=reinterpret_cast<const float*>(base);const auto* low=reinterpret_cast<const float*>(base+4096);const auto* high_bits=reinterpret_cast<const uint32_t*>(base);const auto* low_bits=reinterpret_cast<const uint32_t*>(base+4096);auto* result=reinterpret_cast<float*>(base+8192);
 unsigned best=0;float bh=0.f,bl=0.f;bool invalid=false;
 for(unsigned candidate=0;candidate<52;candidate++){
  unsigned linear=candidate*16+env,row=linear/32,col=linear%32,index=(row/16)*512+(col/16)*256+(row%16)*16+col%16;
  float h=high[index],l=low[index];invalid=invalid||((high_bits[index]&0x7f800000u)==0x7f800000u)||((low_bits[index]&0x7f800000u)==0x7f800000u);
  if(candidate==0||h<bh||(h==bh&&l<bl)){best=candidate;bh=h;bl=l;}
 }
 for(unsigned i=0;i<8;i++){result[i]=0.f;}
 result[0]=bh;result[1]=bl;result[2]=invalid?-1.f:float(best);union {uint32_t bits;float value;} alpha;alpha.bits=best==51?0u:(127u-best)<<23;result[3]=alpha.value;result[4]=invalid?1.f:0.f;
 noc_async_write_page(env,output,base+8192);noc_async_write_barrier();
}
