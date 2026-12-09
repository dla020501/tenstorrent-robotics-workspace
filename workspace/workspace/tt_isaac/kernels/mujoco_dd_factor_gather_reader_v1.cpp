#include "api/dataflow/dataflow_api.h"
namespace {inline unsigned at(unsigned r,unsigned c){return (r/32*2+c/32)*1024+(r%32/16)*512+(c%32/16)*256+(r%16)*16+c%16;}}
void kernel_main(){
 constexpr auto a0=TensorAccessorArgs<0>();const auto hi=TensorAccessor(a0,get_arg_val<uint32_t>(0));
 constexpr auto a1=TensorAccessorArgs<a0.next_compile_time_args_offset()>();const auto lo=TensorAccessor(a1,get_arg_val<uint32_t>(1));
 const unsigned tile=get_arg_val<uint32_t>(2),pivot=get_arg_val<uint32_t>(3),env=tile/4,block=tile%4;
 cb_reserve_back(30,8);const unsigned scratch=get_write_ptr(30);
 for(unsigned k=0;k<4;k++){noc_async_read_page(env*4+k,hi,scratch+k*4096);noc_async_read_page(env*4+k,lo,scratch+(4+k)*4096);}noc_async_read_barrier();
 const auto* src=reinterpret_cast<const uint32_t*>(scratch);cb_reserve_back(0,14);auto* out=reinterpret_cast<uint32_t*>(get_write_ptr(0));
 for(unsigned r=0;r<32;r++)for(unsigned c=0;c<32;c++){
  const unsigned row=block/2*32+r,col=block%2*32+c,index=r/16*512+c/16*256+r%16*16+c%16;
  const unsigned locations[4]={at(row,col),at(row,pivot),at(col,pivot),at(pivot,pivot)};
  for(unsigned f=0;f<4;f++){out[f*2048+index]=src[locations[f]];out[f*2048+1024+index]=src[4096+locations[f]];}
  const bool masks[3]={row>pivot&&col>pivot&&row>=col&&row<54&&col<54,col==pivot&&row>pivot&&row<54,row==pivot&&col==pivot};
  for(unsigned f=0;f<3;f++){out[(f+4)*2048+index]=masks[f]?0x3f800000:0;out[(f+4)*2048+1024+index]=0;}
 }
 cb_push_back(0,14);
}
