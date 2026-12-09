#include "api/dataflow/dataflow_api.h"
namespace {inline unsigned at(unsigned r,unsigned c){return (r/32*2+c/32)*1024+(r%32/16)*512+(c%32/16)*256+(r%16)*16+c%16;}}
void kernel_main(){
 constexpr auto a0=TensorAccessorArgs<0>();const auto hi=TensorAccessor(a0,get_arg_val<uint32_t>(0));constexpr auto a1=TensorAccessorArgs<a0.next_compile_time_args_offset()>();const auto lo=TensorAccessor(a1,get_arg_val<uint32_t>(1));const unsigned env=get_arg_val<uint32_t>(2),pivot=get_arg_val<uint32_t>(3);
 cb_reserve_back(30,8);const unsigned scratch=get_write_ptr(30);for(unsigned k=0;k<4;k++){noc_async_read_page(env*4+k,hi,scratch+k*4096);noc_async_read_page(env*4+k,lo,scratch+(4+k)*4096);}noc_async_read_barrier();
 const auto* src=reinterpret_cast<const uint32_t*>(scratch);cb_reserve_back(0,6);auto* out=reinterpret_cast<uint32_t*>(get_write_ptr(0));
 for(unsigned row=0;row<64;row++){unsigned x=at(row,pivot),d=at(pivot,pivot);out[row]=src[x];out[1024+row]=src[4096+x];out[2048+row]=src[d];out[3072+row]=src[4096+d];out[4096+row]=row==pivot?0x3f800000:0;out[5120+row]=0;}
 cb_push_back(0,6);
}
