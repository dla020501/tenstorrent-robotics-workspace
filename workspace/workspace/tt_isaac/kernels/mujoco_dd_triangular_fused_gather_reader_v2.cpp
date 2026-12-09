#include "api/dataflow/dataflow_api.h"
namespace {
inline unsigned at(unsigned r,unsigned c){return (r/32*2+c/32)*1024+(r%32/16)*512+(c%32/16)*256+(r%16)*16+c%16;}
inline unsigned vec(unsigned i){unsigned r=i/32,c=i%32;return r/16*512+c/16*256+r%16*16+c%16;}
}
void kernel_main(){
 constexpr auto a0=TensorAccessorArgs<0>();const auto mh=TensorAccessor(a0,get_arg_val<uint32_t>(0));constexpr auto a1=TensorAccessorArgs<a0.next_compile_time_args_offset()>();const auto ml=TensorAccessor(a1,get_arg_val<uint32_t>(1));constexpr auto a2=TensorAccessorArgs<a1.next_compile_time_args_offset()>();const auto bh=TensorAccessor(a2,get_arg_val<uint32_t>(2));constexpr auto a3=TensorAccessorArgs<a2.next_compile_time_args_offset()>();const auto bl=TensorAccessor(a3,get_arg_val<uint32_t>(3));
 cb_reserve_back(30,130);const unsigned scratch=get_write_ptr(30);
 for(unsigned k=0;k<64;k++){noc_async_read_page(k,mh,scratch+k*4096);noc_async_read_page(k,ml,scratch+(64+k)*4096);}noc_async_read_page(0,bh,scratch+128*4096);noc_async_read_page(0,bl,scratch+129*4096);noc_async_read_barrier();
 cb_push_back(30,130);const auto* src=reinterpret_cast<const volatile uint32_t*>(scratch);
 auto* ready=reinterpret_cast<volatile uint32_t*>(get_semaphore(0));
 for(unsigned step=0;step<108;step++){
 const unsigned back=step>=54,pivot=back?107-step:step;
 cb_reserve_back(0,12);auto* out=reinterpret_cast<uint32_t*>(get_write_ptr(0));
 for(unsigned point=0;point<1024;point++){
  unsigned env=point/64,row=point%64,index=vec(point);unsigned positions[4]={128*1024+index,128*1024+vec(env*64+pivot),env*4096+at(pivot,pivot),env*4096+(back?at(pivot,row):at(row,pivot))};
  for(unsigned f=0;f<4;f++){out[f*2048+index]=src[positions[f]];out[f*2048+1024+index]=src[positions[f]+(f<2?1024:64*1024)];}
  const bool masks[2]={row<54&&(back?row<pivot:row>pivot),row==pivot};for(unsigned f=0;f<2;f++){out[(f+4)*2048+index]=masks[f]?0x3f800000:0;out[(f+4)*2048+1024+index]=0;}
 }
 cb_push_back(0,12);noc_semaphore_wait(ready,step+1);
 }
}
