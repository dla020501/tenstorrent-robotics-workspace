#include "api/dataflow/dataflow_api.h"
void kernel_main(){
 constexpr auto a0=TensorAccessorArgs<0>();constexpr auto a1=TensorAccessorArgs<a0.next_compile_time_args_offset()>();constexpr auto a2=TensorAccessorArgs<a1.next_compile_time_args_offset()>();
 const auto raw=TensorAccessor(a0,get_arg_val<uint32_t>(0));const auto hi=TensorAccessor(a1,get_arg_val<uint32_t>(1));const auto lo=TensorAccessor(a2,get_arg_val<uint32_t>(2));const unsigned env=get_arg_val<uint32_t>(3);
 cb_reserve_back(0,1);const unsigned base=get_write_ptr(0);noc_async_read_page(env,raw,base);noc_async_read_barrier();
 const auto* src=reinterpret_cast<const double*>(base);auto* h=reinterpret_cast<float*>(base+512);auto* l=reinterpret_cast<float*>(base+768);auto* zero=reinterpret_cast<unsigned*>(base+1024);
 for(unsigned c=0;c<64;c++){const double v=c<54?src[c]:0.;h[c]=float(v);l[c]=float(v-double(h[c]));}for(unsigned c=0;c<16;c++)zero[c]=0;
 for(unsigned tile=0;tile<2;tile++)for(unsigned face=0;face<2;face++){
  const unsigned offset=face*1024+env*64,source=tile*128+face*64;
  noc_async_write(base+512+source,get_noc_addr(tile,hi)+offset,64);noc_async_write(base+768+source,get_noc_addr(tile,lo)+offset,64);
  noc_async_write(base+1024,get_noc_addr(tile,hi)+offset+2048,64);noc_async_write(base+1024,get_noc_addr(tile,lo)+offset+2048,64);
 }
 noc_async_write_barrier();cb_push_back(0,1);cb_pop_front(0,1);
}
