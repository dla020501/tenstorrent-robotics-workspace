#include "api/dataflow/dataflow_api.h"
void kernel_main(){
 constexpr auto a0=TensorAccessorArgs<0>();constexpr auto a1=TensorAccessorArgs<a0.next_compile_time_args_offset()>();constexpr auto a2=TensorAccessorArgs<a1.next_compile_time_args_offset()>();constexpr auto a3=TensorAccessorArgs<a2.next_compile_time_args_offset()>();constexpr auto a4=TensorAccessorArgs<a3.next_compile_time_args_offset()>();constexpr auto a5=TensorAccessorArgs<a4.next_compile_time_args_offset()>();
 const auto matrix=TensorAccessor(a0,get_arg_val<uint32_t>(0));const auto gradient=TensorAccessor(a1,get_arg_val<uint32_t>(1));const auto mh=TensorAccessor(a2,get_arg_val<uint32_t>(2));const auto ml=TensorAccessor(a3,get_arg_val<uint32_t>(3));const auto rh=TensorAccessor(a4,get_arg_val<uint32_t>(4));const auto rl=TensorAccessor(a5,get_arg_val<uint32_t>(5));const unsigned tile=get_arg_val<uint32_t>(6),env=tile/4,lane=tile%4;
 cb_reserve_back(0,10);const unsigned base=get_write_ptr(0);
 for(unsigned row=0;row<54;row++)noc_async_read_page(env*54+row,matrix,base+row*512);
 if(lane==0)noc_async_read_page(env,gradient,base+27648);
 noc_async_read_barrier();const auto* raw=reinterpret_cast<const double*>(base);auto* hi=reinterpret_cast<float*>(base+28672);auto* lo=reinterpret_cast<float*>(base+32768);
 for(unsigned r=0;r<32;r++)for(unsigned c=0;c<32;c++){
  unsigned row=lane/2*32+r,col=lane%2*32+c,index=r/16*512+c/16*256+r%16*16+c%16;
  double value=row<54&&col<54?(raw[row*64+col]+raw[col*64+row])*.5:0.;float h=float(value);hi[index]=h;lo[index]=float(value-double(h));
 }
 noc_async_write_page(tile,mh,base+28672);noc_async_write_page(tile,ml,base+32768);
 if(lane==0){const auto* g=reinterpret_cast<const double*>(base+27648);auto* h=reinterpret_cast<float*>(base+36864);auto* l=reinterpret_cast<float*>(base+37120);for(unsigned i=0;i<64;i++){double v=i<54?-g[i]:0.;float f=float(v);h[i]=f;l[i]=float(v-double(f));}noc_async_write_page(env,rh,base+36864);noc_async_write_page(env,rl,base+37120);}
 noc_async_write_barrier();cb_push_back(0,10);cb_pop_front(0,10);
}
