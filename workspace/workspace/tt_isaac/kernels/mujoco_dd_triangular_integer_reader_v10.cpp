#include "api/dataflow/dataflow_api.h"
namespace {
inline unsigned at(unsigned r,unsigned c){return (r/32*2+c/32)*1024+(r%32/16)*512+(c%32/16)*256+(r%16)*16+c%16;}
inline unsigned vec(unsigned i){unsigned r=i/32,c=i%32;return r/16*512+c/16*256+r%16*16+c%16;}
}
void kernel_main(){
 const unsigned env=get_arg_val<uint32_t>(4);
 constexpr auto a0=TensorAccessorArgs<0>();const auto mh=TensorAccessor(a0,get_arg_val<uint32_t>(0));constexpr auto a1=TensorAccessorArgs<a0.next_compile_time_args_offset()>();const auto ml=TensorAccessor(a1,get_arg_val<uint32_t>(1));constexpr auto a2=TensorAccessorArgs<a1.next_compile_time_args_offset()>();const auto bh=TensorAccessor(a2,get_arg_val<uint32_t>(2));
 cb_reserve_back(30,10);const unsigned scratch=get_write_ptr(30);
 for(unsigned k=0;k<4;k++){noc_async_read_page(env*4+k,mh,scratch+k*4096);noc_async_read_page(env*4+k,ml,scratch+(4+k)*4096);}noc_async_read_page(env,bh,scratch+9*4096);noc_async_read_barrier();
 const auto* gradient=reinterpret_cast<const double*>(scratch+9*4096);auto* h=reinterpret_cast<float*>(scratch+8*4096);auto* l=h+64;
 for(unsigned i=0;i<64;i++){double v=i<54?-gradient[i]:0.;float f=float(v);h[i]=f;l[i]=float(v-double(f));}
 cb_push_back(30,10);const auto* src=reinterpret_cast<const volatile uint32_t*>(scratch);
 auto* ready=reinterpret_cast<volatile uint32_t*>(get_semaphore(0));
 for(unsigned step=0;step<108;step++){
 const unsigned back=step>=54,pivot=back?107-step:step;
 cb_reserve_back(0,8);auto* out=reinterpret_cast<uint32_t*>(get_write_ptr(0));
 const unsigned pivot_hi=src[8192+pivot],pivot_lo=src[8256+pivot],d=at(pivot,pivot),diag_hi=src[d],diag_lo=src[4096+d];
 noc_async_read(get_noc_addr(scratch+8*4096),reinterpret_cast<uint32_t>(out),256);
 noc_async_read(get_noc_addr(scratch+8*4096+256),reinterpret_cast<uint32_t>(out)+4096,256);
 #pragma GCC unroll 4
 for(unsigned point=0;point<64;point++){
  unsigned coeff=back?at(pivot,point):at(point,pivot);
  out[2048+point]=pivot_hi;out[3072+point]=pivot_lo;
  out[4096+point]=diag_hi;out[5120+point]=diag_lo;
  out[6144+point]=src[coeff];out[7168+point]=src[4096+coeff];
 }
 noc_async_read_barrier();cb_push_back(0,8);noc_semaphore_wait(ready,step+1);
 }
}
