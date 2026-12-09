#include "api/dataflow/dataflow_api.h"
namespace {
constexpr auto a0=TensorAccessorArgs<0>();
constexpr auto a1=TensorAccessorArgs<a0.next_compile_time_args_offset()>();
constexpr auto a2=TensorAccessorArgs<a1.next_compile_time_args_offset()>();
constexpr auto a3=TensorAccessorArgs<a2.next_compile_time_args_offset()>();
constexpr auto a4=TensorAccessorArgs<a3.next_compile_time_args_offset()>();
constexpr auto a5=TensorAccessorArgs<a4.next_compile_time_args_offset()>();
constexpr auto a6=TensorAccessorArgs<a5.next_compile_time_args_offset()>();
constexpr auto a7=TensorAccessorArgs<a6.next_compile_time_args_offset()>();
}
void kernel_main(){
 const auto ctrl=TensorAccessor(a0,get_arg_val<uint32_t>(0));
 const auto length=TensorAccessor(a1,get_arg_val<uint32_t>(1));
 const auto velocity=TensorAccessor(a2,get_arg_val<uint32_t>(2));
 const auto moment=TensorAccessor(a3,get_arg_val<uint32_t>(3));
 const auto real=TensorAccessor(a4,get_arg_val<uint32_t>(4));
 const auto flags=TensorAccessor(a5,get_arg_val<uint32_t>(5));
 const auto force=TensorAccessor(a6,get_arg_val<uint32_t>(6));
 const auto generalized=TensorAccessor(a7,get_arg_val<uint32_t>(7));
 const unsigned env=get_arg_val<uint32_t>(8);
 cb_reserve_back(0,4);const uint32_t base=get_write_ptr(0);
 noc_async_read_page(env,ctrl,base);noc_async_read_page(env,length,base+256);noc_async_read_page(env,velocity,base+512);
 for(unsigned i=0;i<36;i++)noc_async_read_page(env*36+i,moment,base+1024+i*256);
 noc_async_read_page(0,real,base+10240);noc_async_read_page(0,flags,base+14336);noc_async_read_barrier();
 const auto* c=reinterpret_cast<const float*>(base);
 const auto* l=reinterpret_cast<const float*>(base+256);
 const auto* v=reinterpret_cast<const float*>(base+512);
 const auto* m=reinterpret_cast<const float*>(base+1024);
 const auto* r=reinterpret_cast<const double*>(base+10240);
 const auto* f=reinterpret_cast<const int*>(base+14336);
 auto* exact=reinterpret_cast<double*>(base+14848);
 auto* out=reinterpret_cast<float*>(base+15360);
 auto* gen=reinterpret_cast<float*>(base+15616);
 for(unsigned i=0;i<64;i++){out[i]=0.f;gen[i]=0.f;}
 for(unsigned i=0;i<36;i++){
   double control=c[i];const double* p=r+8*i;
   if(f[2*i]){if(control<p[4])control=p[4];if(control>p[5])control=p[5];}
   double value=p[0]*control+(p[1]+p[2]*double(l[i])+p[3]*double(v[i]));
   if(f[2*i+1]){if(value<p[6])value=p[6];if(value>p[7])value=p[7];}
   exact[i]=value;out[i]=float(value);
 }
 for(unsigned j=0;j<54;j++){
   double sum=0.;for(unsigned i=0;i<36;i++)sum+=double(m[i*64+j])*exact[i];gen[j]=float(sum);
 }
 noc_async_write_page(env,force,base+15360);noc_async_write_page(env,generalized,base+15616);noc_async_write_barrier();
 cb_push_back(0,4);cb_pop_front(0,4);
}
