#include "api/dataflow/dataflow_api.h"
namespace {
constexpr auto a0=TensorAccessorArgs<0>();
constexpr auto a1=TensorAccessorArgs<a0.next_compile_time_args_offset()>();
constexpr auto a2=TensorAccessorArgs<a1.next_compile_time_args_offset()>();
constexpr auto a3=TensorAccessorArgs<a2.next_compile_time_args_offset()>();
constexpr auto a4=TensorAccessorArgs<a3.next_compile_time_args_offset()>();
constexpr auto a5=TensorAccessorArgs<a4.next_compile_time_args_offset()>();
constexpr auto a6=TensorAccessorArgs<a5.next_compile_time_args_offset()>();
}
void kernel_main(){
 const auto ctrl=TensorAccessor(a0,get_arg_val<uint32_t>(0));
 const auto state=TensorAccessor(a1,get_arg_val<uint32_t>(1));
 const auto real=TensorAccessor(a2,get_arg_val<uint32_t>(2));
 const auto flags=TensorAccessor(a3,get_arg_val<uint32_t>(3));
 const auto mapping=TensorAccessor(a4,get_arg_val<uint32_t>(4));
 const auto force=TensorAccessor(a5,get_arg_val<uint32_t>(5));
 const auto generalized=TensorAccessor(a6,get_arg_val<uint32_t>(6));
 const unsigned env=get_arg_val<uint32_t>(7);
 cb_reserve_back(0,2);const uint32_t base=get_write_ptr(0);
 noc_async_read_page(env,ctrl,base);noc_async_read_page(env,state,base+512);
 noc_async_read_page(0,real,base+1536);noc_async_read_page(0,flags,base+5632);noc_async_read_page(0,mapping,base+6144);noc_async_read_barrier();
 const auto* c=reinterpret_cast<const float*>(base);const auto* q=reinterpret_cast<const double*>(base+512);
 const auto* r=reinterpret_cast<const double*>(base+1536);const auto* f=reinterpret_cast<const int*>(base+5632);const auto* map=reinterpret_cast<const int*>(base+6144);
 auto* exact=reinterpret_cast<double*>(base+6656);auto* general=reinterpret_cast<double*>(base+7168);auto* out=reinterpret_cast<float*>(base+7680);auto* gen=reinterpret_cast<float*>(base+7936);
 for(unsigned i=0;i<64;i++){general[i]=0.;out[i]=0.f;gen[i]=0.f;}
 for(unsigned i=0;i<36;i++){
   double control=c[i];const double* p=r+8*i;
   if(f[2*i]){if(control<p[4])control=p[4];if(control>p[5])control=p[5];}
   double value=p[0]*control+(p[1]+p[2]*q[map[i]]+p[3]*q[57+map[64+i]]);
   if(f[2*i+1]){if(value<p[6])value=p[6];if(value>p[7])value=p[7];}
   exact[i]=value;out[i]=float(value);general[map[64+i]]+=value;
 }
 for(unsigned i=0;i<54;i++)gen[i]=float(general[i]);
 noc_async_write_page(env,force,base+7680);noc_async_write_page(env,generalized,base+7936);noc_async_write_barrier();cb_push_back(0,2);cb_pop_front(0,2);
}
